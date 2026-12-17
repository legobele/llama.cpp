// llama-duplex.cpp — Model-Agnostic Full-Duplex Concurrent Prefill + Output Engine for llama.cpp
// Supports ANY GGUF model (Dense/GQA/MoE Transformers, Mamba, and 3:1 Gated DeltaNet hybrids like Qwen4)
// with optional native LoRA (--lora) and quantized KV cache (-ctk q8_0 -ctv q8_0).
//
// Two real full-duplex operating modes:
//   1. --mode dual-stream  : TRUE simultaneous parallel prefill (seq 0) + live output decode (seq 1)
//                            packed into the EXACT SAME llama_decode(ctx, batch) forward pass!
//                            Streams Token #1 on tick #1 (while prefill is still running in the same
//                            weight-read pass), then hands off seamlessly to seq 0's completed KV/state
//                            for full-context synthesis with zero re-prefill.
//   2. --mode interleaved  : Unified single-stream causal full-duplex (seq 0) that feeds input in chunks
//                            ([DUPLEX_IN] ... [/DUPLEX_IN]) and streams live incremental output
//                            ([DUPLEX_OUT] ... <|duplex_yield|> or early-exit <|duplex_done|>) while
//                            still prefilling remaining chunks, plus optional --async-stdin live injection
//                            mid-generation via a non-blocking POSIX poll() reader thread.

#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <poll.h>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

struct DuplexConfig {
    std::string model_path;
    std::string lora_path;
    std::string mode = "interleaved"; // "dual-stream" | "interleaved"
    std::string prompt;
    std::string prompt_file;
    std::string system_prompt;
    std::string live_bootstrap;       // seq 1 bootstrap prompt for dual-stream live output
    std::string final_question = "Now synthesize the complete final answer based on all ingested input.";
    int32_t n_ctx = 8192;
    int32_t n_batch = 2048;
    int32_t n_ubatch = 2048;
    int32_t n_threads = 8;
    int32_t prefill_chunk = 128;      // input tokens ingested per duplex tick / chunk
    int32_t chunk_max_tokens = 48;    // max output tokens per chunk in interleaved mode
    int32_t max_tokens = 512;         // max final synthesis tokens
    int32_t dual_out_max = 96;        // max concurrent seq-1 tokens during prefill in dual-stream
    float temp = 0.0f;
    float top_p = 0.95f;
    float repeat_penalty = 1.05f;
    float presence_penalty = 0.0f;
    uint32_t seed = 42;
    bool kv_q8 = false;
    bool async_stdin = false;
    bool json_metrics = true;
};

static std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const std::string & text, bool add_bos, bool parse_special) {
    int32_t cap = (int32_t)text.size() + 32;
    std::vector<llama_token> out(cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), out.data(), cap, add_bos, parse_special);
    if (n < 0) {
        out.resize(-n);
        n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), out.data(), (int32_t)out.size(), add_bos, parse_special);
    }
    out.resize(std::max(0, n));
    return out;
}

static std::string token_to_piece(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string s(-n, '\0');
        llama_token_to_piece(vocab, tok, &s[0], (int32_t)s.size(), 0, true);
        return s;
    }
    return std::string(buf, n);
}

static llama_sampler * build_sampler(const DuplexConfig & cfg) {
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    if (cfg.repeat_penalty > 1.0f || cfg.presence_penalty > 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_penalties(64, 64, cfg.repeat_penalty, 0.0f, cfg.presence_penalty));
    }
    if (cfg.temp <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(cfg.top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(cfg.temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(cfg.seed));
    }
    return smpl;
}

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s -m <model.gguf> [options]\n"
        "  --mode <dual-stream|interleaved>   Full-duplex operating mode (default: interleaved)\n"
        "  --lora <adapter.gguf>              Optional native LoRA adapter\n"
        "  -p <prompt> / -f <prompt_file>     Input text to prefill concurrently while outputting\n"
        "  --system <text>                    System instruction prefix\n"
        "  --live-bootstrap <text>            Seed prompt for seq-1 concurrent output (dual-stream)\n"
        "  --final-question <text>            Final synthesis query appended once prefill completes\n"
        "  --prefill-chunk <N>                Input tokens ingested per duplex step (default: 128)\n"
        "  --chunk-max-tokens <N>             Max live output tokens per chunk in interleaved mode (default: 48)\n"
        "  --dual-out-max <N>                 Max concurrent seq-1 tokens during prefill in dual-stream (default: 96)\n"
        "  -n, --max-tokens <N>               Max final synthesis tokens (default: 512)\n"
        "  -c <ctx> -b <batch> -ub <ubatch>   Context / batch sizes\n"
        "  --kv-q8                            Use Q8_0 quantized K/V cache (for 128k+ context)\n"
        "  --async-stdin                      Non-blocking live stdin injection mid-generation\n"
        "  --temp <f> --top-p <f> --presence-penalty <f> --repeat-penalty <f> -t <threads>\n",
        prog);
}

static bool parse_args(int argc, char ** argv, DuplexConfig & c) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](int k) -> bool { return i + k < argc; };
        if ((a == "-m" || a == "--model") && need(1)) c.model_path = argv[++i];
        else if (a == "--lora" && need(1)) c.lora_path = argv[++i];
        else if (a == "--mode" && need(1)) c.mode = argv[++i];
        else if ((a == "-p" || a == "--prompt") && need(1)) c.prompt = argv[++i];
        else if ((a == "-f" || a == "--file") && need(1)) c.prompt_file = argv[++i];
        else if (a == "--system" && need(1)) c.system_prompt = argv[++i];
        else if (a == "--live-bootstrap" && need(1)) c.live_bootstrap = argv[++i];
        else if (a == "--final-question" && need(1)) c.final_question = argv[++i];
        else if (a == "--prefill-chunk" && need(1)) c.prefill_chunk = std::atoi(argv[++i]);
        else if (a == "--chunk-max-tokens" && need(1)) c.chunk_max_tokens = std::atoi(argv[++i]);
        else if (a == "--dual-out-max" && need(1)) c.dual_out_max = std::atoi(argv[++i]);
        else if ((a == "-n" || a == "--max-tokens") && need(1)) c.max_tokens = std::atoi(argv[++i]);
        else if (a == "-c" && need(1)) c.n_ctx = std::atoi(argv[++i]);
        else if (a == "-b" && need(1)) c.n_batch = std::atoi(argv[++i]);
        else if (a == "-ub" && need(1)) c.n_ubatch = std::atoi(argv[++i]);
        else if (a == "-t" && need(1)) c.n_threads = std::atoi(argv[++i]);
        else if (a == "--temp" && need(1)) c.temp = std::atof(argv[++i]);
        else if (a == "--top-p" && need(1)) c.top_p = std::atof(argv[++i]);
        else if (a == "--repeat-penalty" && need(1)) c.repeat_penalty = std::atof(argv[++i]);
        else if (a == "--presence-penalty" && need(1)) c.presence_penalty = std::atof(argv[++i]);
        else if (a == "--seed" && need(1)) c.seed = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--kv-q8") c.kv_q8 = true;
        else if (a == "--async-stdin") c.async_stdin = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return false; }
    }
    if (!c.prompt_file.empty()) {
        std::ifstream ifs(c.prompt_file);
        std::stringstream ss; ss << ifs.rdbuf();
        c.prompt = ss.str();
    }
    return !c.model_path.empty();
}

// Helper to decode a sequence of tokens for a single seq_id, returning logits on the last token if want_last_logit
static bool decode_single_seq(llama_context * ctx, llama_seq_id seq_id, const std::vector<llama_token> & toks, int32_t & pos, int32_t max_batch, bool want_last_logit) {
    size_t off = 0;
    while (off < toks.size()) {
        int32_t chunk = (int32_t)std::min<size_t>(max_batch, toks.size() - off);
        llama_batch batch = llama_batch_init(chunk, 0, 1);
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i] = toks[off + i];
            batch.pos[i] = pos++;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = seq_id;
            batch.logits[i] = (want_last_logit && (off + i + 1 == toks.size())) ? 1 : 0;
        }
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) return false;
        off += chunk;
    }
    return true;
}

int main(int argc, char ** argv) {
    DuplexConfig cfg;
    if (!parse_args(argc, argv, cfg)) return 1;

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    if (!model) { std::fprintf(stderr, "[llama-duplex] Failed to load model: %s\n", cfg.model_path.c_str()); return 1; }

    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
    const llama_vocab * vocab = llama_model_get_vocab(model);

    auto cparams = llama_context_default_params();
    cparams.n_ctx = (cfg.mode == "dual-stream") ? (cfg.n_ctx * 2) : cfg.n_ctx;
    cparams.n_batch = std::min<uint32_t>(cfg.n_batch, cfg.n_ctx);
    cparams.n_ubatch = std::min<uint32_t>(cfg.n_ubatch, cparams.n_batch);
    cparams.n_seq_max = (cfg.mode == "dual-stream") ? 2 : 1;
    cparams.n_threads = cfg.n_threads;
    cparams.n_threads_batch = cfg.n_threads;
    if (cfg.kv_q8) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { std::fprintf(stderr, "[llama-duplex] Failed to init context\n"); return 1; }
    llama_set_duplex_cross_stream(cfg.mode == "dual-stream");

    llama_adapter_lora * lora = nullptr;
    if (!cfg.lora_path.empty() && cfg.lora_path != "none") {
        lora = llama_adapter_lora_init(model, cfg.lora_path.c_str());
        if (!lora) { std::fprintf(stderr, "[llama-duplex] Failed to load LoRA: %s\n", cfg.lora_path.c_str()); return 1; }
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &lora, 1, &scale) != 0) {
            std::fprintf(stderr, "[llama-duplex] Failed to attach LoRA\n"); return 1;
        }
    }

    auto t_start = std::chrono::steady_clock::now();
    auto ms_since_start = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    };

    double ttft_ms = -1.0;
    double first_out_prefill_pct = -1.0;
    int32_t prefill_toks_done = 0;
    int32_t prefill_toks_total = 0;
    int32_t concurrent_out_toks = 0;
    int32_t final_out_toks = 0;
    int32_t overlap_batches = 0;
    bool early_exit_triggered = false;

    // =========================================================================
    // MODE 1: DUAL-STREAM (TRUE SIMULTANEOUS PREFILL seq0 + OUTPUT seq1 IN ONE llama_decode!)
    // =========================================================================
    if (cfg.mode == "dual-stream") {
        std::string sys = cfg.system_prompt.empty()
            ? "You are a full-duplex streaming assistant." : cfg.system_prompt;
        std::string s0_full = "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n" + cfg.prompt + "\n\n" + cfg.final_question + "<|im_end|>\n<|im_start|>assistant\n";
        std::string boot = cfg.live_bootstrap.empty()
            ? ("<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\nObjective: " + cfg.final_question +
               "\nYou are reading the live prefilling stream in parallel via non-causal cross-stream attention. "
               "Report key findings/bugs immediately as they arrive.<|im_end|>\n<|im_start|>assistant\n")
            : cfg.live_bootstrap;

        auto toks0 = tokenize_str(vocab, s0_full, true, true);
        auto toks1 = tokenize_str(vocab, boot, true, true);
        prefill_toks_total = (int32_t)toks0.size();

        int32_t pos0 = 0, pos1 = 0;
        // Pre-seed first chunk of seq 0 BEFORE seq 1 bootstrap so seq 1's very first output token already attends non-causally to seq 0!
        size_t seed0 = std::min<size_t>(cfg.prefill_chunk, toks0.size());
        std::vector<llama_token> first_slice(toks0.begin(), toks0.begin() + seed0);
        if (!decode_single_seq(ctx, 0, first_slice, pos0, cparams.n_batch, seed0 == toks0.size())) {
            std::fprintf(stderr, "[llama-duplex] seq0 initial chunk failed\n"); return 1;
        }
        prefill_toks_done = (int32_t)seed0;

        // Bootstrap seq 1 (attends non-causally to seq 0's live KV cache!)
        if (!decode_single_seq(ctx, 1, toks1, pos1, cparams.n_batch, true)) {
            std::fprintf(stderr, "[llama-duplex] seq1 bootstrap decode failed\n"); return 1;
        }

        llama_sampler * smpl1 = build_sampler(cfg);
        llama_token next_tok1 = llama_sampler_sample(smpl1, ctx, -1);
        llama_sampler_accept(smpl1, next_tok1);
        bool seq1_active = !llama_vocab_is_eog(vocab, next_tok1);

        std::printf("[DUPLEX_DUAL_STREAM_LIVE_OUT | non_causal_cross_stream=true] ");
        std::fflush(stdout);

        if (seq1_active) {
            ttft_ms = ms_since_start();
            first_out_prefill_pct = 100.0 * prefill_toks_done / std::max(1, prefill_toks_total);
            std::string piece = token_to_piece(vocab, next_tok1);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            concurrent_out_toks++;
        }

        // CONCURRENT LOOP: Pack seq 0's prefill chunk AND seq 1's live decode token into ONE llama_decode() batch!
        size_t off0 = seed0;
        while (off0 < toks0.size()) {
            int32_t c0 = (int32_t)std::min<size_t>(cfg.prefill_chunk, toks0.size() - off0);
            bool run_s1 = seq1_active && (concurrent_out_toks < cfg.dual_out_max);
            int32_t total_b = c0 + (run_s1 ? 1 : 0);

            llama_batch batch = llama_batch_init(total_b, 0, 1);
            batch.n_tokens = total_b;
            for (int32_t i = 0; i < c0; ++i) {
                batch.token[i] = toks0[off0 + i];
                batch.pos[i] = pos0++;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (off0 + i + 1 == toks0.size()) ? 1 : 0;
            }
            int32_t s1_idx = -1;
            if (run_s1) {
                s1_idx = c0;
                batch.token[s1_idx] = next_tok1;
                batch.pos[s1_idx] = pos1++;
                batch.n_seq_id[s1_idx] = 1;
                batch.seq_id[s1_idx][0] = 1;
                batch.logits[s1_idx] = 1;
                overlap_batches++;
            }

            if (llama_decode(ctx, batch) != 0) {
                llama_batch_free(batch);
                std::fprintf(stderr, "\n[llama-duplex] dual-stream concurrent llama_decode failed at off0=%zu\n", off0);
                return 1;
            }
            llama_batch_free(batch);
            off0 += c0;
            prefill_toks_done = (int32_t)off0;

            if (run_s1) {
                next_tok1 = llama_sampler_sample(smpl1, ctx, s1_idx);
                llama_sampler_accept(smpl1, next_tok1);
                if (llama_vocab_is_eog(vocab, next_tok1)) {
                    seq1_active = false;
                } else {
                    std::string piece = token_to_piece(vocab, next_tok1);
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                    concurrent_out_toks++;
                }
            }
        }
        llama_sampler_free(smpl1);

        // Prefill of seq 0 finished simultaneously! Free seq 1 KV and decode final full-context synthesis directly from seq 0!
        std::printf("\n[DUPLEX_SYNC: prefill=100%% (%d toks) | concurrent_out=%d toks across %d fused batches -> streaming seq 0 full-context answer]\n",
                    prefill_toks_done, concurrent_out_toks, overlap_batches);
        std::fflush(stdout);

        llama_sampler * smpl0 = build_sampler(cfg);
        llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
        llama_set_duplex_cross_stream(false);
        llama_token tok0 = llama_sampler_sample(smpl0, ctx, (toks0.size() > seed0) ? (int32_t)((toks0.size() - seed0 - 1) % cfg.prefill_chunk) : 0);
        llama_sampler_accept(smpl0, tok0);

        for (int32_t g = 0; g < cfg.max_tokens && !llama_vocab_is_eog(vocab, tok0); ++g) {
            std::string piece = token_to_piece(vocab, tok0);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            final_out_toks++;
            std::vector<llama_token> one = {tok0};
            if (!decode_single_seq(ctx, 0, one, pos0, cparams.n_batch, true)) break;
            tok0 = llama_sampler_sample(smpl0, ctx, 0);
            llama_sampler_accept(smpl0, tok0);
        }
        llama_sampler_free(smpl0);
        std::printf("\n");
    }
    // =========================================================================
    // MODE 2: INTERLEAVED (UNIFIED SINGLE-KV/DELTANET FULL-DUPLEX + EARLY-EXIT + ASYNC STDIN!)
    // =========================================================================
    else {
        std::atomic<bool> stop_stdin{false};
        std::mutex stdin_mtx;
        std::queue<std::string> stdin_queue;
        std::thread stdin_thr;
        if (cfg.async_stdin) {
            stdin_thr = std::thread([&]() {
                struct pollfd pfd; pfd.fd = STDIN_FILENO; pfd.events = POLLIN;
                char buf[4096];
                while (!stop_stdin.load()) {
                    int r = poll(&pfd, 1, 50);
                    if (r > 0 && (pfd.revents & POLLIN)) {
                        ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
                        if (n <= 0) break;
                        std::lock_guard<std::mutex> lk(stdin_mtx);
                        stdin_queue.emplace(buf, (size_t)n);
                    }
                }
            });
        }

        std::string sys = cfg.system_prompt.empty()
            ? ("You are Attune-Au2 in full-duplex interleaved prefill+output mode ([DUPLEX_MODE=interleaved]).\n"
               "Input arrives in live chunks [DUPLEX_IN chunk k/N] ... [/DUPLEX_IN]. After each chunk, immediately emit "
               "a concise live reaction inside [DUPLEX_OUT] (flagging key specs/bugs as soon as seen) and end with "
               "<|duplex_yield|> to ingest the next chunk — or emit <|duplex_done|> immediately if the objective is already completely solved.")
            : cfg.system_prompt;

        auto sys_toks = tokenize_str(vocab, "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n", true, true);
        auto body_toks = tokenize_str(vocab, cfg.prompt, false, false);
        prefill_toks_total = (int32_t)body_toks.size();

        int32_t pos = 0;
        if (!decode_single_seq(ctx, 0, sys_toks, pos, cparams.n_batch, false)) {
            std::fprintf(stderr, "[llama-duplex] system prefill failed\n"); return 1;
        }

        int32_t n_chunks = std::max(1, (int32_t)((body_toks.size() + cfg.prefill_chunk - 1) / cfg.prefill_chunk));
        llama_sampler * smpl = build_sampler(cfg);

        for (int32_t cidx = 0; cidx < n_chunks && !early_exit_triggered; ++cidx) {
            size_t b0 = (size_t)cidx * cfg.prefill_chunk;
            size_t b1 = std::min(body_toks.size(), b0 + (size_t)cfg.prefill_chunk);
            std::vector<llama_token> slice(body_toks.begin() + b0, body_toks.begin() + b1);

            std::string hdr = "\n[DUPLEX_IN chunk " + std::to_string(cidx + 1) + "/" + std::to_string(n_chunks) + "]\n";
            std::string ftr = "\n[/DUPLEX_IN]\n<|im_end|>\n<|im_start|>assistant\n[DUPLEX_OUT chunk " + std::to_string(cidx + 1) + "] ";
            auto h_t = tokenize_str(vocab, hdr, false, true);
            auto f_t = tokenize_str(vocab, ftr, false, true);

            std::vector<llama_token> feed;
            feed.insert(feed.end(), h_t.begin(), h_t.end());
            feed.insert(feed.end(), slice.begin(), slice.end());
            feed.insert(feed.end(), f_t.begin(), f_t.end());

            if (!decode_single_seq(ctx, 0, feed, pos, cparams.n_batch, true)) {
                std::fprintf(stderr, "[llama-duplex] chunk %d decode failed\n", cidx + 1); break;
            }
            prefill_toks_done += (int32_t)slice.size();
            overlap_batches++;

            std::printf("\n[DUPLEX_OUT chunk %d/%d | prefill=%.1f%%] ",
                        cidx + 1, n_chunks, 100.0 * prefill_toks_done / std::max(1, prefill_toks_total));
            std::fflush(stdout);

            std::string chunk_out;
            llama_token tok = llama_sampler_sample(smpl, ctx, -1);
            llama_sampler_accept(smpl, tok);

            for (int32_t g = 0; g < cfg.chunk_max_tokens && !llama_vocab_is_eog(vocab, tok); ++g) {
                if (ttft_ms < 0.0) {
                    ttft_ms = ms_since_start();
                    first_out_prefill_pct = 100.0 * prefill_toks_done / std::max(1, prefill_toks_total);
                }
                std::string piece = token_to_piece(vocab, tok);
                chunk_out += piece;
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                concurrent_out_toks++;

                if (chunk_out.find("<|duplex_done|>") != std::string::npos) {
                    early_exit_triggered = true;
                    break;
                }
                if (chunk_out.find("<|duplex_yield|>") != std::string::npos) {
                    break;
                }

                // Live mid-generation async stdin drain!
                if (cfg.async_stdin) {
                    std::string live_in;
                    {
                        std::lock_guard<std::mutex> lk(stdin_mtx);
                        while (!stdin_queue.empty()) { live_in += stdin_queue.front(); stdin_queue.pop(); }
                    }
                    if (!live_in.empty()) {
                        auto inj = tokenize_str(vocab, "\n[LIVE_INJECT] " + live_in + " [/LIVE_INJECT]\n", false, true);
                        std::vector<llama_token> step_toks = {tok};
                        step_toks.insert(step_toks.end(), inj.begin(), inj.end());
                        if (!decode_single_seq(ctx, 0, step_toks, pos, cparams.n_batch, true)) break;
                        tok = llama_sampler_sample(smpl, ctx, -1);
                        llama_sampler_accept(smpl, tok);
                        continue;
                    }
                }

                std::vector<llama_token> one = {tok};
                if (!decode_single_seq(ctx, 0, one, pos, cparams.n_batch, true)) break;
                tok = llama_sampler_sample(smpl, ctx, -1);
                llama_sampler_accept(smpl, tok);
            }

            // Re-open user turn for next chunk if not finished
            if (cidx + 1 < n_chunks && !early_exit_triggered) {
                auto turn_sep = tokenize_str(vocab, "<|im_end|>\n<|im_start|>user\n", false, true);
                decode_single_seq(ctx, 0, turn_sep, pos, cparams.n_batch, false);
            }
        }

        // Final full-context synthesis turn if we didn't early-exit
        if (!early_exit_triggered) {
            std::string fin_turn = "<|im_end|>\n<|im_start|>user\n[DUPLEX_EOF] " + cfg.final_question + "<|im_end|>\n<|im_start|>assistant\n";
            auto ft = tokenize_str(vocab, fin_turn, false, true);
            if (decode_single_seq(ctx, 0, ft, pos, cparams.n_batch, true)) {
                std::printf("\n[DUPLEX_FINAL_SYNTHESIS]\n");
                std::fflush(stdout);
                llama_token tok = llama_sampler_sample(smpl, ctx, -1);
                llama_sampler_accept(smpl, tok);
                for (int32_t g = 0; g < cfg.max_tokens && !llama_vocab_is_eog(vocab, tok); ++g) {
                    std::string piece = token_to_piece(vocab, tok);
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                    final_out_toks++;
                    std::vector<llama_token> one = {tok};
                    if (!decode_single_seq(ctx, 0, one, pos, cparams.n_batch, true)) break;
                    tok = llama_sampler_sample(smpl, ctx, -1);
                    llama_sampler_accept(smpl, tok);
                }
                std::printf("\n");
            }
        } else {
            std::printf("\n[DUPLEX_EARLY_EXIT: solved at %.1f%% of input (%d/%d toks) — saved %.1f%% prefill!]\n",
                        100.0 * prefill_toks_done / std::max(1, prefill_toks_total),
                        prefill_toks_done, prefill_toks_total,
                        100.0 * (prefill_toks_total - prefill_toks_done) / std::max(1, prefill_toks_total));
        }

        llama_sampler_free(smpl);
        if (cfg.async_stdin) {
            stop_stdin.store(true);
            if (stdin_thr.joinable()) stdin_thr.join();
        }
    }

    double total_ms = ms_since_start();
    if (cfg.json_metrics) {
        std::fprintf(stderr,
            "[DUPLEX_METRICS] {\"arch\":\"%s\",\"mode\":\"%s\",\"ttft_ms\":%.1f,"
            "\"first_out_prefill_pct\":%.1f,\"prefill_done\":%d,\"prefill_total\":%d,"
            "\"concurrent_out_toks\":%d,\"final_out_toks\":%d,\"overlap_batches\":%d,"
            "\"early_exit\":%s,\"total_ms\":%.1f}\n",
            arch_buf, cfg.mode.c_str(), ttft_ms, first_out_prefill_pct,
            prefill_toks_done, prefill_toks_total, concurrent_out_toks, final_out_toks,
            overlap_batches, early_exit_triggered ? "true" : "false", total_ms);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
