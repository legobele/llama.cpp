#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef LLAMA_CORTICAL_WITH_GGML
#include "ggml.h"
#endif

// Attune-Au1 (CorticalQwen4 v2) native C++17 runtime & ggml hook for llama.cpp (`qwen4exp`).
// Implements all 4 autonomous cortical primitives from a single `cortical_router.gguf` file:
//   1. CorticalDepthAttention  (vertical cross-layer attention incl. Layer-1 PLE Hippocampus)
//   2. AdaptiveLayerLooper     (learned per-block halting gates for [12..15], [20..23], [28..31])
//   3. TopDownCorticalFeedback (Layer-39 executive -> [16, 19, 27] predictive re-entry)
//   4. LatentThoughtEngine     (COCONUT continuous 2048-d latent-space thinking + autonomous halt)

struct llama_cortical_tensor {
    std::string           name;
    std::vector<uint64_t> ne;          // ggml dimension order (ne[0] = innermost)
    uint32_t              ggml_type;   // 0 = F32, 1 = F16
    std::vector<float>    data_f32;    // eagerly unpacked F32 weights (or cast on load)
    uint64_t              numel() const;
};

struct llama_cortical_hparams {
    uint32_t version                = 2;
    bool     autonomous             = true;
    uint32_t num_hidden_layers      = 40;
    uint32_t hidden_size            = 2048;
    uint32_t num_streams            = 4;
    uint32_t ple_layer_idx          = 1;

    std::vector<uint32_t> anchor_layers;
    std::vector<uint32_t> receiver_layers;
    uint32_t depth_bottleneck_dim   = 256;
    uint32_t depth_num_heads        = 4;

    std::vector<uint32_t> loop_block_starts;
    std::vector<uint32_t> loop_block_ends;
    uint32_t max_block_loops        = 2;
    float    loop_halt_threshold    = 0.25f;

    uint32_t reentry_readout_layer  = 39;
    uint32_t reentry_start_layer    = 16;
    std::vector<uint32_t> reentry_targets;
    uint32_t reentry_bottleneck_dim = 256;

    uint32_t max_latent_steps       = 3;
    uint32_t latent_bottleneck_dim  = 256;
    float    latent_halt_threshold  = 0.25f;

    // Runtime cortical routing dynamics (default: deep_focus)
    std::string profile                = "deep_focus";
    float       depth_temp             = 0.65f;
    float       early_anchor_boost     = 0.35f;
    float       deep_focus_loop_offset = 0.35f;
    float       deep_focus_latent_off  = 0.40f;
    float       latent_explore_std  = 0.04f;

    // runtime primitive toggles (all on by default, CLI can disable for A/B)
    bool enable_depth   = true;
    bool enable_loop    = true;
    bool enable_reentry = true;

    uint32_t stream_state_dim() const { return hidden_size * num_streams; }
};

struct llama_cortical_depth_bank {
    // anchor_layer -> (K [H * head_dim], V [H * head_dim]) for single-token decode / last position
    std::unordered_map<uint32_t, std::vector<float>> keys;
    std::unordered_map<uint32_t, std::vector<float>> vals;
    void clear() { keys.clear(); vals.clear(); }
};

struct llama_cortical_latent_result {
    bool               should_continue = false;
    float              p_continue      = 0.0f;
    std::vector<float> z_embed;        // [hidden_size] continuous thought vector matched to tok_embd RMS
};

struct llama_cortical_router {
    llama_cortical_hparams                                  hp;
    uint32_t                                                gguf_version = 0;
    uint64_t                                                n_kv_loaded  = 0;
    uint64_t                                                total_params = 0;
    std::unordered_map<std::string, llama_cortical_tensor>  tensors;

    // opaque ggml weight state, created lazily on first graph build (src/llama-cortical-graph.h)
    void * ggml_state = nullptr;

    const llama_cortical_tensor & require(const std::string & name) const;
    bool has(const std::string & name) const;
};

// Load a GGUF v3 `cortical_router.gguf` file exported from Attune-Au1
llama_cortical_router * llama_cortical_router_load(const char * gguf_path);
void                    llama_cortical_router_free(llama_cortical_router * router);

// Switch runtime routing dynamics: "deep_focus" (default) or "standard"
bool llama_cortical_set_profile(llama_cortical_router * router, const std::string & profile);

// Primitive 1: Vertical Cross-Layer Depth Attention (single-position / autoregressive decode path)
void llama_cortical_depth_encode_anchor(
        const llama_cortical_router & router,
        uint32_t                      anchor_layer,
        const float                 * h_stream_8192,
        llama_cortical_depth_bank   & bank);

void llama_cortical_depth_attend_back(
        const llama_cortical_router     & router,
        uint32_t                          receiver_layer,
        const llama_cortical_depth_bank & bank,
        float                           * h_stream_8192_inout,
        std::vector<float>              * out_layer_weights = nullptr);

// Primitive 2: Adaptive Per-Block Looping Gate (returns p_continue in (0, 1))
float llama_cortical_loop_continue_prob(
        const llama_cortical_router & router,
        uint32_t                      block_start,
        uint32_t                      block_end,
        const float                 * h_stream_8192);

// Primitive 3: Top-Down Macro Executive Re-Entry Gate (Layer 39 -> targets [16, 19, 27])
float llama_cortical_topdown_reentry_gate(
        const llama_cortical_router & router,
        const float                 * h_exec_stream_8192,
        std::unordered_map<uint32_t, std::vector<float>> * out_feedback_by_target = nullptr);

// Primitive 4: Continuous Latent-Space Thinking Step (COCONUT loopback into llama_batch.embd!)
llama_cortical_latent_result llama_cortical_latent_step(
        const llama_cortical_router & router,
        const float                 * h_exec_2048,
        uint32_t                      step_idx,
        float                         target_embed_rms,
        uint64_t                      rng_seed = 0);

// Blend Step-0 h_exec_0 with accumulated continuous latent trajectory delta using learned tanh(latent_mix_scale)
void llama_cortical_latent_blend(
        const llama_cortical_router & router,
        const float                 * h_exec_0,
        const float                 * accum_delta,
        float                       * h_out_2048);

#ifdef LLAMA_CORTICAL_WITH_GGML
// Optional native ggml compute-graph hook invoked inside `src/models/qwen4exp.cpp`
ggml_tensor * llama_cortical_build_ggml_depth_hook(
        ggml_context                * ctx0,
        const llama_cortical_router * router,
        uint32_t                      il,
        ggml_tensor                 * res_hc);
#endif
