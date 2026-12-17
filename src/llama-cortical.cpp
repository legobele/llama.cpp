#include "llama-cortical.h"
#include "llama-cortical-graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

namespace {

constexpr uint32_t GGUF_T_UINT8   = 0;
constexpr uint32_t GGUF_T_INT8    = 1;
constexpr uint32_t GGUF_T_UINT16  = 2;
constexpr uint32_t GGUF_T_INT16   = 3;
constexpr uint32_t GGUF_T_UINT32  = 4;
constexpr uint32_t GGUF_T_INT32   = 5;
constexpr uint32_t GGUF_T_FLOAT32 = 6;
constexpr uint32_t GGUF_T_BOOL    = 7;
constexpr uint32_t GGUF_T_STRING  = 8;
constexpr uint32_t GGUF_T_ARRAY   = 9;
constexpr uint32_t GGUF_T_UINT64  = 10;
constexpr uint32_t GGUF_T_INT64   = 11;
constexpr uint32_t GGUF_T_FLOAT64 = 12;

constexpr uint32_t GGML_T_F32 = 0;
constexpr uint32_t GGML_T_F16 = 1;
constexpr uint64_t GGUF_ALIGN = 32;

// Exact IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, zero, inf/nan)
inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

template <typename T>
T read_pod(std::ifstream & f) {
    T v{};
    f.read(reinterpret_cast<char *>(&v), sizeof(T));
    if (!f) throw std::runtime_error("Unexpected EOF reading GGUF binary");
    return v;
}

std::string read_gguf_str(std::ifstream & f) {
    const uint64_t len = read_pod<uint64_t>(f);
    std::string s(len, '\0');
    if (len > 0) {
        f.read(&s[0], static_cast<std::streamsize>(len));
        if (!f) throw std::runtime_error("Unexpected EOF reading GGUF string");
    }
    return s;
}

void skip_gguf_scalar(std::ifstream & f, uint32_t t) {
    switch (t) {
        case GGUF_T_UINT8: case GGUF_T_INT8: case GGUF_T_BOOL: f.seekg(1, std::ios::cur); break;
        case GGUF_T_UINT16: case GGUF_T_INT16: f.seekg(2, std::ios::cur); break;
        case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: f.seekg(4, std::ios::cur); break;
        case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: f.seekg(8, std::ios::cur); break;
        case GGUF_T_STRING: (void) read_gguf_str(f); break;
        case GGUF_T_ARRAY: {
            const uint32_t elem_t = read_pod<uint32_t>(f);
            const uint64_t n      = read_pod<uint64_t>(f);
            for (uint64_t i = 0; i < n; ++i) skip_gguf_scalar(f, elem_t);
            break;
        }
        default: throw std::runtime_error("Unsupported GGUF metadata type");
    }
}

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// RMSNorm: y_i = (x_i / sqrt(mean(x^2) + eps)) * w_i
void rms_norm(const float * x, const float * w, uint32_t n, float * y, float eps = 1e-6f) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = 1.0f / std::sqrt(float(ss / double(n)) + eps);
    for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// Matrix-vector multiply: y[out] = W[out, in] * x[in] (+ bias[out] if non-null)
// In GGUF, PyTorch Linear weight [out, in] is stored with ne[0]=in, ne[1]=out, row-major [out][in].
void matvec(const llama_cortical_tensor & W, const float * x, float * y, const float * bias = nullptr) {
    const uint64_t in_dim  = W.ne[0];
    const uint64_t out_dim = W.ne.size() >= 2 ? W.ne[1] : 1;
    const float *  wp      = W.data_f32.data();
    for (uint64_t o = 0; o < out_dim; ++o) {
        const float * row = wp + o * in_dim;
        double acc = bias ? double(bias[o]) : 0.0;
        for (uint64_t i = 0; i < in_dim; ++i) {
            acc += double(row[i]) * double(x[i]);
        }
        y[o] = float(acc);
    }
}

} // namespace

uint64_t llama_cortical_tensor::numel() const {
    uint64_t n = 1;
    for (uint64_t d : ne) n *= d;
    return n;
}

const llama_cortical_tensor & llama_cortical_router::require(const std::string & name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) {
        throw std::runtime_error("Missing required Attune-Au1 cortical tensor: " + name);
    }
    return it->second;
}

bool llama_cortical_router::has(const std::string & name) const {
    return tensors.find(name) != tensors.end();
}

bool llama_cortical_set_profile(llama_cortical_router * router, const std::string & profile) {
    if (!router) return false;
    if (profile == "standard") {
        router->hp.profile                = "standard";
        router->hp.depth_temp             = 1.0f;
        router->hp.early_anchor_boost     = 0.0f;
        router->hp.deep_focus_loop_offset = 0.0f;
        router->hp.deep_focus_latent_off  = 0.0f;
        router->hp.latent_explore_std  = 0.0f;
        return true;
    }
    if (profile == "deep_focus" || profile == "deep_focus") {
        router->hp.profile                = "deep_focus";
        router->hp.depth_temp             = 0.65f;
        router->hp.early_anchor_boost     = 0.35f;
        router->hp.deep_focus_loop_offset = 0.35f;
        router->hp.deep_focus_latent_off  = 0.40f;
        router->hp.latent_explore_std  = 0.04f;
        return true;
    }
    return false;
}

llama_cortical_router * llama_cortical_router_load(const char * gguf_path) {
    std::ifstream f(gguf_path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("Cannot open cortical_router.gguf: ") + gguf_path);

    char magic[4] = {};
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Invalid GGUF magic header in cortical_router.gguf");
    }

    auto * r = new llama_cortical_router();
    r->gguf_version = read_pod<uint32_t>(f);
    const uint64_t n_tensors = read_pod<uint64_t>(f);
    const uint64_t n_kv      = read_pod<uint64_t>(f);
    r->n_kv_loaded = n_kv;

    auto read_u32_arr = [&](std::vector<uint32_t> & dst) {
        const uint32_t et = read_pod<uint32_t>(f);
        const uint64_t n  = read_pod<uint64_t>(f);
        if (et != GGUF_T_UINT32) throw std::runtime_error("Expected UINT32 array in cortical GGUF");
        dst.resize(n);
        for (uint64_t i = 0; i < n; ++i) dst[i] = read_pod<uint32_t>(f);
    };

    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = read_gguf_str(f);
        const uint32_t    kt  = read_pod<uint32_t>(f);
        if      (key == "cortical.version" && kt == GGUF_T_UINT32)                r->hp.version = read_pod<uint32_t>(f);
        else if (key == "cortical.autonomous" && kt == GGUF_T_BOOL)               r->hp.autonomous = read_pod<uint8_t>(f) != 0;
        else if (key == "cortical.num_hidden_layers" && kt == GGUF_T_UINT32)      r->hp.num_hidden_layers = read_pod<uint32_t>(f);
        else if (key == "cortical.hidden_size" && kt == GGUF_T_UINT32)            r->hp.hidden_size = read_pod<uint32_t>(f);
        else if (key == "cortical.num_streams" && kt == GGUF_T_UINT32)            r->hp.num_streams = read_pod<uint32_t>(f);
        else if (key == "cortical.ple_layer_idx" && kt == GGUF_T_UINT32)          r->hp.ple_layer_idx = read_pod<uint32_t>(f);
        else if (key == "cortical.anchor_layers" && kt == GGUF_T_ARRAY)           read_u32_arr(r->hp.anchor_layers);
        else if (key == "cortical.receiver_layers" && kt == GGUF_T_ARRAY)         read_u32_arr(r->hp.receiver_layers);
        else if (key == "cortical.depth_bottleneck_dim" && kt == GGUF_T_UINT32)   r->hp.depth_bottleneck_dim = read_pod<uint32_t>(f);
        else if (key == "cortical.depth_num_heads" && kt == GGUF_T_UINT32)        r->hp.depth_num_heads = read_pod<uint32_t>(f);
        else if (key == "cortical.loop_block_starts" && kt == GGUF_T_ARRAY)       read_u32_arr(r->hp.loop_block_starts);
        else if (key == "cortical.loop_block_ends" && kt == GGUF_T_ARRAY)         read_u32_arr(r->hp.loop_block_ends);
        else if (key == "cortical.max_block_loops" && kt == GGUF_T_UINT32)        r->hp.max_block_loops = read_pod<uint32_t>(f);
        else if (key == "cortical.loop_halt_threshold" && kt == GGUF_T_FLOAT32)   r->hp.loop_halt_threshold = read_pod<float>(f);
        else if (key == "cortical.reentry_readout_layer" && kt == GGUF_T_UINT32)  r->hp.reentry_readout_layer = read_pod<uint32_t>(f);
        else if (key == "cortical.reentry_start_layer" && kt == GGUF_T_UINT32)    r->hp.reentry_start_layer = read_pod<uint32_t>(f);
        else if (key == "cortical.reentry_targets" && kt == GGUF_T_ARRAY)         read_u32_arr(r->hp.reentry_targets);
        else if (key == "cortical.reentry_bottleneck_dim" && kt == GGUF_T_UINT32) r->hp.reentry_bottleneck_dim = read_pod<uint32_t>(f);
        else if (key == "cortical.max_latent_steps" && kt == GGUF_T_UINT32)       r->hp.max_latent_steps = read_pod<uint32_t>(f);
        else if (key == "cortical.latent_bottleneck_dim" && kt == GGUF_T_UINT32)  r->hp.latent_bottleneck_dim = read_pod<uint32_t>(f);
        else if (key == "cortical.latent_halt_threshold" && kt == GGUF_T_FLOAT32) r->hp.latent_halt_threshold = read_pod<float>(f);
        else if (key == "cortical.profile" && kt == GGUF_T_STRING)                r->hp.profile = read_gguf_str(f);
        else if (key == "cortical.depth_temp" && kt == GGUF_T_FLOAT32)            r->hp.depth_temp = read_pod<float>(f);
        else if (key == "cortical.early_anchor_boost" && kt == GGUF_T_FLOAT32)    r->hp.early_anchor_boost = read_pod<float>(f);
        else if (key == "cortical.deep_focus_loop_offset" && kt == GGUF_T_FLOAT32) r->hp.deep_focus_loop_offset = read_pod<float>(f);
        else if (key == "cortical.deep_focus_latent_offset" && kt == GGUF_T_FLOAT32) r->hp.deep_focus_latent_off = read_pod<float>(f);
        else if (key == "cortical.latent_explore_std" && kt == GGUF_T_FLOAT32) r->hp.latent_explore_std = read_pod<float>(f);
        else skip_gguf_scalar(f, kt);
    }

    struct tinfo { std::string name; std::vector<uint64_t> ne; uint32_t type; uint64_t offset; };
    std::vector<tinfo> infos;
    infos.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        tinfo ti;
        ti.name = read_gguf_str(f);
        const uint32_t ndim = read_pod<uint32_t>(f);
        ti.ne.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) ti.ne[d] = read_pod<uint64_t>(f);
        ti.type   = read_pod<uint32_t>(f);
        ti.offset = read_pod<uint64_t>(f);
        infos.push_back(std::move(ti));
    }

    const uint64_t pos = static_cast<uint64_t>(f.tellg());
    const uint64_t data_start = ((pos + GGUF_ALIGN - 1) / GGUF_ALIGN) * GGUF_ALIGN;

    for (const auto & ti : infos) {
        llama_cortical_tensor t;
        t.name      = ti.name;
        t.ne        = ti.ne;
        t.ggml_type = ti.type;
        const uint64_t n = t.numel();
        t.data_f32.resize(n);
        r->total_params += n;

        f.seekg(static_cast<std::streamoff>(data_start + ti.offset), std::ios::beg);
        if (ti.type == GGML_T_F32) {
            f.read(reinterpret_cast<char *>(t.data_f32.data()), static_cast<std::streamsize>(n * sizeof(float)));
        } else if (ti.type == GGML_T_F16) {
            std::vector<uint16_t> raw(n);
            f.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(n * sizeof(uint16_t)));
            for (uint64_t j = 0; j < n; ++j) t.data_f32[j] = fp16_to_fp32(raw[j]);
        } else {
            throw std::runtime_error("Unsupported ggml_type in cortical_router.gguf for " + ti.name);
        }
        r->tensors.emplace(t.name, std::move(t));
    }
    return r;
}

void llama_cortical_router_free(llama_cortical_router * router) {
    llama_cortical_ggml_free(router);
    delete router;
}

void llama_cortical_depth_encode_anchor(
        const llama_cortical_router & router,
        uint32_t                      anchor_layer,
        const float                 * h_stream_8192,
        llama_cortical_depth_bank   & bank) {
    const uint32_t D = router.hp.stream_state_dim();
    const uint32_t d = router.hp.depth_bottleneck_dim;
    const std::string lstr = std::to_string(anchor_layer);
    const auto & norm_w = router.require("cortical.depth_attn.anchor_norms." + lstr + ".weight");
    const auto & kv_w   = router.require("cortical.depth_attn.anchor_kv." + lstr + ".weight");

    std::vector<float> hn(D), kv(2 * d);
    rms_norm(h_stream_8192, norm_w.data_f32.data(), D, hn.data());
    matvec(kv_w, hn.data(), kv.data());

    bank.keys[anchor_layer].assign(kv.begin(), kv.begin() + d);
    bank.vals[anchor_layer].assign(kv.begin() + d, kv.end());
}

void llama_cortical_depth_attend_back(
        const llama_cortical_router     & router,
        uint32_t                          receiver_layer,
        const llama_cortical_depth_bank & bank,
        float                           * h_stream_8192_inout,
        std::vector<float>              * out_layer_weights) {
    std::vector<uint32_t> elig;
    for (uint32_t a : router.hp.anchor_layers) {
        if (a < receiver_layer && bank.keys.find(a) != bank.keys.end()) elig.push_back(a);
    }
    if (elig.empty()) return;

    const uint32_t D = router.hp.stream_state_dim();
    const uint32_t d = router.hp.depth_bottleneck_dim;
    const uint32_t H = router.hp.depth_num_heads;
    const uint32_t hd = d / H;
    const std::string lstr = std::to_string(receiver_layer);

    const auto & r_norm = router.require("cortical.depth_attn.recv_norms." + lstr + ".weight");
    const auto & r_q    = router.require("cortical.depth_attn.recv_q." + lstr + ".weight");
    const auto & r_out  = router.require("cortical.depth_attn.recv_out." + lstr + ".weight");
    const auto & r_bias = router.require("cortical.depth_attn.recv_biases." + lstr);
    const auto & r_gate = router.require("cortical.depth_attn.recv_gates." + lstr);

    std::vector<float> hn(D), q(d);
    rms_norm(h_stream_8192_inout, r_norm.data_f32.data(), D, hn.data());
    matvec(r_q, hn.data(), q.data());

    const uint64_t M = elig.size();
    const uint64_t bias_stride = r_bias.ne[0];
    const float inv_sqrt_hd = 1.0f / std::sqrt(float(hd));
    const float inv_temp    = 1.0f / std::max(0.25f, router.hp.depth_temp);

    std::vector<float> ctx(d, 0.0f);
    if (out_layer_weights) out_layer_weights->assign(M, 0.0f);

    for (uint32_t h = 0; h < H; ++h) {
        std::vector<float> logits(M, 0.0f);
        float max_l = -1e30f;
        for (uint64_t m = 0; m < M; ++m) {
            const auto & km = bank.keys.at(elig[m]);
            double dot = 0.0;
            for (uint32_t j = 0; j < hd; ++j) {
                dot += double(q[h * hd + j]) * double(km[h * hd + j]);
            }
            float l = (float(dot) * inv_sqrt_hd + r_bias.data_f32[h * bias_stride + m]) * inv_temp;
            if (router.hp.early_anchor_boost != 0.0f && elig[m] <= router.hp.ple_layer_idx) {
                l += router.hp.early_anchor_boost;
            }
            logits[m] = l;
            if (l > max_l) max_l = l;
        }
        double denom = 0.0;
        std::vector<float> probs(M, 0.0f);
        for (uint64_t m = 0; m < M; ++m) {
            probs[m] = std::exp(logits[m] - max_l);
            denom += probs[m];
        }
        for (uint64_t m = 0; m < M; ++m) {
            probs[m] = float(probs[m] / denom);
            if (out_layer_weights) (*out_layer_weights)[m] += probs[m] / float(H);
            const auto & vm = bank.vals.at(elig[m]);
            for (uint32_t j = 0; j < hd; ++j) {
                ctx[h * hd + j] += probs[m] * vm[h * hd + j];
            }
        }
    }

    std::vector<float> delta(D);
    matvec(r_out, ctx.data(), delta.data());
    const float g = std::tanh(r_gate.data_f32[0]);
    for (uint32_t i = 0; i < D; ++i) {
        h_stream_8192_inout[i] += g * delta[i];
    }
}

float llama_cortical_loop_continue_prob(
        const llama_cortical_router & router,
        uint32_t                      block_start,
        uint32_t                      block_end,
        const float                 * h_stream_8192) {
    const uint32_t D = router.hp.stream_state_dim();
    const std::string bk = std::to_string(block_start) + "_" + std::to_string(block_end);
    const auto & n_w = router.require("cortical.looper.controllers." + bk + ".0.weight");
    const auto & l1  = router.require("cortical.looper.controllers." + bk + ".1.weight");
    const auto & l2  = router.require("cortical.looper.controllers." + bk + ".3.weight");
    const auto & b2  = router.require("cortical.looper.controllers." + bk + ".3.bias");

    std::vector<float> hn(D), hid(l1.ne[1]);
    rms_norm(h_stream_8192, n_w.data_f32.data(), D, hn.data());
    matvec(l1, hn.data(), hid.data());
    for (float & v : hid) v = silu(v);
    float logit = 0.0f;
    matvec(l2, hid.data(), &logit, b2.data_f32.data());
    return sigmoid(logit + router.hp.deep_focus_loop_offset);
}

float llama_cortical_topdown_reentry_gate(
        const llama_cortical_router & router,
        const float                 * h_exec_stream_8192,
        std::unordered_map<uint32_t, std::vector<float>> * out_feedback_by_target) {
    const uint32_t D  = router.hp.stream_state_dim();
    const uint32_t df = router.hp.reentry_bottleneck_dim;
    const auto & en   = router.require("cortical.topdown.exec_norm.weight");
    const auto & ed   = router.require("cortical.topdown.exec_down.weight");
    const auto & gw   = router.require("cortical.topdown.reentry_gate_proj.weight");
    const auto & gb   = router.require("cortical.topdown.reentry_gate_proj.bias");

    std::vector<float> hn(D), z(df);
    rms_norm(h_exec_stream_8192, en.data_f32.data(), D, hn.data());
    matvec(ed, hn.data(), z.data());
    for (float & v : z) v = silu(v);
    float logit = 0.0f;
    matvec(gw, z.data(), &logit, gb.data_f32.data());
    const float g = sigmoid(logit);

    if (out_feedback_by_target) {
        out_feedback_by_target->clear();
        for (uint32_t tgt : router.hp.reentry_targets) {
            const auto & up = router.require("cortical.topdown.target_up." + std::to_string(tgt) + ".weight");
            std::vector<float> fb(D);
            matvec(up, z.data(), fb.data());
            for (float & v : fb) v *= g;
            (*out_feedback_by_target)[tgt] = std::move(fb);
        }
    }
    return g;
}

llama_cortical_latent_result llama_cortical_latent_step(
        const llama_cortical_router & router,
        const float                 * h_exec_2048,
        uint32_t                      step_idx,
        float                         target_embed_rms,
        uint64_t                      rng_seed) {
    const uint32_t d_h = router.hp.hidden_size;
    const uint32_t d_b = router.hp.latent_bottleneck_dim;

    // 1. Learned autonomous halting controller: decides whether to take another continuous latent step!
    const auto & h0 = router.require("cortical.latent.halt_head.0.weight");
    const auto & h1 = router.require("cortical.latent.halt_head.1.weight");
    const auto & h3 = router.require("cortical.latent.halt_head.3.weight");
    const auto & b3 = router.require("cortical.latent.halt_head.3.bias");

    std::vector<float> h_hn(d_h), h_mid(d_b);
    rms_norm(h_exec_2048, h0.data_f32.data(), d_h, h_hn.data());
    matvec(h1, h_hn.data(), h_mid.data());
    for (float & v : h_mid) v = silu(v);
    float halt_logit = 0.0f;
    matvec(h3, h_mid.data(), &halt_logit, b3.data_f32.data());
    const float p_cont = sigmoid(halt_logit + router.hp.deep_focus_latent_off);

    llama_cortical_latent_result res;
    res.p_continue      = p_cont;
    res.should_continue = (p_cont >= router.hp.latent_halt_threshold) && (step_idx < router.hp.max_latent_steps);
    if (!res.should_continue) return res;

    // 2. Norm-matched continuous latent thought projector: h_exec -> z_{s+1} on tok_embd hypersphere!
    const auto & in_n  = router.require("cortical.latent.in_norm.weight");
    const auto & down  = router.require("cortical.latent.down.weight");
    const auto & up    = router.require("cortical.latent.up.weight");
    const auto & sembs = router.require("cortical.latent.step_embeds");
    const auto & egain = router.require("cortical.latent.embed_rms_gain");

    std::vector<float> hn(d_h), bot(d_b), delta(d_h);
    rms_norm(h_exec_2048, in_n.data_f32.data(), d_h, hn.data());
    matvec(down, hn.data(), bot.data());

    const uint32_t s_clamped = std::min(step_idx, router.hp.max_latent_steps - 1);
    const float *  s_row     = sembs.data_f32.data() + uint64_t(s_clamped) * d_b;
    for (uint32_t i = 0; i < d_b; ++i) bot[i] = silu(bot[i] + s_row[i]);
    matvec(up, bot.data(), delta.data());

    res.z_embed.resize(d_h);
    double ss = 0.0;
    for (uint32_t i = 0; i < d_h; ++i) {
        const float r = hn[i] + delta[i];
        res.z_embed[i] = r;
        ss += double(r) * double(r);
    }
    const float gain  = std::min(5.0f, std::max(0.2f, std::fabs(egain.data_f32[0])));
    const float scale = (target_embed_rms * gain) / std::sqrt(float(ss / double(d_h)) + 1e-6f);
    for (uint32_t i = 0; i < d_h; ++i) res.z_embed[i] *= scale;

    // Optional intermediate associative exploration (never applied on final continuous step)
    if (router.hp.latent_explore_std > 0.0f && step_idx + 1 < router.hp.max_latent_steps) {
        std::mt19937_64 rng(rng_seed ? rng_seed : (0xA110E001ULL + step_idx));
        std::normal_distribution<float> nd(0.0f, router.hp.latent_explore_std * target_embed_rms);
        for (uint32_t i = 0; i < d_h; ++i) res.z_embed[i] += nd(rng);
    }
    return res;
}

void llama_cortical_latent_blend(
        const llama_cortical_router & router,
        const float                 * h_exec_0,
        const float                 * accum_delta,
        float                       * h_out_2048) {
    const uint32_t d_h = router.hp.hidden_size;
    const float mix = std::tanh(router.require("cortical.latent.latent_mix_scale").data_f32[0]);
    for (uint32_t i = 0; i < d_h; ++i) {
        h_out_2048[i] = h_exec_0[i] + mix * accum_delta[i];
    }
}

// ---------------------------------------------------------------------------
// ggml graph wiring (see llama-cortical-graph.h). Math mirrors the PyTorch
// reference in cortical_qwen4/cortical_modules.py and the CPU functions above.
// ---------------------------------------------------------------------------

#include "ggml-backend.h"

#include <mutex>

namespace {

ggml_tensor * cort_w(llama_cortical_ggml_state * st, const std::string & name) {
    auto it = st->w.find(name);
    if (it == st->w.end()) {
        throw std::runtime_error("Missing cortical ggml tensor: " + name);
    }
    return it->second;
}

// RMSNorm over ne0 with learned weight, eps 1e-6 (reference RMSNorm)
ggml_tensor * cort_rms(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * w) {
    return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, 1e-6f), w);
}

float cort_scalar(const llama_cortical_router * r, const std::string & name) {
    return r->require(name).data_f32[0];
}

} // namespace

llama_cortical_ggml_state * llama_cortical_ggml_ensure(const llama_cortical_router * router) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    auto * r = const_cast<llama_cortical_router *>(router);
    if (r->ggml_state) {
        return static_cast<llama_cortical_ggml_state *>(r->ggml_state);
    }

    auto * st = new llama_cortical_ggml_state();

    ggml_init_params params = {
        /*.mem_size   =*/ r->tensors.size() * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    st->ctx = ggml_init(params);
    if (!st->ctx) {
        delete st;
        throw std::runtime_error("cortical: failed to create ggml context");
    }

    for (const auto & kv : r->tensors) {
        const auto & t = kv.second;
        int64_t ne[4] = { 1, 1, 1, 1 };
        for (size_t i = 0; i < t.ne.size() && i < 4; ++i) {
            ne[i] = (int64_t) t.ne[i];
        }
        // matrices as F16 (halves the 440MB F32 upload), vectors stay F32
        const ggml_type type = t.ne.size() >= 2 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * gt = ggml_new_tensor(st->ctx, type, (int) std::max<size_t>(t.ne.size(), 1), ne);
        ggml_set_name(gt, t.name.c_str());
        st->w[t.name] = gt;
    }

    // prefer a GPU device (Metal on the Mac), fall back to CPU
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (!dev) {
        ggml_free(st->ctx);
        delete st;
        throw std::runtime_error("cortical: no ggml backend device");
    }
    st->buf = ggml_backend_alloc_ctx_tensors_from_buft(st->ctx, ggml_backend_dev_buffer_type(dev));
    if (!st->buf) {
        ggml_free(st->ctx);
        delete st;
        throw std::runtime_error("cortical: failed to allocate weight buffer");
    }

    std::vector<ggml_fp16_t> tmp;
    for (const auto & kv : r->tensors) {
        const auto & t  = kv.second;
        ggml_tensor * gt = st->w[t.name];
        if (gt->type == GGML_TYPE_F16) {
            tmp.resize(t.data_f32.size());
            for (size_t i = 0; i < t.data_f32.size(); ++i) {
                tmp[i] = ggml_fp32_to_fp16(t.data_f32[i]);
            }
            ggml_backend_tensor_set(gt, tmp.data(), 0, tmp.size() * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_set(gt, t.data_f32.data(), 0, t.data_f32.size() * sizeof(float));
        }
    }

    r->ggml_state = st;
    return st;
}

void llama_cortical_ggml_free(llama_cortical_router * router) {
    if (!router || !router->ggml_state) {
        return;
    }
    auto * st = static_cast<llama_cortical_ggml_state *>(router->ggml_state);
    if (st->buf) {
        ggml_backend_buffer_free(st->buf);
    }
    if (st->ctx) {
        ggml_free(st->ctx);
    }
    delete st;
    router->ggml_state = nullptr;
}

void llama_cortical_graph_encode_anchor(
        ggml_context * ctx0, const llama_cortical_router * router, uint32_t il,
        ggml_tensor * h, llama_cortical_bank & bank) {
    auto * st = llama_cortical_ggml_ensure(router);
    const int64_t d  = router->hp.depth_bottleneck_dim;
    const int64_t nt = h->ne[1];
    const std::string l = std::to_string(il);

    ggml_tensor * hn = cort_rms(ctx0, h, cort_w(st, "cortical.depth_attn.anchor_norms." + l + ".weight"));
    ggml_tensor * kv = ggml_mul_mat(ctx0, cort_w(st, "cortical.depth_attn.anchor_kv." + l + ".weight"), hn); // [2d, nt]
    ggml_tensor * k  = ggml_view_2d(ctx0, kv, d, nt, kv->nb[1], 0);
    ggml_tensor * v  = ggml_view_2d(ctx0, kv, d, nt, kv->nb[1], ggml_row_size(kv->type, d));
    bank[il] = { ggml_cont(ctx0, k), ggml_cont(ctx0, v) };
}

ggml_tensor * llama_cortical_graph_attend_back(
        ggml_context * ctx0, const llama_cortical_router * router, uint32_t il,
        ggml_tensor * h, const llama_cortical_bank & bank) {
    std::vector<uint32_t> elig;
    for (uint32_t a : router->hp.anchor_layers) {
        if (a < il && bank.count(a)) {
            elig.push_back(a);
        }
    }
    if (elig.empty()) {
        return h;
    }

    auto * st = llama_cortical_ggml_ensure(router);
    const int64_t d  = router->hp.depth_bottleneck_dim;
    const int64_t H  = router->hp.depth_num_heads;
    const int64_t hd = d / H;
    const int64_t nt = h->ne[1];
    const int64_t M  = (int64_t) elig.size();
    const std::string l = std::to_string(il);

    ggml_tensor * hn = cort_rms(ctx0, h, cort_w(st, "cortical.depth_attn.recv_norms." + l + ".weight"));
    ggml_tensor * q  = ggml_mul_mat(ctx0, cort_w(st, "cortical.depth_attn.recv_q." + l + ".weight"), hn); // [d, nt]
    q = ggml_reshape_3d(ctx0, q, hd, H, nt);

    // logits [M, H, nt]: per-anchor head-wise dot, scaled, plus layer-pair bias
    ggml_tensor * logits = nullptr;
    for (int64_t m = 0; m < M; ++m) {
        ggml_tensor * k = ggml_reshape_3d(ctx0, bank.at(elig[m]).first, hd, H, nt);
        ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, q, k)); // [1, H, nt]
        s = ggml_scale(ctx0, s, 1.0f / std::sqrt((float) hd));
        logits = logits ? ggml_concat(ctx0, logits, s, 0) : s;
    }
    ggml_tensor * bias = cort_w(st, "cortical.depth_attn.recv_biases." + l); // ne [M, H]
    bias = ggml_reshape_3d(ctx0, ggml_cast(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, bias, M, H, bias->nb[1], 0)), GGML_TYPE_F32), M, H, 1);
    logits = ggml_add(ctx0, logits, bias);
    logits = ggml_scale(ctx0, logits, 1.0f / std::max(0.25f, router->hp.depth_temp));
    if (router->hp.early_anchor_boost != 0.0f) {
        // boost early (PLE) anchors: constant row vector over M
        bool any = !elig.empty() && elig[0] <= router->hp.ple_layer_idx;
        if (any) {
            // early anchors are the first rows (anchor_layers is sorted)
            int64_t n_early = 0;
            while (n_early < M && elig[n_early] <= router->hp.ple_layer_idx) {
                ++n_early;
            }
            ggml_tensor * head = ggml_view_3d(ctx0, logits, n_early, H, nt, logits->nb[1], logits->nb[2], 0);
            head = ggml_scale_bias(ctx0, head, 1.0f, router->hp.early_anchor_boost);
            if (n_early < M) {
                ggml_tensor * tail = ggml_view_3d(ctx0, logits, M - n_early, H, nt,
                        logits->nb[1], logits->nb[2], ggml_row_size(logits->type, n_early));
                logits = ggml_concat(ctx0, ggml_cont(ctx0, head), ggml_cont(ctx0, tail), 0);
            } else {
                logits = ggml_cont(ctx0, head);
            }
        }
    }
    ggml_tensor * probs = ggml_soft_max(ctx0, logits); // over M (ne0)

    ggml_tensor * ctx = nullptr;
    for (int64_t m = 0; m < M; ++m) {
        ggml_tensor * v = ggml_reshape_3d(ctx0, bank.at(elig[m]).second, hd, H, nt);
        ggml_tensor * p = ggml_view_3d(ctx0, probs, 1, H, nt, probs->nb[1], probs->nb[2],
                ggml_row_size(probs->type, 1) * m);
        ggml_tensor * term = ggml_mul(ctx0, v, p);
        ctx = ctx ? ggml_add(ctx0, ctx, term) : term;
    }
    ctx = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ctx), d, nt);

    ggml_tensor * delta = ggml_mul_mat(ctx0, cort_w(st, "cortical.depth_attn.recv_out." + l + ".weight"), ctx);
    const float g = std::tanh(cort_scalar(router, "cortical.depth_attn.recv_gates." + l));
    return ggml_add(ctx0, h, ggml_scale(ctx0, delta, g));
}

ggml_tensor * llama_cortical_graph_loop_prob(
        ggml_context * ctx0, const llama_cortical_router * router,
        uint32_t block_start, uint32_t block_end, ggml_tensor * h) {
    auto * st = llama_cortical_ggml_ensure(router);
    const std::string bk = std::to_string(block_start) + "_" + std::to_string(block_end);
    ggml_tensor * hn  = cort_rms(ctx0, h, cort_w(st, "cortical.looper.controllers." + bk + ".0.weight"));
    ggml_tensor * hid = ggml_silu(ctx0, ggml_mul_mat(ctx0, cort_w(st, "cortical.looper.controllers." + bk + ".1.weight"), hn));
    ggml_tensor * logit = ggml_mul_mat(ctx0, cort_w(st, "cortical.looper.controllers." + bk + ".3.weight"), hid); // [1, nt]
    const float bias = cort_scalar(router, "cortical.looper.controllers." + bk + ".3.bias");
    logit = ggml_scale_bias(ctx0, logit, 1.0f, bias + router->hp.deep_focus_loop_offset);
    return ggml_sigmoid(ctx0, logit);
}

ggml_tensor * llama_cortical_graph_loop_step(
        ggml_context * ctx0, const llama_cortical_router * router,
        uint32_t block_start, uint32_t block_end, uint32_t iter) {
    auto * st = llama_cortical_ggml_ensure(router);
    const std::string bk = std::to_string(block_start) + "_" + std::to_string(block_end);
    ggml_tensor * embeds = cort_w(st, "cortical.looper.step_embeds." + bk); // ne [dc, max_loops]
    const int64_t dc = embeds->ne[0];
    const int64_t col = std::min<int64_t>(iter, embeds->ne[1] - 1);
    ggml_tensor * e = ggml_view_2d(ctx0, embeds, dc, 1, embeds->nb[1], embeds->nb[1] * col);
    return ggml_mul_mat(ctx0, cort_w(st, "cortical.looper.loop_in_projs." + bk + ".weight"), ggml_cast(ctx0, ggml_cont(ctx0, e), GGML_TYPE_F32)); // [D, 1]
}

ggml_tensor * llama_cortical_graph_reentry(
        ggml_context * ctx0, const llama_cortical_router * router, ggml_tensor * h,
        std::map<uint32_t, ggml_tensor *> & fb) {
    auto * st = llama_cortical_ggml_ensure(router);
    ggml_tensor * hn = cort_rms(ctx0, h, cort_w(st, "cortical.topdown.exec_norm.weight"));
    ggml_tensor * z  = ggml_silu(ctx0, ggml_mul_mat(ctx0, cort_w(st, "cortical.topdown.exec_down.weight"), hn));
    ggml_tensor * logit = ggml_mul_mat(ctx0, cort_w(st, "cortical.topdown.reentry_gate_proj.weight"), z);
    logit = ggml_scale_bias(ctx0, logit, 1.0f, cort_scalar(router, "cortical.topdown.reentry_gate_proj.bias"));
    ggml_tensor * g = ggml_sigmoid(ctx0, logit); // [1, nt]

    fb.clear();
    for (uint32_t tgt : router->hp.reentry_targets) {
        ggml_tensor * up = ggml_mul_mat(ctx0,
                cort_w(st, "cortical.topdown.target_up." + std::to_string(tgt) + ".weight"), z);
        fb[tgt] = ggml_mul(ctx0, up, g);
    }
    return g;
}
