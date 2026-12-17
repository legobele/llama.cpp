#pragma once

#include "llama-cortical.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <map>
#include <string>
#include <utility>

// ggml graph wiring for the cortical router. All helpers operate on the flat
// 4-stream residual [stream_state_dim, n_tokens] (stream-major, matching the
// [n_embd, hc, n_tokens] res_hc memory layout).

struct llama_cortical_ggml_state {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::map<std::string, ggml_tensor *> w;
};

// upload router weights (F16 matrices, F32 norms/biases) on first use
llama_cortical_ggml_state * llama_cortical_ggml_ensure(const llama_cortical_router * router);
void llama_cortical_ggml_free(llama_cortical_router * router);

using llama_cortical_bank = std::map<uint32_t, std::pair<ggml_tensor *, ggml_tensor *>>; // anchor -> (K, V) [d, nt]

// encode anchor snapshot of h [D, nt] into bank
void llama_cortical_graph_encode_anchor(
        ggml_context * ctx0, const llama_cortical_router * router, uint32_t il,
        ggml_tensor * h, llama_cortical_bank & bank);

// depth-attend back from receiver layer il, returns updated h [D, nt]
ggml_tensor * llama_cortical_graph_attend_back(
        ggml_context * ctx0, const llama_cortical_router * router, uint32_t il,
        ggml_tensor * h, const llama_cortical_bank & bank);

// per-token loop continue probability [1, nt]
ggml_tensor * llama_cortical_graph_loop_prob(
        ggml_context * ctx0, const llama_cortical_router * router,
        uint32_t block_start, uint32_t block_end, ggml_tensor * h);

// step-identity injection vector [D, 1] for loop iteration iter (>= 1)
ggml_tensor * llama_cortical_graph_loop_step(
        ggml_context * ctx0, const llama_cortical_router * router,
        uint32_t block_start, uint32_t block_end, uint32_t iter);

// top-down feedback: returns gate g [1, nt], fills fb[target] = [D, nt]
ggml_tensor * llama_cortical_graph_reentry(
        ggml_context * ctx0, const llama_cortical_router * router, ggml_tensor * h,
        std::map<uint32_t, ggml_tensor *> & fb);
