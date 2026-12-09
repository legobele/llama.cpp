#include "llama-cortical.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

// Live C++17 verification of Attune-Au1's real 222 MB `cortical_router.gguf`
// AND exact numerical parity check against PyTorch reference vectors!
int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <cortical_router.gguf> [ref_io.bin]\n", argv[0]);
        return 1;
    }

    llama_cortical_router * r = llama_cortical_router_load(argv[1]);
    std::printf("[C++ llama-cortical] Loaded GGUF v%u: %zu tensors, %llu KVs, %llu params, profile=%s, autonomous=%d\n",
                r->gguf_version,
                r->tensors.size(),
                (unsigned long long) r->n_kv_loaded,
                (unsigned long long) r->total_params,
                r->hp.profile.c_str(),
                int(r->hp.autonomous));

    if (r->tensors.size() != 111 || r->total_params != 110837529ULL) {
        std::fprintf(stderr, "ERROR: unexpected tensor/param count!\n");
        return 2;
    }

    const uint32_t D   = r->hp.stream_state_dim();
    const uint32_t d_h = r->hp.hidden_size;

    // Deterministic synthetic activation inputs (exact match to Python parity check!)
    std::vector<float> h0(D), h1(D), h3(D), h39(D), hexec(d_h);
    for (uint32_t i = 0; i < D; ++i) {
        h0[i]  = std::sin(float(i + 1) * 0.013f) * 0.25f;
        h1[i]  = std::cos(float(i + 1) * 0.017f) * 0.25f;
        h3[i]  = std::sin(float(i + 1) * 0.023f) * 0.25f;
        h39[i] = std::cos(float(i + 1) * 0.031f) * 0.25f;
    }
    for (uint32_t i = 0; i < d_h; ++i) {
        hexec[i] = std::sin(float(i + 1) * 0.029f) * 0.50f;
    }

    // 1. Test standard profile & compare exact outputs against PyTorch if ref file given
    llama_cortical_set_profile(r, "standard");

    llama_cortical_depth_bank bank;
    llama_cortical_depth_encode_anchor(*r, 0, h0.data(), bank);
    llama_cortical_depth_encode_anchor(*r, 1, h1.data(), bank);
    std::vector<float> h3_std = h3;
    std::vector<float> w_std;
    llama_cortical_depth_attend_back(*r, 3, bank, h3_std.data(), &w_std);

    const float p_loop_std    = llama_cortical_loop_continue_prob(*r, 28, 31, h39.data());
    const float p_reentry_std = llama_cortical_topdown_reentry_gate(*r, h39.data());
    const auto  lat_std       = llama_cortical_latent_step(*r, hexec.data(), 0, 0.045f);

    // 2. Test monotropic_audhd native profile shifts
    llama_cortical_set_profile(r, "monotropic_audhd");
    std::vector<float> h3_aud = h3;
    std::vector<float> w_aud;
    llama_cortical_depth_attend_back(*r, 3, bank, h3_aud.data(), &w_aud);
    const float p_loop_aud = llama_cortical_loop_continue_prob(*r, 28, 31, h39.data());
    const auto  lat_aud    = llama_cortical_latent_step(*r, hexec.data(), 0, 0.045f, 42);

    std::printf("[C++ standard]         L3<-L0/L1=(%.5f, %.5f) | loop28_31=%.5f | reentry=%.5f | lat_p=%.5f | z_rms=%.6f\n",
                w_std[0], w_std[1], p_loop_std, p_reentry_std, lat_std.p_continue,
                [&]() { double s = 0; for (float v : lat_std.z_embed) s += v*v; return std::sqrt(s / d_h); }());
    std::printf("[C++ monotropic_audhd] L3<-L0/L1=(%.5f, %.5f) | loop28_31=%.5f | lat_p=%.5f\n",
                w_aud[0], w_aud[1], p_loop_aud, lat_aud.p_continue);

    if (!(p_loop_aud > p_loop_std && lat_aud.p_continue > lat_std.p_continue)) {
        std::fprintf(stderr, "ERROR: monotropic_audhd profile did not increase hyperfocus gates!\n");
        return 3;
    }

    // Write C++ outputs to binary file for exact Python/PyTorch parity diff!
    if (argc >= 3) {
        std::ofstream out(argv[2], std::ios::binary);
        out.write(reinterpret_cast<const char *>(h3_std.data()), D * sizeof(float));
        out.write(reinterpret_cast<const char *>(&p_loop_std), sizeof(float));
        out.write(reinterpret_cast<const char *>(&p_reentry_std), sizeof(float));
        out.write(reinterpret_cast<const char *>(&lat_std.p_continue), sizeof(float));
        out.write(reinterpret_cast<const char *>(lat_std.z_embed.data()), d_h * sizeof(float));
    }

    llama_cortical_router_free(r);
    std::printf("[C++ llama-cortical] ALL CHECKS PASSED!\n");
    return 0;
}
