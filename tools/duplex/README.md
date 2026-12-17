# `llama-duplex` — Model-Agnostic Full-Duplex Concurrent Prefill + Output for `llama.cpp`

`llama-duplex` lets **any GGUF model** supported by `llama.cpp` (Dense/GQA/MoE Transformers, Mamba, and 3:1 Gated DeltaNet hybrids like `Qwen4-35B-A3B` / `Attune-Au2`) process incoming prefill tokens **while outputting live tokens at the same time**.

## Two operating modes

1. **`--mode dual-stream` (Simultaneous Parallel Prefill + Output in ONE `llama_decode()` batch)**
   - Packs `seq 0` (`--prefill-chunk` input tokens) and `seq 1` (live output decode token) into the **exact same `llama_batch`** and runs a single `llama_decode(ctx, batch)` weight-read pass.
   - Streams live output starting at **0.0% prefill** (eliminating multi-minute TTFT waits on long prompts), then hands off seamlessly to `seq 0`'s completed KV/recurrent cache for the full-context final synthesis with zero re-prefill.

2. **`--mode interleaved` (Unified Single-Stream Causal Full-Duplex + Early-Exit + `--async-stdin`)**
   - Uses a single unified causal KV/recurrent sequence (`seq 0`) for 100% cross-chunk coherence on any architecture.
   - Feeds input in live chunks (`[DUPLEX_IN chunk k/N] ... [/DUPLEX_IN]`) and immediately streams `[DUPLEX_OUT]` live thoughts/alerts after each chunk (`<|duplex_yield|>` resumes prefilling the next chunk; `<|duplex_done|>` triggers mid-stream **early-exit**, halting remaining prefill as soon as the bug/answer is found!).
   - With `--async-stdin`, a non-blocking POSIX `poll()` thread listens for live user/tool input while the model is generating and injects new tokens directly into the live KV/recurrent cache mid-generation.

## Build & Run

```bash
cmake -B build_cpu -DLLAMA_CURL=OFF && cmake --build build_cpu --target llama-duplex -j$(nproc)

# Dual-stream concurrent prefill + output on ANY GGUF model
./build_cpu/bin/llama-duplex -m model.gguf --mode dual-stream \
  --prefill-chunk 256 --dual-out-max 32 -n 256 -c 131072 -b 2048 -ub 2048 --kv-q8 \
  -f long_log.txt --final-question "Diagnose the critical regression."

# Unified interleaved full-duplex with Attune-Au2 LoRA + early-exit + async stdin
./build_cpu/bin/llama-duplex -m Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --lora attune_au2_lora.gguf --mode interleaved --async-stdin \
  --prefill-chunk 256 --chunk-max-tokens 48 -n 512 -c 131072 --kv-q8 \
  -f long_log.txt --final-question "Locate CRITICAL_BUG and patch it."
```
