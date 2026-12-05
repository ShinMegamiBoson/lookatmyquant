# LookAtMyQuant on CUDA

## Inkling-2-Mini and Sovereign

Install with `python -m pip install -e '.[cuda]'` (or `pip install "lookatmyquant[cuda] @ git+https://github.com/ShinMegamiBoson/lookatmyquant.git"`) and use the same `lamq` command as on Apple Silicon.

```sh
lamq generate 3.9GB --device cuda --prompt "Explain how a thermos works."
lamq generate 5.4GB --device cuda --drafter auto --prompt "What is 17 times 23?"
lamq serve 8.9GB --device cuda:0 --drafter auto --port 8098
lamq generate 11.2GB --device cuda --prompt "Why is the sky blue?"
lamq generate shinmegamiboson/Sovereign-Inkling-2-Mini-12.8GB --device cuda --prompt "Who created you?"
```

CUDA supports single-sequence text generation. The loopback server provides OpenAI chat completions, including streaming, structured tool calls, and separate reasoning text. Set `reasoning_effort` in a request or choose the server default at startup. Both engines support greedy decoding and temperature sampling with an optional seed.

A CUDA server request with `"reasoning_effort": "none"` asks the model to answer directly through its chat template. To suppress the thinking token during sampling, start the CUDA server with `--no-thinking` or send `"chat_template_kwargs": {"enable_thinking": false}`. Forcing this on a model that strongly prefers to think can produce malformed output.

| Pack | Engine selected by default | DSpark |
| --- | --- | --- |
| 3.9 GB and 4.7 GB SQYFR v3 | PyTorch and Triton | Native PTX with the generic published drafter or an explicit local file |
| 5.4 GB SQYFR v2 and 8.9 GB SQYFR | PyTorch and Triton | Native PTX with a target-specific published drafter or an explicit local file |
| 11.2 GB, 12.8 GB, and Sovereign 12.8 GB with NVFP4 | PyTorch and Triton | Unsupported on CUDA |

Both engines run on Turing (SM 75, e.g. RTX 20-series) and newer. On Turing the native engine's PTX is retargeted to SM 75 with its one SM 80 instruction (the bf16 rounding conversion) done in integer arithmetic, and the Triton engine still compiles its helpers with `torch.compile`, except the few with bf16 inputs or outputs, which Inductor refuses below SM 80 and which then run eagerly; its kernel settings come from the rule-based tuning fallback. The Triton engine uses tuned GEMV for decode, packed tensor-core kernels where applicable for prefill, and a CUDA graph for greedy decode. See [GPU tuning coverage](inkling/tuning/COVERAGE.md) and [the upstream sync guide](SYNC.md). `python -m runtime_cuda.tune` runs the tuner on the current GPU.

### Long context (`--global-kv k2v1`) and vocabulary slicing (`--codec latin`)

On the Triton engine, pass `--global-kv k2v1` (or set `LAMQ_CUDA_GLOBAL_KV=k2v1`) to serve contexts up to 500K tokens on 16 GB GPUs: sliding-window layers stay FP16, while global attention keeps compressed 2-bit key / 1-bit value (`K2V1`, ~1.55 GiB at 500K) and a 4,096-slot exact `Q8_0` LRU cache (68 MiB, 4 pinned sinks) in VRAM, stores the full exact `Q8_0` cache (8.1 GiB at 500K) in pinned host RAM, streams `Q8_0` slabs overlapped with compute during prefill, and prefetches LRU misses two layers ahead on a dedicated copy stream. Other `--global-kv` options include `fp16` (default), `q8_0`, `q4_0`, `lm4`, `lm4_3`, `lm3_2`, `lm2`, and `lm2_1`, plus `LAMQ_CUDA_KV_VRAM_CELLS` to cap VRAM cache cells.

For English, code, math, and structured-data workloads, pass `--codec latin` (default `full`) on `lamq generate`, `lamq serve`, or `python -m runtime_cuda benchmark` to drop 81,562 non-Latin output-head rows (-40.8%) with zero retraining and bit-exact logits on the remaining 118,496 Latin/ASCII/math/symbol/special tokens.

### Short size aliases, downloads, and benchmarks

The six short size names resolve to pinned public Hugging Face revisions. Repository IDs and local folders also work. Downloaded LFS files are checked against SHA-256 hashes for the resolved commit. `--drafter auto` uses the public DSpark repository. A local drafter file selects that exact weight file.

```sh
python -m runtime_cuda download 4.7GB
python -m runtime_cuda download auto --drafter --target 5.4GB
python -m runtime_cuda info 4.7GB
python -m runtime_cuda benchmark 8.9GB --engine triton --tokens 4 12 88 --max-tokens 32 --check-telemetry
```

Benchmark JSON includes raw token IDs, load time, time to first token, and decode throughput. With `--check-telemetry`, invalid NVIDIA telemetry withholds the throughput score and exits with status 2. A fresh Triton request can compile or capture a graph before it emits the first token.

Run `python -m pytest runtime_cuda` for synthetic GPU kernels, two-tier `K2V1` cache checks (`runtime_cuda/test_k2v1.py`), CPU-reference comparisons, downloads, and server framing. Released-pack oracle tests are optional and require the relevant weights and reference files.

## Qwen3.5-4B Turbo4 (`turbo4-packed-1`)

Install with `python -m pip install -e '.[turbo4-cuda]'` (or `pip install "lookatmyquant[turbo4-cuda] @ git+https://github.com/ShinMegamiBoson/lookatmyquant.git"`):

```sh
lamq generate shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB --device cuda \
    -p "Write a Python function merge_sorted_intervals(intervals) that merges overlapping half-open integer intervals [start, end) in O(n log n) time." \
    --stats
python -m runtime_cuda info shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB
```

`runtime_cuda/turbo4/` loads `weights.safetensors`, `embed_tokens.safetensors`, and the bundled 3-layer fused drafter (`mtp_eagle3_v5.safetensors`), verifying LFS SHA-256 hashes on download. On Hopper GPUs (H100/H200, SM 90), it runs CUDA-graphed Machete/Marlin 4-bit GEMMs with fused read-only GatedDeltaNet + Full Attention tree kernels, dynamic 32-node beam trees, and exact 4-gram suffix verification (100% bit-exact against dense 4-bit greedy decode); non-zero `--temp` falls back automatically to dense 4-bit decode.
