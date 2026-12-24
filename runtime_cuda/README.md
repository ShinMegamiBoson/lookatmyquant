# LookAtMyQuant on CUDA

## Gemma 4 26B-A4B

LookAtMyQuant ships three standalone CUDA builds of `google/gemma-4-26B-A4B-it` (`11GB`, `8.5GB`, and `7.0GB`) alongside shared official shared-KV speculative drafters (`Gemma-4-26B-A4B-LookAtMyQuant-assistant`: `assistant_q4` 287 MB and `assistant_bf16` 839 MB) and four-tier SigLIP vision encoders (`Gemma-4-26B-A4B-LookAtMyQuant-vision`: `bf16`, `5.5bpw`, `4.0bpw`, `2.5bpw`). The `7.0GB` build loads in 7.03 GB of VRAM (7.98 GB peak decode with 16-bit assistant, wholly resident on an 8 GiB GPU) with `0.0` CUDA Graph replay difference across target and assistant graphs, decoding at 63.8 tok/s serial, 93.2 tok/s (`1.46×`) with `assistant_q4`, and 93.9 tok/s (`1.47×`) with `assistant_bf16` on NVIDIA H100 (`11GB`: 71.7 / 96.8 / 103.7 tok/s; `8.5GB`: 63.5 / 84.3 / 92.2 tok/s; 8,192-token prefill 2,748–2,854 tok/s). On 4 GB to 6 GB GPUs, `--preset 4gb` or `--preset 6gb` streams cold experts with exact `0.0` logit difference (3.94 GB peak VRAM and `91.6%` cache hit rate on `7.0GB` `4gb`), and full 262,144-token context allocates a 5.68 GB KV cache with `280 MiB` peak attention workspace.

```sh
# Resident on an 8 GiB+ NVIDIA GPU with 287 MB 4-bit official assistant
lamq generate shinmegamiboson/Gemma-4-26B-A4B-LookAtMyQuant-7.0GB \
    --device cuda --preset all --drafter auto -p "What is 17 times 23?" --max-tokens 512 --stats

# OpenAI, Anthropic, and Responses local server with 11.0 GB build, assistant, and vision
lamq serve shinmegamiboson/Gemma-4-26B-A4B-LookAtMyQuant-11GB \
    --device cuda --preset all --drafter auto --vision 4.0bpw --port 8080
```

## Mistral 5 Nano

LookAtMyQuant ships three quantized builds of `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`24GB`, `32GB`, and `38GB`) along with shared 3-step Multi-Token Prediction drafters (`Mistral-5-Nano-LookAtMyQuant-mtp`) and four-tier Pixtral vision encoders (`Mistral-5-Nano-LookAtMyQuant-vision`). The 24 GB build loads in 22.4 GiB of VRAM (22.7 GiB peak) on a single 24 GiB GPU with `0.0` CUDA Graph replay difference and achieves 46.7 tok/s at batch 1 and 152 tok/s at batch 8 on H100 (50.3 and 163 tok/s on B200). On 16 GB and 12 GB GPUs, `--preset 16gb` and `--preset 12gb` stream cold experts from host RAM using grouped MoE prefill (1,010–1,852 tok/s across 512–8,192 tokens on H100, reducing 8K host-to-GPU transfers from 171.4 to 29.2 GB). Across both resident and streaming presets, `lamq generate` and `lamq serve` also support native Tekken v15 tool calling (`"required"`, `"any"`, and named `tool_choice`), `top_p`/`top_k` sampling, and shared prefix caching.

Install with `pip install 'lookatmyquant[cuda]'` (or `python -m pip install -e '.[cuda]'` from a local clone):

```sh
# Resident on a 24 GiB+ NVIDIA GPU (22.4 GiB loaded VRAM)
lamq generate shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB \
    --device cuda --preset all -p "What is 17 times 23?" --stats

# Streaming on a 16 GB GPU with OpenAI server, MTP drafter, and Pixtral vision
lamq serve shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB \
    --device cuda --preset 16gb --drafter auto --vision auto --port 8080
```

## DeepSeek-V4.1-Flash-1214

[The Hugging Face collection](https://huggingface.co/collections/shinmegamiboson/deepseek-v41-flash-1214-lookatmyquant-6b20be2de33cc9d1f2403d3e) has six model sizes and four shared downloads. Choose a model by available memory. The smallest tier streams experts from disk or host memory, so it still needs 177 GB of storage before embeddings and Engram tables.

| Model alias | CUDA preset | Peak GPU memory (GB) | Peak host memory (GB) | Next token agreement |
|---|---|---:|---:|---:|
| `deepseek-v41-297gb` | `all` | 297.92 | 107.13 | 98.02% |
| `deepseek-v41-215gb` | `all` | 215.83 | 18.65 | 95.32% |
| `deepseek-v41-181gb` | `all` | 181.55 | 18.46 | 94.31% |
| `deepseek-v41-99gb` | 128gb | 99.19 | 183.48 | 91.74% |
| `deepseek-v41-69gb` | `80gb_h100` | 68.82 | 182.80 | 90.20% |
| `deepseek-v41-27gb` | `32gb_5090` | 26.55 | 242.86 | 93.78% |

The model cards report these NVIDIA measurements. Agreement is the share of 10,518 reasoning tokens for which the model and the reference chose the same next token. The default 8-bit Engram tables take another 203 GB on disk. Use `--engram fp4` for the 104 GB version.

Install with `pip install 'lookatmyquant[cuda]'` (or `python -m pip install -e '.[cuda]'` from a local clone). These commands use the 69 GB tier with the compressed DSpark drafter. Omit `--drafter` for ordinary decoding.

```sh
lamq download deepseek-v41-69gb --directory model --engram fp4 --drafter rtr2
lamq run model --device cuda --engram fp4 --drafter rtr2 -p "What is 17 times 23?"
python -m runtime_cuda bench model --engram fp4 --drafter rtr2
lamq serve model --device cuda --engram fp4 --drafter rtr2 --port 8080
```

```python
from runtime_cuda.deepseek_v41 import CUDARuntime

with CUDARuntime("model", preset="80gb_h100", host_ram_cache=True,
                 engram_format="fp4", dspark_variant="rtr2") as model:
    for text in model.stream_generate("What is 17 times 23?"):
        print(text, end="", flush=True)
```

Streaming tiers cache experts in host memory by default. Use `--no-host-ram-cache` to read cold experts directly from disk. For an existing download, keep the Engram directory beside the model under its repository name, or pass `engram_dir` to the constructor.

## Inkling-2-Mini and Sovereign

Install with `pip install 'lookatmyquant[cuda]'` (or `python -m pip install -e '.[cuda]'` from a local clone) and use the same `lamq` command as on Apple Silicon.

```sh
lamq generate shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9GB --device cuda --prompt "Explain how a thermos works."
lamq generate 5.4GB --device cuda --drafter auto --prompt "What is 17 times 23?"
lamq serve 8.9GB --device cuda:0 --drafter auto --port 8098
lamq generate shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-11.2GB --device cuda --prompt "Why is the sky blue?"
lamq generate shinmegamiboson/Sovereign-Inkling-2-Mini-12.8GB --device cuda --prompt "Who created you?"
```

CUDA supports single-sequence text generation. The loopback server provides OpenAI chat completions, including streaming, structured tool calls, and separate reasoning text. Set `reasoning_effort` in a request or choose the server default at startup. Both engines support greedy decoding and temperature sampling with an optional seed.

A CUDA server request with `"reasoning_effort": "none"` asks the model to answer directly through its chat template. To suppress the thinking token during sampling, start the CUDA server with `--no-thinking` or send `"chat_template_kwargs": {"enable_thinking": false}`. Forcing this on a model that strongly prefers to think can produce malformed output.

To load the latest Inkling weights on NVIDIA and Apple Silicon, use the full Hugging Face repository ID. A short name such as `5.4GB` selects an older CUDA checkpoint. Use `--revision` on CUDA to select a specific commit.

Use `--drafter auto` with `3.9GB`, `4.7GB`, `5.4GB` or `8.9GB` for speculative decoding on NVIDIA. These short names select the trellis models that the native CUDA engine supports.

| Pack | Engine selected by default | DSpark |
| --- | --- | --- |
| Current Inkling v4 packs | PyTorch and Triton | Apple Silicon only |
| 3.9 GB and 4.7 GB SQYFR v3 | PyTorch and Triton | Native PTX with the generic published drafter or an explicit local file |
| 5.4 GB SQYFR v2 and 8.9 GB SQYFR | PyTorch and Triton | Native PTX with a target-specific published drafter or an explicit local file |
| 11.2 GB, 12.8 GB, and Sovereign 12.8 GB with NVFP4 | PyTorch and Triton | Unsupported on CUDA |

The native engine requires an NVIDIA driver for Ampere (SM 80) or newer. The Triton engine uses tuned GEMV for decode, packed tensor-core kernels where applicable for prefill, and a CUDA graph for greedy decode. See [GPU tuning coverage](inkling/tuning/COVERAGE.md) and [the upstream sync guide](SYNC.md). `python -m runtime_cuda.tune` runs the tuner on the current GPU.

### Stacked 0.5 + 2-bit conditional streaming

CUDA runs [`Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB`](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB) (`inkling-stacked-mac-v1`) by adding 2-bit corrections to selected 0.5-bit experts (`0.64–8.53 GB` VRAM). Choose `--memory-preset` from `0.6gb`, `1.6gb` (default), `2.1gb`, `3.4gb`, `all`, or `d24`.

```sh
python -m runtime_cuda benchmark shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB --prompt "Compute 17 * 23 + 41 and give only the final integer." --memory-preset 1.6gb
```

Set the GPU expert cache with `--cache-mb` and the fraction of base experts kept on the GPU with `--hot-fraction`. The default preset budgets 9,200 MB of host memory for experts. Use `--cpu-cache-mb 0` to stream from disk or `--cpu-cold-compute` to run cache misses on the CPU. `--head-topk` controls how many tokens the model rescores, and `--no-prefetch` disables advance reads.

Stacked Inkling in v0.8.4 defaults to `--global-kv auto`. For long prompts, `--global-kv k2v1` keeps compressed keys and values on the GPU and streams 8-bit records from host memory. It processes 2,048 prompt tokens per chunk. Other formats use 512. Set `--prefill-chunk N` to change the size. The decode speed in `--stats` excludes one-time graph setup.

### Long context (`--global-kv k2v1`) and vocabulary slicing (`--codec latin`)

On Inkling's Triton engine, `lamq` defaults to `--global-kv auto`. It keeps FP16 if the request's cache leaves at least 1.5 GiB of GPU memory for execution. When memory is tight, as it can be for long contexts on 16 GB GPUs, it selects two-tier `k2v1`. Pass `--global-kv fp16`, `--global-kv k2v1`, or another supported format to override the choice. You can also set `LAMQ_CUDA_GLOBAL_KV` or `LAMQ_GLOBAL_KV`.

For contexts up to 500K tokens, sliding-window layers stay FP16. With `k2v1`, global attention keeps compressed 2-bit key / 1-bit value (`K2V1`, ~1.55 GiB at 500K) and a 4,096-slot exact `Q8_0` LRU cache (68 MiB, 4 pinned sinks) in VRAM, stores the full exact `Q8_0` cache (8.1 GiB at 500K) in pinned host RAM, streams `Q8_0` slabs overlapped with compute during prefill, and prefetches LRU misses two layers ahead on a dedicated copy stream. Other `--global-kv` options include `q8_0`, `q4_0`, `lm4`, `lm4_3`, `lm3_2`, `lm2`, and `lm2_1`, plus `LAMQ_CUDA_KV_VRAM_CELLS` to cap VRAM cache cells.

For English, code, math, and structured-data workloads, pass `--codec latin` (default `full`) on `lamq generate`, `lamq serve`, or `python -m runtime_cuda benchmark` to drop 81,562 non-Latin output-head rows (-40.8%) with zero retraining and bit-exact logits on the remaining 118,496 Latin/ASCII/math/symbol/special tokens.

### Short size aliases, downloads, and benchmarks

Downloaded LFS files are checked against SHA-256 hashes for the resolved commit. `--drafter auto` uses the public DSpark repository. A local drafter file selects that exact weight file.

```sh
python -m runtime_cuda download 4.7GB
python -m runtime_cuda download auto --drafter --target 5.4GB
python -m runtime_cuda info 4.7GB
python -m runtime_cuda benchmark 8.9GB --engine triton --tokens 4 12 88 --max-tokens 32 --check-telemetry
```

Benchmark JSON includes raw token IDs, load time, time to first token, and decode throughput. With `--check-telemetry`, invalid NVIDIA telemetry withholds the throughput score and exits with status 2. A fresh Triton request can compile or capture a graph before it emits the first token.

Run `python -m pytest runtime_cuda` for synthetic GPU kernels, two-tier `K2V1` cache checks (`runtime_cuda/test_k2v1.py`), CPU-reference comparisons, downloads, and server framing. Released-pack oracle tests are optional and require the relevant weights and reference files.

## Qwen4-35B-A3B long context

Qwen4 prefill uses 512-token chunks by default. Set `--prefill-chunk N` to choose another positive size. Only the final prompt token goes through the vocabulary head. Above 2,048 tokens, each query searches compressed four-token groups and reads keys and values for at most 2,048 selected tokens plus the current partial group.

| CUDA `--global-kv` | Key and value storage | GPU bytes per cached token, including the group index |
| --- | --- | ---: |
| `auto` (default) | Tries `bf16` → `q8_0` → `q4_0` → `host_q8` as available GPU memory decreases for the requested length | Depends on selected mode |
| `bf16` | 16-bit values on the GPU | 21,120 |
| `q8_0` | 8-bit values on the GPU | 11,520 |
| `q4_0` | Packed 4-bit values on the GPU | 6,400 |
| `host_q8` | 8-bit values in pinned host memory | 640 |

At 131,072 tokens the `host_q8` group index occupies 80 MiB of GPU memory. With unified virtual addressing (UVA), attention kernels read older rows directly from pinned memory and recent rows from a fixed 4,096-token GPU ring (42.5 MiB for one sequence). This zero-copy path supports CUDA graphs for decode and speculative verification. If the device fails the mapped-memory probe, the runtime uses staged copies. Set `LAMQ_QWEN4_HOST_KV_STAGED=1` to force staging. Model weights, recurrent state, and an optional drafter use additional memory.

`lamq serve MODEL --device cuda --context 131072 --global-kv auto --prompt-cache 2` sets a 131,072-token request limit and keeps two prompt-prefix snapshots for repeated local requests. The MLX runtime supports the same chunk and prompt-cache flags with `bf16`, `q8_0`, or `q4_0` storage.

### Qwen4-35B-A3B native speculative decoding (`--mtp`) and vision (`--image`)

Whole Qwen4 models automatically load their manifest-declared native multi-token prediction (`MTP`) head (`373.6 MB` packed `rtr3`, sharing the target model's embedding and output head) with CUDA-graphed `T=1` draft steps and `T <= 6` verification + rollback. Pass `--no-mtp` (Python: `drafter=False`) to run the target alone, or `--mtp` on 3.5 GB / 5.3 GB mobile splits to opt in. Speculative decoding runs exact lossless rejection sampling for both greedy (`--temp 0`) and sampled decoding (`--temp 1.0 --top-p 0.95 --top-k 20` with optional `--seed`).

Pass `--image <path-or-url>` on `lamq generate` or send OpenAI/Anthropic `image_url` / `image` content blocks to `lamq serve` to run Qwen4's 27-layer vision tower with interleaved 3D multimodal rotary positions (`mRoPE`). Select a precision tier with `--vision 2.5bpw|4.0bpw|5.5bpw|bf16|<path-or-repo>` (default `auto` reads the model's `manifest.json` `"vision_variant"` and downloads only that tier) and choose memory behavior with `--vision-mode`:

- `auto` (default): picks `offload` when the GPU has sufficient headroom and `stream` when VRAM is tight or on mobile splits.
- `offload`: loads the vision tower onto the GPU for encoding, then frees it (`0 MB` resident VRAM during text decode).
- `stream`: decodes and executes one vision block at a time (`~65 MB` peak transient VRAM on 16-bit BF16, `0 MB` resident).
- `resident`: keeps the compact packed vision weights (`139.6–307.0 MB` compressed or `893.1 MB` BF16) on device for low-latency repeated image encodes.
- `cpu`: runs the vision encoder on CPU (`< 1 MB` GPU VRAM).

## Qwen3.5-4B Turbo4 (`turbo4-packed-1`)

Turbo4 starts with a 4,096-token cache and grows it on demand up to the model's native 262,144-token context (12.5 GiB allocated at full capacity, 14.0 GiB peak during growth on H100).

Above 4,096 tokens of cache capacity, the target and drafter split cached keys and values across 32 grouped attention reductions sharing one 16.375 MiB workspace across all layers. Set `LAMQ_TURBO4_SPLIT_KV=1` before loading the model to force this path at any capacity, or `0` to use the original attention kernel throughout.

Generation processes 256 prompt tokens per chunk by default. Set `LAMQ_TURBO4_PREFILL_CHUNK` or pass `--prefill-chunk` to override it. A chunk size of 1 selects the token-by-token reference path.

Install with `pip install 'lookatmyquant[turbo4-cuda]'` (or `python -m pip install -e '.[turbo4-cuda]'` from a local clone):

```sh
lamq generate shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB --device cuda \
    -p "Write a Python function merge_sorted_intervals(intervals) that merges overlapping half-open integer intervals [start, end) in O(n log n) time." \
    --stats
python -m runtime_cuda info shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB
```

## Bounded memory and residual recall (`lamq_torch`)

For packed Qwen3.5 and Gemma 4 models, `--global-kv bounded` keeps the global attention cache at a fixed size. Use `bounded_emeans` or `bounded_stream` to choose the cache strategy. With `bounded_recall` (alias `recall`), a 36-byte archive per document token lets the model replay up to ten relevant spans in a separate 4,096-token window. Use `bounded_recall_multihop` to follow related evidence across three searches.

To combine residual and attention matches, use `bounded_recall_qk` for one-bit keys or `bounded_recall_qk2` for two-bit keys. The keys and block centroids add 151 or 295 bytes per token on Gemma 4 E2B and 833 or 1,601 on Qwen3.5 4B, respectively. To favor distinct passages across 4,096-token blocks without storing attention keys, use `bounded_recall_diverse` for one extra byte per token.

Use `bounded_recall_qk_8k` for one-bit keys or `bounded_recall_qk2_8k` for two-bit keys to double the readout window from 4,096 to 8,192 tokens. The larger window uses more device memory during readout. The packed archive stays the same size.

For a smaller archive, use `bounded_recall_pq` (4,096-token readout) or `bounded_recall_pq_8k` (8,192 tokens). Both use product quantization to store compact attention keys in host memory. The GPU uses page summaries to fetch only the most promising pages.

The full 16-bit key and value cache took 131 times as many bytes per token as the compact archive on Gemma and 185 times as many on Qwen. The figures exclude the fixed cost of the projection matrices and codebooks.

| Model | Archive bytes per token | Full BF16 bytes per token |
| --- | ---: | ---: |
| Gemma 4 E4B | 125 | 16,384 |
| Qwen 3.5 9B | 177 | 32,768 |

All six attention recall modes reuse scans across 16-, 32- and 128-token passages and favor evidence that becomes more relevant on a second search. They cache a graph of rare token sequences in host memory for follow-up questions. In a conversation, replay includes the speaker even when a passage starts midway through a turn.

When the question precedes the document, pass `--anchor-query-tokens N` to `lamq generate --device cuda` in any recall mode. Count N tokens from the start of the user message or raw prompt. The model stores the opening keys and two bytes per retained question token, global query head and document span. Each span covers 32 tokens in the six key modes and 256 in other recall modes.

`runtime_cuda/turbo4/` loads `weights.safetensors`, `embed_tokens.safetensors`, and the bundled 3-layer fused drafter (`mtp_eagle3_v5.safetensors`), verifying LFS SHA-256 hashes on download. On Hopper GPUs (H100/H200, SM 90), it runs CUDA-graphed Machete/Marlin 4-bit GEMMs with fused read-only GatedDeltaNet + Full Attention tree kernels, dynamic 32-node beam trees, and exact 4-gram suffix verification (100% bit-exact against dense 4-bit greedy decode); non-zero `--temp` falls back automatically to dense 4-bit decode.
