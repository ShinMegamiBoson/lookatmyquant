# LookAtMyQuant on AMD GPUs (ROCm)

The Triton engine in `runtime_cuda` runs on AMD GPUs through PyTorch's ROCm build. PyTorch exposes HIP devices under the `cuda` name, so `--device cuda` means the AMD card here.

Tested on one card only: Radeon RX 9060 XT 16 GB (RDNA4, gfx1200), Linux 7.3. Other AMD cards are untested. The numbers below are for v0.8.4.

| Component | Tested version |
|---|---|
| PyTorch | 2.15.0+rocm10.1.0 |
| HIP | 7.16.26385 |
| Triton | 3.9.0 |
| Python | 3.14.10 |
| transformers | 5.16.1 |

## Install

Install the ROCm build of PyTorch first. The `[cuda]` extra pins an NVIDIA build, so install this package without its dependencies.

```sh
python -m venv ~/venvs/lamq && . ~/venvs/lamq/bin/activate
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]==2.15.0+rocm10.1.0"
pip install numpy pillow "huggingface-hub>=1.5.0,<2.0" "safetensors==0.8.0" pytest "transformers==5.16.1"
pip install --no-deps -e .
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name())"
lamq generate 4.7GB --device cuda --prompt "What is 17 times 23?"
```

The last check must print a HIP version. Do not set `HSA_OVERRIDE_GFX_VERSION` for this card.

## What works

| Feature | Status |
|---|---|
| Inkling-2-Mini 4.7, 8.9 and 11.2 GB (with NVFP4 experts), Triton engine | Works, checked against a reference |
| `lamq serve`: chat, streaming, `/v1/messages`, tool calls, prompt cache | Works, tested with the 4.7 GB pack |
| FP16, `q8_0`, `q4_0` and `k2v1` global KV | Kernel tests pass; the models were run with FP16 |
| Qwen4 text and native MTP drafter | GPU tests pass on small test models; no full Qwen4 model was run |
| Qwen4 image input | GPU tests pass on small test models; needs more working memory than on NVIDIA (see Known issues) |
| Stacked Inkling, LoRA adapters and training | GPU tests pass on small test models; no full model was run |
| Native engine, DSpark drafter (`--drafter`), Turbo4, `--check-telemetry` | NVIDIA only; they stop with a clear message |

## Differences from NVIDIA

- Hadamard rotations use `bf16x3` products, because RDNA4 has no `tf32`. Prefill attention uses `ieee` for the same reason.
- Power-of-two rotations use the Triton kernel instead of the CUDA extension.
- Qwen4 host KV always takes the staged path.
- No kernel needed a PyTorch fallback.

## Performance

RX 9060 XT, FP16 KV, greedy, medians of 5 repetitions, prompt of T tokens, 128 generated tokens.

| Pack | Prefill tok/s, T=128 | T=512 | T=1024 | T=2048 | Decode tok/s | First token, T=512 | Peak GPU memory |
|---|---|---|---|---|---|---|---|
| 4.7 GB | 138.5 | 134.3 | 122.7 | 109.7 | 28.7 | 3.81 s | 7.27 GiB |
| 8.9 GB | 250.0 | 345.1 | 318.8 | 262.3 | 31.1 | 1.48 s | 11.20 GiB |
| 11.2 GB | 234.8 | 308.1 | 283.5 | 238.4 | 28.1 | 1.66 s | 13.30 GiB |

First-token times are for a running process. The first request took 24 to 40 s here, because kernels had to be compiled. Memory is the peak for the whole card.

## Accuracy

Logits on `reference_prompts.json` against the float32 reference on the CPU (`inkling/reference.py`, transformers 5.24.1). `test_model_oracle.py` passes for the 8.9 and 11.2 GB packs. It has no entry for the 4.7 GB pack, which passes the same checks with the same limits.

| Prompt | KL limit | 4.7 GB KL / top-1 | 8.9 GB KL / top-1 | 11.2 GB KL / top-1 |
|---|---|---|---|---|
| chat_math | 5e-2 | 3.1e-3 / 0.960 | 6.5e-3 / 0.920 | 1.9e-2 / 0.960 |
| en | 5e-3 | 7.5e-4 / 1.000 | 1.5e-3 / 0.971 | 7.3e-4 / 0.986 |
| code | 5e-3 | 8.5e-4 / 1.000 | 3.3e-4 / 1.000 | 3.3e-4 / 1.000 |
| multi | 1e-2 | 1.9e-3 / 0.984 | 1.8e-3 / 0.984 | 2.4e-3 / 0.967 |

## Known issues

- Qwen4 image input peaks near 152 MB of working memory, where the NVIDIA test limit is 100 MB. PyTorch has no flash attention kernel enabled for this card, so a fallback is used. The HIP test limit is 200 MB.
- Decode speed of the 11.2 GB pack varies between processes: 26.7 to 29.8 tok/s at T=512 in repeated runs. It is steady within a process.
- These tests fail on the test machine (Core Ultra 5 225) with and without the AMD changes: 4 LoRA training tests on the CPU (oneDNN has no bf16 backward pass there), several Qwen4 and stacked Inkling tests on the CPU (small rounding differences), and `test_prefill_and_short_dense_decode_use_single_stage` (it expects the split limit from before v0.8.4).
- `python -m runtime_cuda.tune` times isolated kernels. On this card it prefers `moe` [16, 32, 8, 3] and `prefill` [128, 64], which are slower in real models. The shipped table uses [64, 8, 4, 2] and [64, 64] instead; check a new table with a real model before using it.
- Prefill of the 4.7 GB pack is slower than that of the larger packs.
- The server reports `cached_tokens: 0` for answers that end by themselves, even when the prompt cache was used. This code is shared with NVIDIA.
- The 4.7 GB pack sometimes announces a tool call and then ends its turn without making it (2 of 3 test questions). The CPU reference makes the same choice, so this is the model's answer.

## Reproduce

```sh
python -m pytest runtime_cuda runtime_mlx/test_cli_cuda.py
python -m runtime_cuda.compare models/Inkling-2-Mini-LookAtMyQuant-8.9GB --ref-only --ref-device cpu --save cache/oracle
python -m pytest runtime_cuda/test_model_oracle.py -s
```

The reference needs transformers 5.24 or newer and an estimated 13 to 14 GB of free RAM for the 8.9 GB pack. The measured references kept the experts in memory-mapped files to use less.
