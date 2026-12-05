"""End-to-end parity tests for LookAtMyQuant Qwen4-35B-A3B runtimes (`runtime_cuda.qwen4` & `runtime_mlx.qwen4`).

Builds a miniature self-contained 4-layer `qwen4-packed-1` checkpoint (3 Gated DeltaNet layers with
Layer-1 PLE n-gram lookup + 1 Full Attention layer with QSA Indexer, 4-stream Hyper-Connections,
8 routed experts + shared expert, bucketed embed & lm_head, rank-4 LoRA residuals, RAM+Flash split
`qwen4-packed-1-split` with 4096B-aligned `layer_XX_cold.bin` + mode-switched routers, and 4-bit
`nvfp4r` speculative drafter), and verifies:
  1. Single-pass prefill vs step-by-step cached autoregressive decode parity
     (GDN recurrent state + conv1d, FullAttn KV + QSA indexer groups/tail, PLE n-gram history + dilated conv)
  2. Exact equivalence between whole-RAM (`qwen4-packed-1`) and RAM+Flash split (`qwen4-packed-1-split`)
     across router mode switching (`stock` vs `sweetspot`)
  3. Exact greedy output parity between plain autoregressive decode and speculative drafting
  4. Cross-engine parity between PyTorch (`runtime_cuda.qwen4`) and Apple Silicon MLX (`runtime_mlx.qwen4`)
  5. Bit-exact parity across serial pread, parallel pread, and hot-bucket RAM pinning in `PLETableReader`
  6. Zero-replay O(1) speculative verify rollback (`rollback_verify`) for `n_keep` in 1..3
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as st_load_pt, save_file as st_save_pt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_cuda.qwen4.codec import ID_TO_FMT

FMT_TO_ID = {v: k for k, v in ID_TO_FMT.items()}
PLE_BLOCK_ROWS = 4096


def _signs_from_seed(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return np.where(rng.random(n) < 0.5, np.int8(-1), np.int8(1))


def _pack_signs(signs: np.ndarray) -> np.ndarray:
    s = np.asarray(signs)
    assert s.shape[-1] % 8 == 0, s.shape
    return np.packbits((s > 0).astype(np.uint8), axis=-1, bitorder="little")


def _pack_lm_codes(q: np.ndarray, bits: int) -> np.ndarray:
    orig_shape = q.shape[:-1]
    n = q.shape[-1]
    u = np.asarray(q, dtype=np.uint32)
    if bits == 8:
        return u.astype(np.uint8)
    if bits == 4:
        assert n % 2 == 0, n
        g = u.reshape(*orig_shape, n // 2, 2)
        return (g[..., 0] | (g[..., 1] << 4)).astype(np.uint8)
    if bits == 6:
        assert n % 4 == 0, n
        g = u.reshape(*orig_shape, n // 4, 4)
        v = g[..., 0] | (g[..., 1] << 6) | (g[..., 2] << 12) | (g[..., 3] << 18)
        out = np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=-1)
        return out.reshape(*orig_shape, (3 * n) // 4).astype(np.uint8)
    if bits == 5:
        assert (n * 5) % 32 == 0, n
        n_words = (n * 5) // 32
        flat = u.reshape(-1, n)
        out = np.zeros((flat.shape[0], n_words), dtype=np.uint32)
        for j in range(n):
            bp = j * 5
            wi, off = bp >> 5, bp & 31
            out[:, wi] |= (flat[:, j] & 31) << off
            if off > 27:
                out[:, wi + 1] |= (flat[:, j] & 31) >> (32 - off)
        return out.view(np.int32).reshape(*orig_shape, n_words)
    raise ValueError(f"Unsupported lm bits: {bits}")


def _pack_ple_index(bucket_ids: np.ndarray, n_buckets: int) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(bucket_ids, dtype=np.uint8)
    n = len(b)
    n_blk = (n + PLE_BLOCK_ROWS - 1) // PLE_BLOCK_ROWS
    prefix = np.zeros((n_blk, n_buckets), dtype=np.uint32)
    running = np.zeros(n_buckets, dtype=np.uint64)
    for bi in range(n_blk):
        prefix[bi] = running.astype(np.uint32)
        chunk = b[bi * PLE_BLOCK_ROWS : min(n, (bi + 1) * PLE_BLOCK_ROWS)]
        running += np.bincount(chunk, minlength=n_buckets).astype(np.uint64)
    return b, prefix


def _ple_row_nbytes(fmt: str, dim: int) -> int:
    if fmt == "fp16":
        return dim * 2
    if fmt == "mean":
        return 0
    if fmt == "lm6":
        return (3 * dim) // 4 + 2
    if fmt == "lm4":
        return dim // 2 + 2
    if fmt == "lm5":
        return (5 * dim) // 8 + 2
    if fmt == "lm8":
        return dim + 2
    if fmt.startswith("rtr"):
        k = int(fmt[-1])
        return (dim * k) // 8 + 2
    raise ValueError(fmt)


def _make_mini_qwen4_fixture(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create tiny valid `qwen4-packed-1`, `qwen4-packed-1-split`, and `qwen4-drafter-nvfp4r-1` dirs."""
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    whole_dir = base_dir / "qwen4_whole"
    split_dir = base_dir / "qwen4_split"
    drafter_dir = base_dir / "qwen4_drafter"
    whole_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    drafter_dir.mkdir(parents=True)

    V = 256
    H = 64
    HC = 4
    HC_LR = 32
    N_LAYERS = 4
    E = 8
    TOP_K = 2
    I_MOE = 32
    I_SH = 32
    LIN_KH, LIN_VH, LIN_DK, LIN_DV = 2, 4, 32, 32
    FA_QH, FA_KVH, FA_HD = 4, 2, 64
    IDX_NH, IDX_KVH, IDX_HD = 2, 1, 32
    PLE_HEADS_PER_NG = 2
    PLE_DIM = 32
    PLE_EMBED_DIM = 4 * PLE_DIM
    PLE_NROWS = 512

    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "vocab_size": V,
            "hidden_size": H,
            "num_hidden_layers": N_LAYERS,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "hc_count": HC,
            "hc_lowrank": HC_LR,
            "num_attention_heads": FA_QH,
            "num_key_value_heads": FA_KVH,
            "head_dim": FA_HD,
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": LIN_KH,
            "linear_num_value_heads": LIN_VH,
            "linear_key_head_dim": LIN_DK,
            "linear_value_head_dim": LIN_DV,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "indexer_n_heads": IDX_NH,
            "indexer_kv_heads": IDX_KVH,
            "indexer_head_dim": IDX_HD,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "num_experts": E,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": I_MOE,
            "shared_expert_intermediate_size": I_SH,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": PLE_HEADS_PER_NG,
            "ple_embed_dim": PLE_EMBED_DIM,
            "ple_conv_kernel_size": 4,
            "eos_token_id": 248,
            "max_position_embeddings": 1024,
        },
    }
    (whole_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (split_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    luts: dict[str, torch.Tensor] = {}
    for k in (1, 2, 3, 4):
        luts[f"rtr{k}"] = torch.linspace(-1.5, 1.5, 1 << 12, dtype=torch.float32)
    for k in (4, 5, 6, 8):
        luts[f"lm{k}"] = torch.linspace(-1.5, 1.5, 1 << k, dtype=torch.float32)
    st_save_pt(luts, str(whole_dir / "luts.safetensors"))
    st_save_pt(luts, str(split_dir / "luts.safetensors"))

    def _quant_pack(m: int, n: int, fmt: str, seed: int, in_seed: int, out_rot: bool = False) -> dict[str, torch.Tensor]:
        r = np.random.default_rng(seed)
        if fmt == "fp16":
            return {"dense": torch.from_numpy((r.standard_normal((m, n)) * 0.04).astype(np.float32)).to(torch.bfloat16)}
        if fmt == "nvfp4r":
            codes = r.integers(0, 256, size=(m, n // 2), dtype=np.uint8)
            bscales = r.integers(48, 64, size=(m, n // 16), dtype=np.uint8)
            outer = np.array([0.015], dtype=np.float32)
            s_blk = _signs_from_seed(16, seed)
            return {
                "codes": torch.from_numpy(codes),
                "block_scales": torch.from_numpy(bscales),
                "outer": torch.from_numpy(outer),
                "s_blk": torch.from_numpy(s_blk),
            }
        if fmt.startswith("rtr"):
            b = int(fmt[-1])
            n_words = (n * b) // 32
            codes = r.integers(0, 1 << 32, size=(m, n_words), dtype=np.uint32).view(np.int32)
            scales = (0.02 + 0.02 * r.random(m)).astype(np.float16)
            pd: dict[str, torch.Tensor] = {
                "codes": torch.from_numpy(np.ascontiguousarray(codes)),
                "scales": torch.from_numpy(scales),
                "s_in": torch.from_numpy(_signs_from_seed(n, in_seed)),
            }
            if out_rot:
                pd["s_out"] = torch.from_numpy(_signs_from_seed(m, seed))
            return pd
        if fmt.startswith("lm"):
            b = int(fmt[2:])
            q = r.integers(0, 1 << b, size=(m, n), dtype=np.uint32)
            codes = _pack_lm_codes(q, b)
            scales = (0.02 + 0.02 * r.random(m)).astype(np.float16)
            pd = {
                "codes": torch.from_numpy(np.ascontiguousarray(codes)),
                "scales": torch.from_numpy(scales),
                "s_in": torch.from_numpy(_signs_from_seed(n, in_seed)),
            }
            if out_rot:
                pd["s_out"] = torch.from_numpy(_signs_from_seed(m, seed))
            return pd
        raise ValueError(fmt)

    for stem, bfmts in (("embed", ("fp16", "lm8", "rtr3")), ("head", ("fp16", "lm6", "rtr2"))):
        bsizes = (32, 96, 128)
        perm = torch.randperm(V)
        r2b = np.zeros(V, dtype=np.uint8)
        r2l = np.zeros(V, dtype=np.int32)
        tdict: dict[str, torch.Tensor] = {}
        bmeta = []
        lo = 0
        for kb, (sz, fm) in enumerate(zip(bsizes, bfmts)):
            rows = perm[lo : lo + sz]
            lo += sz
            r2b[rows.numpy()] = kb
            r2l[rows.numpy()] = np.arange(sz, dtype=np.int32)
            tdict[f"b{kb}.rows"] = rows.to(torch.int32)
            pd = _quant_pack(sz, H, fm, seed=700 + kb, in_seed=700 + kb, out_rot=False)
            for k, v in pd.items():
                tdict[f"b{kb}.{k}"] = v
            bmeta.append({"bucket": kb, "fmt": fm, "rows": sz})
        tdict["row_to_bucket"] = torch.from_numpy(r2b)
        tdict["row_to_local"] = torch.from_numpy(r2l)
        st_save_pt(tdict, str(whole_dir / f"{stem}_packed.safetensors"))
        st_save_pt(tdict, str(split_dir / f"{stem}_packed.safetensors"))
        meta = {"shape": [V, H], "buckets": bmeta}
        (whole_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))
        (split_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))

    # PLE n-gram table (512 x 32 across 4 buckets: fp16, lm6, rtr2, mean)
    ple_fmts = ("fp16", "lm6", "rtr2", "mean")
    ple_sizes = (64, 128, 192, 128)
    ple_perm = rng.permutation(PLE_NROWS)
    ple_bids = np.empty(PLE_NROWS, dtype=np.uint8)
    lo = 0
    for kb, sz in enumerate(ple_sizes):
        ple_bids[ple_perm[lo : lo + sz]] = kb
        lo += sz
    b_arr, b_pref = _pack_ple_index(ple_bids, len(ple_fmts))
    for d_out in (whole_dir, split_dir):
        with (d_out / "ple_ngram_index.bin").open("wb") as f:
            f.write(b_arr.tobytes())
            f.write(b_pref.tobytes())

    ple_meta_t: dict[str, torch.Tensor] = {}
    ple_bmeta = []
    byte_off = 0
    with (whole_dir / "ple_ngram.bin").open("wb") as f_bin:
        for kb, (sz, fm) in enumerate(zip(ple_sizes, ple_fmts)):
            rb = _ple_row_nbytes(fm, PLE_DIM)
            ple_bmeta.append({"bucket": kb, "fmt": fm, "rows": sz, "row_bytes": rb, "byte_offset": byte_off})
            if fm == "mean":
                ple_meta_t[f"b{kb}.mean"] = (torch.randn(PLE_DIM) * 0.03).to(torch.bfloat16)
            elif fm == "fp16":
                w_b = (torch.randn(sz, PLE_DIM) * 0.03).to(torch.bfloat16)
                raw = w_b.contiguous().view(torch.uint8).numpy().tobytes()
                f_bin.write(raw)
                byte_off += len(raw)
            else:
                pd = _quant_pack(sz, PLE_DIM, fm, seed=900 + kb, in_seed=900 + kb, out_rot=False)
                ple_meta_t[f"b{kb}.s_in"] = pd["s_in"]
                c_bytes = np.ascontiguousarray(pd["codes"].numpy()).view(np.uint8).reshape(sz, -1)
                s_bytes = np.ascontiguousarray(pd["scales"].numpy()).view(np.uint8).reshape(sz, 2)
                buf = np.ascontiguousarray(np.concatenate([c_bytes, s_bytes], axis=1)).tobytes()
                f_bin.write(buf)
                byte_off += len(buf)
    shutil.copy2(whole_dir / "ple_ngram.bin", split_dir / "ple_ngram.bin")
    st_save_pt(ple_meta_t, str(whole_dir / "ple_ngram_meta.safetensors"))
    st_save_pt(ple_meta_t, str(split_dir / "ple_ngram_meta.safetensors"))
    ple_meta = {
        "num_rows": PLE_NROWS, "dim": PLE_DIM, "block_rows": PLE_BLOCK_ROWS,
        "n_buckets": len(ple_fmts), "buckets": ple_bmeta, "bin_bytes": byte_off,
    }
    (whole_dir / "ple_ngram_meta.json").write_text(json.dumps(ple_meta, indent=2))
    (split_dir / "ple_ngram_meta.json").write_text(json.dumps(ple_meta, indent=2))

    steering: dict[str, torch.Tensor] = {
        "model.language_model.hyper_connection_mixer.hc_norm.weight": torch.randn(HC * H, dtype=torch.bfloat16) * 0.05,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": torch.randn(HC_LR, HC * H, dtype=torch.bfloat16) * 0.04,
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": torch.randn(HC * H, HC_LR, dtype=torch.bfloat16) * 0.04,
    }
    split_steering = dict(steering)
    ram_mask = np.zeros((N_LAYERS, E), dtype=bool)
    ram_mask[:, :4] = True
    split_steering["split.ram_mask"] = torch.from_numpy(ram_mask.astype(np.uint8))

    lin_fmts = ["lm8", "lm6", "lm5", "lm4", "rtr4", "rtr3", "rtr2", "nvfp4r"]
    exp_fmts = ["rtr3", "rtr2", "rtr4", "lm6", "lm5", "lm4", "lm8", "nvfp4r"]
    fmt_i = 0

    for li in range(N_LAYERS):
        pref = f"model.language_model.layers.{li}"
        lt: dict[str, torch.Tensor] = {}
        lmeta: dict[str, Any] = {"layer_idx": li, "linears": {}, "experts": {}}

        def _add_lin(sub: str, m: int, n: int, add_lora: bool = False):
            nonlocal fmt_i
            fm = lin_fmts[fmt_i % len(lin_fmts)]
            fmt_i += 1
            pd = _quant_pack(m, n, fm, seed=100 * li + fmt_i, in_seed=100 * li + 7, out_rot=False)
            for k, v in pd.items():
                lt[f"lin.{sub}.{k}"] = v
            info: dict[str, Any] = {"fmt": fm, "shape": [m, n], "out_rot": False}
            if add_lora:
                l_a = (torch.randn(4, n) * 0.02).to(torch.float16)
                l_b = (torch.randn(m, 4) * 0.02).to(torch.float16)
                steering[f"lora.{li}.{sub}.A"] = l_a
                steering[f"lora.{li}.{sub}.B"] = l_b
                split_steering[f"lora.{li}.{sub}.A"] = l_a
                split_steering[f"lora.{li}.{sub}.B"] = l_b
                info["lora_rank"] = 4
            lmeta["linears"][sub] = info

        for hc_nm in ("attn_hyper_connection", "mlp_hyper_connection"):
            steering[f"{pref}.{hc_nm}.hc_norm.weight"] = torch.randn(HC * H, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.{hc_nm}.block_inject_weight.weight"] = torch.randn(HC, HC * H, dtype=torch.bfloat16) * 0.04
            _add_lin(f"{hc_nm}.input_mix_weight_down", HC_LR, HC * H)
            _add_lin(f"{hc_nm}.input_mix_weight_up", HC * H, HC_LR)

        if li == 1:
            _add_lin("ple.key_proj", HC * H, PLE_EMBED_DIM)
            _add_lin("ple.value_proj", H, PLE_EMBED_DIM)
            steering[f"{pref}.ple.norm_key.weight"] = torch.randn(HC * H, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.ple.norm_query.weight"] = torch.randn(HC * H, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.ple.norm_conv.weight"] = torch.randn(HC * H, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.ple.conv1d.weight"] = torch.randn(HC * H, 1, 4, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.ple.ple_embedding.layer_multipliers"] = torch.tensor([1000003, 2000003, 3000017], dtype=torch.int64)
            steering[f"{pref}.ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor([127, 127, 127, 127], dtype=torch.int64)
            steering[f"{pref}.ple.ple_embedding.ngram_heads_offsets"] = torch.tensor([0, 128, 256, 384], dtype=torch.int64)

        if li < 3:
            conv_dim = LIN_KH * LIN_DK * 2 + LIN_VH * LIN_DV
            _add_lin("linear_attn.in_proj_qkv", conv_dim, H)
            _add_lin("linear_attn.in_proj_z", LIN_VH * LIN_DV, H, add_lora=True)
            _add_lin("linear_attn.out_proj", H, LIN_VH * LIN_DV, add_lora=True)
            steering[f"{pref}.linear_attn.in_proj_a.weight"] = torch.randn(LIN_VH, H, dtype=torch.bfloat16) * 0.04
            steering[f"{pref}.linear_attn.in_proj_b.weight"] = torch.randn(LIN_VH, H, dtype=torch.bfloat16) * 0.04
            steering[f"{pref}.linear_attn.conv1d.weight"] = torch.randn(conv_dim, 1, 4, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.linear_attn.A_log"] = torch.randn(LIN_VH, dtype=torch.float32) * 0.2
            steering[f"{pref}.linear_attn.dt_bias"] = torch.ones(LIN_VH, dtype=torch.float32)
            steering[f"{pref}.linear_attn.norm.weight"] = torch.ones(LIN_DV, dtype=torch.bfloat16)
        else:
            _add_lin("self_attn.q_proj", FA_QH * FA_HD * 2, H, add_lora=True)
            _add_lin("self_attn.k_proj", FA_KVH * FA_HD, H)
            _add_lin("self_attn.v_proj", FA_KVH * FA_HD, H)
            _add_lin("self_attn.o_proj", H, FA_QH * FA_HD, add_lora=True)
            steering[f"{pref}.self_attn.q_norm.weight"] = torch.randn(FA_HD, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.self_attn.k_norm.weight"] = torch.randn(FA_HD, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.self_attn.indexer.index_qk_proj.weight"] = torch.randn((IDX_NH + IDX_KVH) * IDX_HD, H, dtype=torch.bfloat16) * 0.04
            steering[f"{pref}.self_attn.indexer.q_layernorm.weight"] = torch.randn(IDX_HD, dtype=torch.bfloat16) * 0.05
            steering[f"{pref}.self_attn.indexer.k_layernorm.weight"] = torch.randn(IDX_HD, dtype=torch.bfloat16) * 0.05

        _add_lin("mlp.shared_expert.gate_proj", I_SH, H, add_lora=True)
        _add_lin("mlp.shared_expert.up_proj", I_SH, H)
        _add_lin("mlp.shared_expert.down_proj", H, I_SH)
        steering[f"{pref}.mlp.shared_expert_gate.weight"] = torch.randn(1, H, dtype=torch.bfloat16) * 0.04
        r_stock = torch.randn(E, H, dtype=torch.bfloat16) * 0.05
        r_sweet = r_stock + torch.randn(E, H, dtype=torch.bfloat16) * 0.02
        steering[f"{pref}.mlp.gate.weight"] = r_stock
        for k_s, v_s in steering.items():
            if k_s.startswith(pref):
                split_steering[k_s] = v_s
        split_steering[f"split.routers.stock.layer_{li:02d}"] = r_stock.clone()
        split_steering[f"split.routers.sweetspot.layer_{li:02d}"] = r_sweet.clone()
        split_steering[f"{pref}.mlp.gate.weight"] = r_stock.clone()

        gu_seed_in = 1000 * li + 500
        lt["exp.gu.s_in"] = torch.from_numpy(_signs_from_seed(H, gu_seed_in))
        gu_fmt_arr = np.zeros(E, dtype=np.uint8)
        gu_slot_arr = np.zeros(E, dtype=np.int32)
        dn_fmt_arr = np.zeros(E, dtype=np.uint8)
        dn_slot_arr = np.zeros(E, dtype=np.int32)
        gu_bkts: dict[str, list] = {}
        dn_bkts: dict[str, list] = {}

        for e in range(E):
            gf = exp_fmts[e % len(exp_fmts)]
            df = exp_fmts[(e + 3) % len(exp_fmts)]
            gpd = _quant_pack(2 * I_MOE, H, gf, seed=gu_seed_in + 2 * e, in_seed=gu_seed_in, out_rot=(gf != "nvfp4r"))
            dpd = _quant_pack(H, I_MOE, df, seed=gu_seed_in + 2 * e + 1, in_seed=gu_seed_in + 2 * e + 2, out_rot=(df != "nvfp4r"))
            gu_fmt_arr[e] = FMT_TO_ID[gf]
            gu_slot_arr[e] = len(gu_bkts.setdefault(gf, []))
            gu_bkts[gf].append((e, gpd))
            dn_fmt_arr[e] = FMT_TO_ID[df]
            dn_slot_arr[e] = len(dn_bkts.setdefault(df, []))
            dn_bkts[df].append((e, dpd))

        lt["exp.gu.fmt"] = torch.from_numpy(gu_fmt_arr)
        lt["exp.gu.slot"] = torch.from_numpy(gu_slot_arr)
        lt["exp.dn.fmt"] = torch.from_numpy(dn_fmt_arr)
        lt["exp.dn.slot"] = torch.from_numpy(dn_slot_arr)

        gu_meta_f, dn_meta_f = {}, {}
        for fm, items in sorted(gu_bkts.items()):
            lt[f"exp.gu.{fm}.eids"] = torch.tensor([e for e, _ in items], dtype=torch.int32)
            lt[f"exp.gu.{fm}.codes"] = torch.stack([d["codes"] for _, d in items])
            if fm == "nvfp4r":
                lt[f"exp.gu.{fm}.block_scales"] = torch.stack([d["block_scales"] for _, d in items])
                lt[f"exp.gu.{fm}.outer"] = torch.cat([d["outer"] for _, d in items])
                lt[f"exp.gu.{fm}.s_blk"] = torch.stack([d["s_blk"] for _, d in items])
            else:
                lt[f"exp.gu.{fm}.scales"] = torch.stack([d["scales"] for _, d in items])
                lt[f"exp.gu.{fm}.s_out_bits"] = torch.from_numpy(
                    np.ascontiguousarray(_pack_signs(np.stack([d["s_out"].numpy() for _, d in items])))
                )
            gu_meta_f[fm] = {"count": len(items), "out_rot": fm != "nvfp4r"}
        for fm, items in sorted(dn_bkts.items()):
            lt[f"exp.dn.{fm}.eids"] = torch.tensor([e for e, _ in items], dtype=torch.int32)
            lt[f"exp.dn.{fm}.codes"] = torch.stack([d["codes"] for _, d in items])
            if fm == "nvfp4r":
                lt[f"exp.dn.{fm}.block_scales"] = torch.stack([d["block_scales"] for _, d in items])
                lt[f"exp.dn.{fm}.outer"] = torch.cat([d["outer"] for _, d in items])
                lt[f"exp.dn.{fm}.s_blk"] = torch.stack([d["s_blk"] for _, d in items])
            else:
                lt[f"exp.dn.{fm}.scales"] = torch.stack([d["scales"] for _, d in items])
                lt[f"exp.dn.{fm}.s_in_bits"] = torch.from_numpy(
                    np.ascontiguousarray(_pack_signs(np.stack([d["s_in"].numpy() for _, d in items])))
                )
                lt[f"exp.dn.{fm}.s_out_bits"] = torch.from_numpy(
                    np.ascontiguousarray(_pack_signs(np.stack([d["s_out"].numpy() for _, d in items])))
                )
            dn_meta_f[fm] = {"count": len(items), "out_rot": fm != "nvfp4r"}

        lmeta["experts"] = {
            "num_experts": E, "hidden_size": H, "intermediate_size": I_MOE,
            "gu_formats": gu_meta_f, "dn_formats": dn_meta_f,
        }
        st_save_pt({k: v.contiguous() for k, v in lt.items()}, str(whole_dir / f"layer_{li:02d}_packed.safetensors"))
        (whole_dir / f"layer_{li:02d}_meta.json").write_text(json.dumps(lmeta, indent=2))

        hot_t = {k: v for k, v in lt.items() if k.startswith("lin.") or k == "exp.gu.s_in"}
        hot_t["exp.gu.fmt"] = lt["exp.gu.fmt"]
        hot_t["exp.dn.fmt"] = lt["exp.dn.fmt"]
        hot_gu_slot = np.full(E, -1, dtype=np.int32)
        hot_dn_slot = np.full(E, -1, dtype=np.int32)
        hgu_b, hdn_b = {}, {}
        for e in range(4):
            gf, df = ID_TO_FMT[int(gu_fmt_arr[e])], ID_TO_FMT[int(dn_fmt_arr[e])]
            hot_gu_slot[e] = len(hgu_b.setdefault(gf, []))
            hgu_b[gf].append((e, int(gu_slot_arr[e])))
            hot_dn_slot[e] = len(hdn_b.setdefault(df, []))
            hdn_b[df].append((e, int(dn_slot_arr[e])))
        hot_t["exp.gu.hot_slot"] = torch.from_numpy(hot_gu_slot)
        hot_t["exp.dn.hot_slot"] = torch.from_numpy(hot_dn_slot)
        hgu_m, hdn_m = {}, {}
        for pref_s, bkts_s, meta_s in (("exp.gu", hgu_b, hgu_m), ("exp.dn", hdn_b, hdn_m)):
            for fm, pairs in sorted(bkts_s.items()):
                slots = torch.tensor([sl for _, sl in pairs], dtype=torch.long)
                hot_t[f"{pref_s}.{fm}.eids"] = torch.tensor([e for e, _ in pairs], dtype=torch.int32)
                for suf in ("codes", "scales", "s_in_bits", "s_out_bits", "block_scales", "outer", "s_blk"):
                    fk = f"{pref_s}.{fm}.{suf}"
                    if fk in lt:
                        hot_t[fk] = lt[fk][slots].contiguous()
                meta_s[fm] = {"count": len(pairs), "out_rot": fm != "nvfp4r"}
        cold_idx = {}
        off = 0
        with (split_dir / f"layer_{li:02d}_cold.bin").open("wb") as fc:
            for e in range(4, E):
                gf, df = ID_TO_FMT[int(gu_fmt_arr[e])], ID_TO_FMT[int(dn_fmt_arr[e])]
                gs, ds = int(gu_slot_arr[e]), int(dn_slot_arr[e])
                parts_spec, bufs = [], []
                for side, fm, sl in (("gu", gf, gs), ("dn", df, ds)):
                    ks = (
                        ("codes", "block_scales", "outer", "s_blk")
                        if fm == "nvfp4r"
                        else (("codes", "scales", "s_out_bits") if side == "gu" else ("codes", "scales", "s_in_bits", "s_out_bits"))
                    )
                    for suf in ks:
                        ten = lt[f"exp.{side}.{fm}.{suf}"][sl].contiguous()
                        raw = ten.reshape(-1).view(torch.uint8).numpy().tobytes() if ten.dtype != torch.uint8 else ten.numpy().tobytes()
                        parts_spec.append({"side": side, "name": suf, "dtype": str(ten.dtype).replace("torch.", ""), "shape": list(ten.shape), "nbytes": len(raw)})
                        bufs.append(raw)
                blob = b"".join(bufs)
                pad = (-len(blob)) % 4096
                fc.write(blob + b"\x00" * pad)
                cold_idx[str(e)] = {"offset": off, "nbytes": len(blob), "gu_fmt": gf, "dn_fmt": df, "parts": parts_spec}
                off += len(blob) + pad
        st_save_pt({k: v.contiguous() for k, v in hot_t.items()}, str(split_dir / f"layer_{li:02d}_packed.safetensors"))
        sp_meta = {
            "layer_idx": li,
            "is_split": True,
            "linears": lmeta["linears"],
            "experts": {
                **lmeta["experts"],
                "hot_count": 4,
                "cold_count": 4,
                "gu_formats": hgu_m,
                "dn_formats": hdn_m,
                "cold_file": f"layer_{li:02d}_cold.bin",
                "cold_index": cold_idx,
            },
        }
        (split_dir / f"layer_{li:02d}_meta.json").write_text(json.dumps(sp_meta, indent=2))

    st_save_pt({k: v.contiguous() for k, v in steering.items()}, str(whole_dir / "steering.safetensors"))
    st_save_pt({k: v.contiguous() for k, v in split_steering.items()}, str(split_dir / "steering.safetensors"))
    (whole_dir / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1", "num_layers": N_LAYERS}, indent=2))
    (split_dir / "manifest.json").write_text(
        json.dumps({"format": "qwen4-packed-1-split", "num_layers": N_LAYERS, "router_modes": ["stock", "sweetspot"], "default_router_mode": "stock"}, indent=2)
    )

    d_st: dict[str, torch.Tensor] = {"norm_out.weight": torch.ones(H, dtype=torch.bfloat16)}
    d_lins = {}
    for nm, (m, n) in [
        ("fc_fuse", (H, 2 * H)),
        ("blocks.0.q_proj", (H, H)),
        ("blocks.0.k_proj", (H // 2, H)),
        ("blocks.0.v_proj", (H // 2, H)),
        ("blocks.0.o_proj", (H, H)),
        ("blocks.0.gate_proj", (2 * H, H)),
        ("blocks.0.up_proj", (2 * H, H)),
        ("blocks.0.down_proj", (H, 2 * H)),
    ]:
        pd = _quant_pack(m, n, "nvfp4r", seed=9000 + len(d_lins), in_seed=0, out_rot=False)
        for k, v in pd.items():
            d_st[f"{nm}.{k}"] = v
        d_lins[nm] = {"fmt": "nvfp4r", "shape": [m, n]}
    d_st["blocks.0.norm1.weight"] = torch.ones(H, dtype=torch.bfloat16)
    d_st["blocks.0.norm2.weight"] = torch.ones(H, dtype=torch.bfloat16)
    st_save_pt(d_st, str(drafter_dir / "drafter_4bit.safetensors"))
    (drafter_dir / "config.json").write_text(json.dumps({
        "architecture": "CompactEagleDrafter", "d_model": H, "n_heads": 4, "n_kv_heads": 2,
        "d_ff": 2 * H, "n_layers": 1, "quant_format": "nvfp4r", "linears": d_lins,
    }, indent=2))
    (drafter_dir / "manifest.json").write_text(json.dumps({"format": "qwen4-drafter-nvfp4r-1"}, indent=2))

    return whole_dir, split_dir, drafter_dir


class Qwen4RuntimeParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.whole_dir, cls.split_dir, cls.drafter_dir = _make_mini_qwen4_fixture(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_detect_format_and_inspect_model(self):
        from runtime_mlx.runtime import detect_format, inspect_model

        self.assertEqual(detect_format(self.whole_dir), "qwen4-packed-1")
        self.assertEqual(detect_format(self.split_dir), "qwen4-packed-1")
        info = inspect_model(self.split_dir)
        self.assertEqual(info["format"], "qwen4-packed-1")
        self.assertEqual(info["manifest_format"], "qwen4-packed-1-split")
        self.assertEqual(info["router_modes"], ["stock", "sweetspot"])
        self.assertEqual(info["default_router_mode"], "stock")

    def test_cuda_prefill_vs_cached_decode_and_split_and_drafter(self):
        from runtime_cuda.qwen4 import Qwen4CUDAModel, Qwen4DrafterCUDA, stream_qwen4_cuda

        model = Qwen4CUDAModel(self.whole_dir, device="cpu")
        split = Qwen4CUDAModel(self.split_dir, device="cpu", router_mode="stock")
        drafter = Qwen4DrafterCUDA(self.drafter_dir, device="cpu")

        seq = [10, 42, 7, 2, 19, 88, 101, 5, 13, 27, 64, 99, 3, 12]
        ids_t = torch.tensor([seq], dtype=torch.long)

        lg_full = model.forward(ids_t, cache=None)
        cache = model.make_cache(1)
        lg_pf = model.forward(ids_t[:, :9], cache=cache)
        lg_steps = [lg_pf]
        for t in range(9, len(seq)):
            lg_steps.append(model.forward(ids_t[:, t : t + 1], cache=cache))
        lg_inc = torch.cat(lg_steps, dim=1)
        diff_cache = float((lg_full - lg_inc).abs().max().item())
        self.assertLess(diff_cache, 2e-2, f"Prefill vs cached decode mismatch: {diff_cache}")

        lg_split = split.forward(ids_t, cache=None)
        diff_split = float((lg_full - lg_split).abs().max().item())
        self.assertLess(diff_split, 1e-4, f"Whole vs split mismatch: {diff_split}")
        self.assertGreater(split.cold_store.misses, 0, "Expected cold flash reads to exercise layer_XX_cold.bin")

        split.set_router_mode("sweetspot")
        lg_sweet = split.forward(ids_t, cache=None)
        self.assertGreater(float((lg_split - lg_sweet).abs().max().item()), 1e-5)

        plain = [t for ch in stream_qwen4_cuda(model, seq[:6], max_tokens=10, temp=0.0, eos_ids={999}) for t in ch]
        drafted = [t for ch in stream_qwen4_cuda(model, seq[:6], max_tokens=10, temp=0.0, eos_ids={999}, drafter=drafter, draft_steps=3) for t in ch]
        self.assertEqual(plain, drafted, f"Speculative greedy mismatch: {plain} vs {drafted}")

        model.close()
        split.close()

    def test_mlx_vs_pytorch_and_split_and_drafter(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX not installed on this platform")
        from runtime_cuda.qwen4 import Qwen4CUDAModel
        from runtime_mlx.qwen4 import Qwen4DrafterMLX, Qwen4MLXModel, stream_qwen4

        pt_model = Qwen4CUDAModel(self.whole_dir, device="cpu")
        mx_model = Qwen4MLXModel(self.whole_dir)
        mx_split = Qwen4MLXModel(self.split_dir, router_mode="stock")
        mx_drafter = Qwen4DrafterMLX(self.drafter_dir)

        seq = [10, 42, 7, 2, 19, 88, 101, 5, 13, 27, 64, 99]
        lg_pt = pt_model.forward(torch.tensor([seq], dtype=torch.long), cache=None).numpy()

        lg_mx_full = mx_model(mx.array([seq], dtype=mx.int32), cache=None)
        mx.eval(lg_mx_full)
        diff_pt_mx = float(np.abs(lg_pt - np.array(lg_mx_full, dtype=np.float32)).max())
        self.assertLess(diff_pt_mx, 2.5e-2, f"PyTorch vs MLX logit mismatch: {diff_pt_mx}")

        cache = mx_model.make_cache()
        p0 = mx_model(mx.array([seq[:9]], dtype=mx.int32), cache=cache)
        parts = [p0]
        for t in range(9, len(seq)):
            parts.append(mx_model(mx.array([[seq[t]]], dtype=mx.int32), cache=cache))
        lg_mx_inc = mx.concatenate(parts, axis=1)
        mx.eval(lg_mx_inc)
        diff_mx_cache = float(np.abs(np.array(lg_mx_full, dtype=np.float32) - np.array(lg_mx_inc, dtype=np.float32)).max())
        self.assertLess(diff_mx_cache, 2.5e-2, f"MLX prefill vs cached decode mismatch: {diff_mx_cache}")

        lg_mx_split = mx_split(mx.array([seq], dtype=mx.int32), cache=None)
        mx.eval(lg_mx_split)
        diff_mx_split = float(np.abs(np.array(lg_mx_full, dtype=np.float32) - np.array(lg_mx_split, dtype=np.float32)).max())
        self.assertLess(diff_mx_split, 1e-3, f"MLX whole vs split mismatch: {diff_mx_split}")

        plain = [t for ch in stream_qwen4(mx_model, seq[:6], max_tokens=10, temp=0.0, eos_ids={999}) for t in ch]
        drafted = [t for ch in stream_qwen4(mx_model, seq[:6], max_tokens=10, temp=0.0, eos_ids={999}, drafter=mx_drafter, draft_steps=3) for t in ch]
        self.assertEqual(plain, drafted, f"MLX speculative greedy mismatch: {plain} vs {drafted}")

        pt_model.close()
        mx_model.close()
        mx_split.close()

    def test_ple_parallel_pread_and_ram_pinning(self):
        """Bit-exact parity (`max_abs_diff == 0.0`) across serial pread, QD=16 parallel pread, partial & full hot-bucket RAM pinning."""
        from runtime_cuda.qwen4.codec import PLETableReader
        from runtime_cuda.qwen4.model import Qwen4CUDAModel

        luts_np = {k: v.cpu().numpy() for k, v in st_load_pt(str(self.whole_dir / "luts.safetensors")).items()}
        r_serial = PLETableReader(self.whole_dir, luts_np, ple_ram_mb=0.0, io_workers=1)
        r_par = PLETableReader(self.whole_dir, luts_np, ple_ram_mb=0.0, io_workers=16)

        b0 = r_serial.buckets[0]
        b0_bytes = int(b0.get("nbytes", int(b0["rows"]) * int(b0["row_bytes"])))
        r_partial = PLETableReader(self.whole_dir, luts_np, ple_ram_mb=(b0_bytes + 64) / 1e6, io_workers=16)
        r_full = PLETableReader(self.whole_dir, luts_np, ple_ram_mb=64.0, io_workers=16)

        try:
            self.assertEqual(r_serial.pinned_buckets, [])
            self.assertEqual(r_par.pinned_buckets, [])
            self.assertIn(0, r_partial.pinned_buckets)
            self.assertGreater(len(r_full.pinned_buckets), len(r_partial.pinned_buckets))

            rng = np.random.default_rng(12345)
            row_ids = rng.integers(0, r_serial.num_rows, size=(3, 16), dtype=np.int64)
            all_ids = np.arange(r_serial.num_rows, dtype=np.int64)

            ref_batch = r_serial.lookup_rows(row_ids)
            par_batch = r_par.lookup_rows(row_ids)
            part_batch = r_partial.lookup_rows(row_ids)
            full_batch = r_full.lookup_rows(row_ids)

            self.assertEqual(float(np.abs(ref_batch - par_batch).max()), 0.0)
            self.assertEqual(float(np.abs(ref_batch - part_batch).max()), 0.0)
            self.assertEqual(float(np.abs(ref_batch - full_batch).max()), 0.0)

            ref_all = r_serial.lookup_rows(all_ids)
            part_all = r_partial.lookup_rows(all_ids)
            full_all = r_full.lookup_rows(all_ids)
            self.assertEqual(float(np.abs(ref_all - part_all).max()), 0.0)
            self.assertEqual(float(np.abs(ref_all - full_all).max()), 0.0)

            self.assertEqual(r_par.ram_hits, 0)
            self.assertGreater(r_par.disk_reads, 0)
            self.assertGreater(r_partial.ram_hits, 0)
            self.assertGreater(r_partial.disk_reads, 0)
            self.assertGreater(r_full.ram_hits, r_partial.ram_hits)
            self.assertEqual(r_full.disk_reads, 0)

            m0 = Qwen4CUDAModel(self.whole_dir, device="cpu", ple_ram_mb=0.0)
            m1 = Qwen4CUDAModel(self.whole_dir, device="cpu", ple_ram_mb=64.0)
            try:
                inp = torch.tensor([[1, 7, 13, 42, 99, 5]], dtype=torch.long)
                with torch.no_grad():
                    y0 = m0.forward(inp)
                    y1 = m1.forward(inp)
                self.assertEqual(float((y0 - y1).abs().max().item()), 0.0)
            finally:
                m0.close()
                m1.close()
            try:
                import mlx.core as mx
                from runtime_mlx.qwen4.model import Qwen4MLXModel

                mx0 = Qwen4MLXModel(self.whole_dir, ple_ram_mb=0.0)
                mx1 = Qwen4MLXModel(self.whole_dir, ple_ram_mb=64.0)
                try:
                    x_mx = mx.array([[1, 7, 13, 42, 99, 5]], dtype=mx.int32)
                    ym0 = mx0(x_mx)
                    ym1 = mx1(x_mx)
                    mx.eval(ym0, ym1)
                    self.assertEqual(
                        float(np.abs(np.array(ym0, dtype=np.float32) - np.array(ym1, dtype=np.float32)).max()),
                        0.0,
                    )
                finally:
                    mx0.close()
                    mx1.close()
            except ImportError:
                pass
        finally:
            r_serial.close()
            r_par.close()
            r_partial.close()
            r_full.close()

    def test_zero_replay_verify_rollback(self):
        """Verify zero-replay T=4 verify rollback for `n_keep` in 1..3 and causal drafter KV parity on PyTorch and MLX."""
        from runtime_cuda.qwen4 import Qwen4CUDAModel, Qwen4DrafterCUDA

        torch.manual_seed(123)
        H = 64
        model = Qwen4CUDAModel(self.whole_dir, device="cpu")
        drafter = Qwen4DrafterCUDA(self.drafter_dir, device="cpu")
        try:
            emb_seq = torch.randn(1, 7, H, dtype=torch.bfloat16) * 0.2
            h_seq = torch.randn(1, 7, H, dtype=torch.bfloat16) * 0.2
            full_d = drafter.step(emb_seq, h_seq, kv_cache=None)
            d_kv = drafter.make_cache(max_seq=32)
            p1 = drafter.step(emb_seq[:, :4, :], h_seq[:, :4, :], kv_cache=d_kv)
            p2 = drafter.step(emb_seq[:, 4:5, :], h_seq[:, 4:5, :], kv_cache=d_kv)
            p3 = drafter.step(emb_seq[:, 5:7, :], h_seq[:, 5:7, :], kv_cache=d_kv)
            inc_d = torch.cat([p1, p2, p3], dim=1)
            self.assertLess(float((full_d - inc_d).abs().max().item()), 1e-2)

            prompt = [10, 42, 7, 2, 19, 88]
            verify4 = [101, 5, 13, 27]
            follow = [64, 99]
            for n_keep in (1, 2, 3):
                ref_seq = prompt + verify4[:n_keep] + follow
                lg_ref = model.forward(torch.tensor([ref_seq], dtype=torch.long), cache=None)

                c = model.make_cache(1, max_seq=64)
                c.ensure_verify_buffers(4)
                _ = model.forward(torch.tensor([prompt], dtype=torch.long), cache=c)
                start_pos = c.seen_tokens
                prev_ple = {li: ctx.copy() for li, ctx in c.ple_ctx.items()}
                _ = model.forward(torch.tensor([verify4], dtype=torch.long), cache=c, record_hist=True)
                c.rollback_verify(n_keep, start_pos, prev_ple, verify4[:n_keep])
                lg_fol = model.forward(torch.tensor([follow], dtype=torch.long), cache=c)
                diff = float((lg_ref[:, -len(follow) :] - lg_fol).abs().max().item())
                self.assertLess(diff, 2e-2, f"PyTorch rollback_verify(n_keep={n_keep}) mismatch: {diff}")

            try:
                import mlx.core as mx
                from runtime_mlx.qwen4 import Qwen4DrafterMLX, Qwen4MLXModel

                mx_model = Qwen4MLXModel(self.whole_dir)
                mx_drafter = Qwen4DrafterMLX(self.drafter_dir)
                try:
                    em_mx = mx.array(emb_seq.float().numpy(), dtype=mx.bfloat16)
                    hm_mx = mx.array(h_seq.float().numpy(), dtype=mx.bfloat16)
                    fd_mx = mx_drafter.step(em_mx, hm_mx, kv_cache=None)
                    dkv_mx = mx_drafter.make_cache(max_seq=32)
                    q1 = mx_drafter.step(em_mx[:, :4, :], hm_mx[:, :4, :], kv_cache=dkv_mx)
                    q2 = mx_drafter.step(em_mx[:, 4:5, :], hm_mx[:, 4:5, :], kv_cache=dkv_mx)
                    q3 = mx_drafter.step(em_mx[:, 5:7, :], hm_mx[:, 5:7, :], kv_cache=dkv_mx)
                    inc_mx = mx.concatenate([q1, q2, q3], axis=1)
                    mx.eval(fd_mx, inc_mx)
                    self.assertLess(
                        float(np.abs(np.array(fd_mx.astype(mx.float32)) - np.array(inc_mx.astype(mx.float32))).max()),
                        2e-2,
                    )

                    for n_keep in (1, 2, 3):
                        ref_seq = prompt + verify4[:n_keep] + follow
                        lg_r = mx_model(mx.array([ref_seq], dtype=mx.int32), cache=None)
                        cm = mx_model.make_cache(max_seq=64)
                        _ = mx_model(mx.array([prompt], dtype=mx.int32), cache=cm)
                        sp = cm.seen_tokens
                        pp = {li: ctx.copy() for li, ctx in cm.ple_ctx.items() if ctx is not None}
                        _ = mx_model(mx.array([verify4], dtype=mx.int32), cache=cm, record_hist=True)
                        cm.rollback_verify(n_keep, sp, pp, verify4[:n_keep])
                        lg_f = mx_model(mx.array([follow], dtype=mx.int32), cache=cm)
                        mx.eval(lg_r, lg_f)
                        diff_m = float(
                            np.abs(np.array(lg_r[:, -len(follow) :].astype(mx.float32)) - np.array(lg_f.astype(mx.float32))).max()
                        )
                        self.assertLess(diff_m, 2e-2, f"MLX rollback_verify(n_keep={n_keep}) mismatch: {diff_m}")
                finally:
                    mx_model.close()
            except ImportError:
                pass
        finally:
            model.close()


if __name__ == "__main__":
    unittest.main()
