"""Unit tests for Inkling-2-Mini memory-and-disk flash split and Stage-2 L18 flash memory."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from runtime_mlx.inkling.split import (
    L18FlashMemory,
    L18State,
    SplitInt8Embed,
    SplitStore,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINK,
    TOK_END_MSG,
    TOK_MSG_MODEL,
    TOK_MSG_USER,
)
from runtime_mlx.runtime import detect_format, inspect_model


def _pack_int4_fp16(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_abs = np.abs(w).max(axis=-1)
    scales_f16 = (max_abs / 7.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    safe = np.where(scales_f32 > 0.0, scales_f32, 1.0)
    q = np.clip(np.round(w / safe[:, None]), -7, 7)
    q = np.where((scales_f32 > 0.0)[:, None], q, 0.0).astype(np.int16)
    q_u = (q + 8).astype(np.uint8)
    packed = (q_u[:, 0::2] & 0x0F) | ((q_u[:, 1::2] & 0x0F) << 4)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales_f16)


class TestInklingSplit(unittest.TestCase):
    def test_split_store_lru_and_pread(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            page = 4096
            cold_path = d / "layer_00_cold.bin"
            experts = []
            with open(cold_path, "wb") as f:
                for e in range(4):
                    if e == 0:
                        experts.append({"kept": True, "gu": {"fid": 1, "loc": 0}, "dn": {"fid": 1, "loc": 0}})
                        continue
                    f.write(b"\0" * (-f.tell() % page))
                    off = f.tell()
                    gu_c = np.full((64,), e + 1, dtype="<u4")
                    gu_s = np.full((8,), float(e) * 0.5, dtype="<f2")
                    dn_c = np.full((32,), e + 10, dtype="<u4")
                    dn_s = np.full((4,), float(e) * 0.25, dtype="<f2")
                    rec = b"".join([gu_c.tobytes(), gu_s.tobytes(), dn_c.tobytes(), dn_s.tobytes()])
                    f.write(rec)
                    experts.append({
                        "kept": False,
                        "off": off,
                        "len": len(rec),
                        "gu": {"fid": 1, "codes": gu_c.nbytes, "scales": gu_s.nbytes},
                        "dn": {"fid": 1, "codes": dn_c.nbytes, "scales": dn_s.nbytes},
                    })
            rec_len = experts[1]["len"]
            split = {
                "format": "inkling2-split-v2",
                "cache_bytes": rec_len * 2,
                "kept_experts": 1,
                "kept_bytes": 1024,
                "cold_experts": 3,
                "cold_bytes": rec_len * 3,
                "page": page,
                "embed": {"file": "embed_int8.bin", "rows": 4, "dim": 8, "scales_offset": 32},
                "layers": [{"cold_file": "layer_00_cold.bin", "experts": experts}],
            }
            (d / "split.json").write_text(json.dumps(split))

            store = SplitStore(d)
            try:
                e1, hit = store.fetch(0, 1)
                self.assertFalse(hit)
                self.assertEqual(int(np.array(e1.gu.codes)[0]), 2)
                e1_again, hit = store.fetch(0, 1)
                self.assertTrue(hit)
                self.assertIs(e1_again, e1)

                # Fill cache to capacity (2 entries), then fetch expert 3 pinning expert 1 -> evicts expert 2
                store.fetch(0, 2)
                store.fetch(0, 3, pinned={1})
                self.assertIsNotNone(store.lookup_cached(0, 1))
                self.assertIsNone(store.lookup_cached(0, 2))
                self.assertIsNotNone(store.lookup_cached(0, 3))

                # Transient prefill fetch with admit_to_cache=False must not evict cached entries
                store.fetch(0, 2, admit_to_cache=False)
                self.assertIsNotNone(store.lookup_cached(0, 1))
                self.assertIsNotNone(store.lookup_cached(0, 3))
                self.assertEqual(store.stats["reads"], 4)
            finally:
                store.close()

    def test_split_int8_embed_exact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rng = np.random.default_rng(7)
            w = rng.standard_normal((16, 32)).astype(np.float32)
            scales = (np.abs(w).max(axis=1) / 127.0).astype("<f2")
            q = np.clip(np.round(w / scales.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
            with open(d / "embed_int8.bin", "wb") as f:
                f.write(q.tobytes())
                f.write(scales.tobytes())
            norm_w = mx.ones((32,), dtype=mx.float32)
            emb = SplitInt8Embed(d, {"file": "embed_int8.bin", "rows": 16, "dim": 32, "scales_offset": 16 * 32}, norm_w, 1e-6)
            try:
                ids = [3, 0, 15, 7]
                got = np.array(emb(ids)[0])
                expected_raw = q[ids].astype(np.float32) * scales[ids].astype(np.float32)[:, None]
                expected = np.array(mx.fast.rms_norm(mx.array(expected_raw), norm_w, 1e-6))
                self.assertLess(float(np.max(np.abs(got - expected))), 1e-6)
            finally:
                emb.close()

    def test_l18_flash_memory_chunked_parity_and_clone(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rng = np.random.default_rng(123)
            H, sub_k, n_heads, key_dim, top_k, emb_dim = 32, 8, 2, 8, 4, 16
            rank, route_dim = 4, 8
            n_sub = 2 * rank + 1
            n_leaves = 2

            pkm_table = rng.standard_normal((sub_k * sub_k, emb_dim)).astype(np.float32) * 0.25
            tree_table = rng.standard_normal((n_leaves * n_sub, H)).astype(np.float32) * 0.25
            pkm_u8, pkm_s16 = _pack_int4_fp16(pkm_table)
            tr_u8, tr_s16 = _pack_int4_fp16(tree_table)

            flash_path = d / "l18_memory_flash.bin"
            with open(flash_path, "wb") as f:
                pkm_off = f.tell()
                f.write(pkm_u8.tobytes())
                f.write(pkm_s16.tobytes())
                tr_off = f.tell()
                f.write(tr_u8.tobytes())
                f.write(tr_s16.tobytes())

            ram = {
                "pkm.k1": mx.array(rng.standard_normal((n_heads, sub_k, key_dim)).astype(np.float16)),
                "pkm.k2": mx.array(rng.standard_normal((n_heads, sub_k, key_dim)).astype(np.float16)),
                "pkm.w_q": mx.array(rng.standard_normal((n_heads * 2 * key_dim, H)).astype(np.float16) * 0.2),
                "pkm.w_v": mx.array(rng.standard_normal((H, emb_dim)).astype(np.float16) * 0.2),
                "pkm.w_gamma": mx.array(rng.standard_normal((H, emb_dim)).astype(np.float16) * 0.1),
                "pkm.w_q_prompt": mx.array(rng.standard_normal((n_heads * 2 * key_dim, H)).astype(np.float16) * 0.2),
                "pkm.w_v_prompt": mx.array(rng.standard_normal((H, emb_dim)).astype(np.float16) * 0.2),
                "pkm.w_gamma_prompt": mx.array(rng.standard_normal((H, emb_dim)).astype(np.float16) * 0.1),
                "pkm.w_gate_prompt": mx.array(rng.standard_normal((emb_dim, H)).astype(np.float16) * 0.2),
                "pkm.w_gate_tok": mx.array(rng.standard_normal((emb_dim, H)).astype(np.float16) * 0.2),
                "pkm.out_scale": mx.array(np.array([1.0], dtype=np.float16)),
                "pkm.film_scale": mx.array(np.array([0.4], dtype=np.float16)),
                "pkm.think_scale": mx.array(np.array([0.85], dtype=np.float16)),
                "pkm.prompt_gate_bias": mx.array(np.array([0.4], dtype=np.float16)),
                "pkm.prompt_out_scale": mx.array(np.array([1.0], dtype=np.float16)),
                "pkm.prompt_film_scale": mx.array(np.array([0.25], dtype=np.float16)),
                "pkm.tok_gate_bias": mx.array(np.array([0.4], dtype=np.float16)),
                "tree.route_proj": mx.array(rng.standard_normal((H, route_dim)).astype(np.float16) * 0.2),
                "tree.tree_scales": mx.array(np.array([0.7], dtype=np.float16)),
                "tree.w_gate_w": mx.array(rng.standard_normal((1, H)).astype(np.float16) * 0.1),
                "tree.w_gate_b": mx.array(np.array([0.4], dtype=np.float16)),
                "tree.0.is_internal": mx.array(np.array([1, 0, 0], dtype=np.uint8)),
                "tree.0.left_child": mx.array(np.array([1, 1, 2], dtype=np.int32)),
                "tree.0.right_child": mx.array(np.array([2, 1, 2], dtype=np.int32)),
                "tree.0.node_to_leaf": mx.array(np.array([-1, 0, 1], dtype=np.int32)),
                "tree.0.node_w": mx.array(rng.standard_normal((3, route_dim)).astype(np.float16)),
                "tree.0.node_b": mx.array(np.zeros((3,), dtype=np.float16)),
                "tree.0.eb_shrink": mx.array(np.array([0.8, 0.9], dtype=np.float16)),
            }
            mx.save_safetensors(str(d / "l18_memory_ram.safetensors"), ram)

            special_ids = [TOK_MSG_USER, TOK_MSG_MODEL, TOK_CONTENT_TEXT, TOK_CONTENT_THINK, TOK_END_MSG]
            l18_cfg = {
                "layer_idx": 18,
                "flash_file": "l18_memory_flash.bin",
                "ram_file": "l18_memory_ram.safetensors",
                "special_ids": special_ids,
                "pkm": {
                    "sub_k": sub_k,
                    "n_heads": n_heads,
                    "key_dim": key_dim,
                    "top_k": top_k,
                    "emb_dim": emb_dim,
                    "silence_margin": 0.15,
                    "offset": pkm_off,
                    "packed_bytes": int(pkm_u8.nbytes),
                    "scale_bytes": int(pkm_s16.nbytes),
                    "num_rows": sub_k * sub_k,
                },
                "tree": {
                    "rank": rank,
                    "route_dim": route_dim,
                    "silence_margin": 0.12,
                    "trees": [{
                        "num_nodes": 3,
                        "num_leaves": n_leaves,
                        "max_depth": 1,
                        "offset": tr_off,
                        "packed_bytes": int(tr_u8.nbytes),
                        "scale_bytes": int(tr_s16.nbytes),
                    }],
                },
            }
            mem = L18FlashMemory(d, l18_cfg, hidden_size=H)
            try:
                ids = [TOK_MSG_USER, TOK_CONTENT_TEXT, 10, 20, 30, TOK_END_MSG, TOK_MSG_MODEL, TOK_CONTENT_THINK, 40, 50, TOK_END_MSG, TOK_CONTENT_TEXT, 60]
                h = rng.standard_normal((len(ids), H)).astype(np.float32)

                st_full = L18State(H)
                out_full = mem.apply_np(h, ids, st_full)
                self.assertGreater(float(np.linalg.norm(out_full - h)), 1e-2)
                # Special token positions must remain untouched
                for j, tid in enumerate(ids):
                    if tid in special_ids:
                        self.assertEqual(float(np.max(np.abs(out_full[j] - h[j]))), 0.0)

                # Chunked prefill + single-token decode must match full-sequence pass bit-for-bit
                st_chunk = L18State(H)
                chunks = [mem.apply_np(h[0:4], ids[0:4], st_chunk), mem.apply_np(h[4:8], ids[4:8], st_chunk)]
                cloned = st_chunk.clone()
                for t in range(8, len(ids)):
                    chunks.append(mem.apply_np(h[t : t + 1], ids[t : t + 1], st_chunk))
                out_chunk = np.concatenate(chunks, axis=0)
                self.assertLess(float(np.max(np.abs(out_chunk - out_full))), 1e-6)

                # Cloned state remains independent and reproduces the same suffix
                suffix = np.concatenate([mem.apply_np(h[t : t + 1], ids[t : t + 1], cloned) for t in range(8, len(ids))], axis=0)
                self.assertLess(float(np.max(np.abs(suffix - out_full[8:]))), 1e-6)
            finally:
                mem.close()

    def test_inspect_model_split_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(json.dumps({
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "text_config": {"model_type": "inkling2_loop_text", "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024},
            }))
            (d / "manifest.json").write_text(json.dumps({"format": "inkling2-packed-v1", "packed_text_gb": 8.85}))
            (d / "split.json").write_text(json.dumps({
                "format": "inkling2-split-v2",
                "kept_experts": 1059,
                "cold_experts": 2013,
                "kept_bytes": 2599400000,
                "cold_bytes": 5353000000,
                "l18": {"layer_idx": 18},
            }))
            self.assertEqual(detect_format(d), "inkling2-packed")
            info = inspect_model(d)
            self.assertEqual(info["split_format"], "inkling2-split-v2")
            self.assertEqual(info["kept_experts"], 1059)
            self.assertTrue(info["has_l18_memory"])


if __name__ == "__main__":
    unittest.main()
