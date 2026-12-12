"""Numerical wire-format and weight-lifetime tests for packed Qwen4 vision.

Set QWEN4_VISION_QUANT_REFERENCE to the compiler's vision_quant.py to also
check serialized bytes with its packers and use VisionBundle's decoded weights.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
import weakref
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Independent transcription of the periods used by the wire-format writer.
WIDTHS = {
    "rtr2": (2,), "rtr2p25": (2, 2, 2, 3), "rtr2p5": (2, 3),
    "rtr2p75": (2, 3, 3, 3), "rtr3": (3,), "rtr3p5": (3, 4),
    "rtr4": (4,), "rtr5": (5,), "lm6": (6,), "lm8": (8,),
}
ROOT = "model.visual."
WEIGHTS, LUTS = "vision_packed.safetensors", "luts.safetensors"


def _pack(fmt, symbols, widths):
    if fmt == "lm8":
        return symbols.astype(np.uint8)
    if fmt.startswith("rtr"):
        symbols, widths = symbols[:, ::-1], widths[::-1]
    bit = np.arange(max(widths))
    fields = ((symbols[:, :, None] >> bit) & 1)[:, bit < widths[:, None]]
    packed = np.packbits(fields, axis=1, bitorder="little")
    padded = np.pad(packed, ((0, 0), (0, -packed.shape[1] % 4)))
    return np.ascontiguousarray(padded).view("<i4")


def _make_linear(fmt, shape, seed, lut):
    rng = np.random.default_rng(seed)
    m, k = shape
    widths = np.resize(WIDTHS[fmt], k)
    symbols = rng.integers(1 << widths, size=shape, dtype=np.int32)
    indices = symbols.copy()
    if fmt.startswith("rtr"):
        for col in range(1, k):
            indices[:, col] |= (indices[:, col - 1] << int(widths[col])) & 4095
    signs = rng.choice([-1, 1], size=k).astype(np.int8)
    scales = rng.uniform(0.013, 0.035, size=m).astype(np.float16)
    fields = {"codes": _pack(fmt, symbols, widths), "in_sign_bits": np.packbits(signs > 0, bitorder="little"),
              "scales": scales}

    # Butterfly sums in double precision give an independent inverse rotation.
    # The reference rounds the lookup product to FP32 only for trellis tables.
    dtype = np.float32 if fmt.startswith("rtr") else np.float64
    rotated = (lut[indices].astype(dtype) * scales[:, None]).astype(np.float64)
    block = min(128, k & -k)
    span = 1
    while span < block:
        pairs = rotated.reshape(-1, 2, span)
        left, right = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0], pairs[:, 1] = left + right, left - right
        span *= 2
    w = (rotated * signs / np.sqrt(block)).astype(np.float32)
    # Round-to-nearest-even BF16 and keep the result in NumPy-readable FP32.
    raw = w.view(np.uint32)
    expected = ((raw + 0x7fff + ((raw >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)
    return fields, indices, signs, expected


def _check_numeric(actual, expected):
    np.testing.assert_equal(actual.shape, expected.shape)
    actual, expected = actual.astype(np.float64), expected.astype(np.float64)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-2)
    # Check every reconstructed row / visual token, so a bad row cannot hide.
    cosine = (actual * expected).sum(-1) / (np.linalg.norm(actual, axis=-1) * np.linalg.norm(expected, axis=-1))
    if not np.all(cosine >= 0.99999):
        raise AssertionError(f"Lowest row cosine {cosine.min():.9f} is below 0.99999")


def _write_bundle(directory, cfg, matrices, kept=None):
    from safetensors.numpy import save_file

    directory.mkdir()
    tables, packed, linears, indices, signs, decoded = {}, {}, {}, {}, {}, {}
    for i, (name, fmt, shape) in enumerate(matrices):
        size = 4096 if fmt.startswith("rtr") else 1 << WIDTHS[fmt][0]
        # An unordered table catches using the state itself as an emission.
        lut_key = "table_" + fmt
        if lut_key not in tables:
            tables[lut_key] = np.random.default_rng(900 + i).uniform(-1, 1, size).astype(
                np.float16 if i % 2 == 0 else np.float32)
        fields, indices[name], signs[name], decoded[name] = _make_linear(fmt, shape, 100 + i, tables[lut_key])
        packed.update({ROOT + name + "." + field: v for field, v in fields.items()})
        k = shape[1]
        linears[ROOT + name] = {"fmt": fmt, "bits": sum(WIDTHS[fmt]) / len(WIDTHS[fmt]), "shape": list(shape),
                                "block_size": min(128, k & -k), "in_seed": 100 + i, "lut_key": lut_key}
    payload = sum(a.nbytes for a in (*packed.values(), *tables.values()))
    if kept:
        import torch
        from safetensors.torch import save_file as save_torch

        tensors = {name: torch.from_numpy(a) for name, a in packed.items()}
        tensors.update({ROOT + key: tensor for key, tensor in kept.items()})
        save_torch(tensors, directory / WEIGHTS)
        payload += sum(t.nbytes for t in kept.values())
    else:
        save_file(packed, directory / WEIGHTS)
    save_file(tables, directory / LUTS)
    for name, data in {
        "vision_config": cfg, "vision_meta": {"format": "qwen4-vision-packed-1", "linears": linears},
        "preprocessor_config": {"patch_size": cfg["patch_size"]}, "processor_config": {},
        "video_preprocessor_config": {},
    }.items():
        (directory / (name + ".json")).write_text(json.dumps(data))
    files = {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in directory.iterdir()}
    weight_bytes = files[WEIGHTS]["bytes"] + files[LUTS]["bytes"]
    params = sum(a.size for a in decoded.values()) + sum(t.numel() for t in (kept or {}).values())
    manifest = {"format": "qwen4-vision-1", "quantized": True, "variant": "4.0bpw", "param_count": params,
                "avg_bpw": 8 * weight_bytes / params, "weight_file": WEIGHTS, "luts_file": LUTS,
                "meta_file": "vision_meta.json", "files": files, "weight_bytes": weight_bytes,
                "payload_bytes": payload, "sha256": files[WEIGHTS]["sha256"], "serialized_bytes": 0}
    while True:
        contents = json.dumps(manifest)
        total = sum(v["bytes"] for v in files.values()) + len(contents)
        if total == manifest["serialized_bytes"]:
            break
        manifest["serialized_bytes"] = total
    (directory / "manifest.json").write_text(contents)

    if os.environ.get("QWEN4_VISION_QUANT_REFERENCE"):
        # The external compiler imports its own opgraph package. A fresh process
        # keeps its modules separate even if unittest/pytest already imported ours.
        sidecar = directory.with_suffix(".npz")
        np.savez(sidecar, **{name + ".indices": idx for name, idx in indices.items()},
                 **{name + ".signs": s for name, s in signs.items()})
        subprocess.run([sys.executable, __file__, "--compiler-oracle", str(directory), str(sidecar)], check=True)
        with np.load(sidecar) as oracle:
            for name, independent in decoded.items():
                _check_numeric(independent, oracle[name])
                decoded[name] = oracle[name]
    return manifest, indices, decoded


def _compiler_oracle(directory, sidecar):
    import torch
    from safetensors import safe_open

    path = Path(os.environ["QWEN4_VISION_QUANT_REFERENCE"])
    if path.is_dir():
        path = path / "vision_quant.py"
    spec = importlib.util.spec_from_file_location("packed_vision_compiler_oracle", path)
    ref = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ref
    spec.loader.exec_module(ref)
    bundle = ref.VisionBundle(directory)
    bundle.verify()
    with np.load(sidecar) as expected, safe_open(directory / WEIGHTS, framework="pt") as disk:
        for key, desc in bundle.linears.items():
            name, fmt = key.removeprefix(ROOT), desc["fmt"]
            idx = expected[name + ".indices"]
            if fmt.startswith("rtr"):
                packed = ref.C.pack_periodic_trellis_u32(torch.from_numpy(idx), ref.wire.TRELLIS_STEPS[fmt])
            else:
                packed = torch.from_numpy(ref.wire.pack_lm_codes(idx, int(fmt[2:])))
                if fmt == "lm6":
                    packed = packed.view(torch.int32)
            actual = disk.get_tensor(key + ".codes")
            torch.testing.assert_close(packed, actual, rtol=0, atol=0)
            np.testing.assert_array_equal(ref._indices_from_packed(fmt, actual, idx.shape[1]).numpy(), idx)
            np.testing.assert_array_equal(disk.get_tensor(key + ".in_sign_bits").numpy(),
                                          ref.wire.pack_signs(expected[name + ".signs"]))
    state = bundle.state_dict()
    np.savez(sidecar, **{name.removeprefix(ROOT): state[name.removeprefix(ROOT) + ".weight"].float().numpy()
                         for name in bundle.linears})


def _backend(name):
    if name in ("torch", "cuda"):
        import torch

        from runtime_cuda.qwen4 import vision

        device = "cuda" if name == "cuda" else "cpu"
        return (vision.Qwen4VisionCUDA, {"device": device}, vision._unpack_vision_indices,
                lambda x: torch.as_tensor(x, device=device))
    import mlx.core as mx

    from runtime_mlx.qwen4 import vision

    return vision.Qwen4VisionMLX, {}, vision._unpack_vision_indices, mx.array


def _as_numpy(a):
    if hasattr(a, "detach"):
        return a.detach().float().cpu().numpy()
    import mlx.core as mx
    return np.asarray(a.astype(mx.float32))


def _integer_array(a):
    return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MLX = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx.core") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


@unittest.skipUnless(HAS_SAFETENSORS, "requires safetensors")
class TestPackedVisionFormat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.cases = {}
        for k in (1152, 4304):
            path = Path(temp.name) / str(k)
            cfg = {"depth": 10, "hidden_size": 4, "num_heads": 1, "intermediate_size": k, "num_position_embeddings": 4,
                   "spatial_merge_size": 2, "patch_size": 4}
            matrices = [(f"blocks.{i}.mlp.linear_fc2", fmt, (4, k)) for i, fmt in enumerate(WIDTHS)]
            _, idx, w = _write_bundle(path, cfg, matrices)
            cls.cases[k] = (path, idx, w)

    def check_formats(self, backend):
        from safetensors.numpy import load_file

        make, options, unpack, array = _backend(backend)
        for k, (path, indices, decoded) in self.cases.items():
            tower = make(path, mode="stream", **options)
            packed = load_file(path / WEIGHTS)
            with tower._reader("stream") as read:
                for i, fmt in enumerate(WIDTHS):
                    with self.subTest(backend=backend, fmt=fmt, k=k):
                        stage = f"blocks.{i}"
                        name = stage + ".mlp.linear_fc2"
                        codes = packed[ROOT + name + ".codes"]
                        idx = unpack(array(codes), fmt, k)
                        self.assertRegex(str(idx.dtype), r"(u?int)(8|16|32|64)")
                        np.testing.assert_array_equal(_integer_array(idx), indices[name])
                        if fmt != "lm8":
                            # A signed word with bit 31 set must decode as unsigned.
                            # Trellis state windows extending past the last payload
                            # bit must ignore even nonzero unused bits in a word.
                            unsigned = codes.view(np.uint32).copy()
                            bits_used = k // len(WIDTHS[fmt]) * sum(WIDTHS[fmt]) % 32
                            if bits_used:
                                unsigned[:, -1] |= np.uint32((0xffffffff << bits_used) & 0xffffffff)
                            np.testing.assert_array_equal(_integer_array(unpack(array(unsigned), fmt, k)), indices[name])
                        group = read(stage)
                        self.assertEqual(set(group), {"mlp.linear_fc2.weight"})
                        weight = group["mlp.linear_fc2.weight"]
                        self.assertIn("bfloat16", str(weight.dtype))
                        _check_numeric(_as_numpy(weight), decoded[name])

    @unittest.skipUnless(HAS_TORCH, "requires PyTorch")
    def test_torch_all_formats_at_both_widths(self):
        import torch

        self.check_formats("torch")
        if torch.cuda.is_available():
            self.check_formats("cuda")

    @unittest.skipUnless(HAS_MLX, "requires MLX")
    def test_mlx_all_formats_at_both_widths(self):
        self.check_formats("mlx")


@unittest.skipUnless(HAS_TORCH and HAS_SAFETENSORS, "tower comparison uses a PyTorch BF16 reference")
class TestPackedVisionTower(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from safetensors.torch import save_file

        from runtime_cuda.qwen4.vision import Qwen4VisionCUDA
        if __package__:
            from .test_qwen4_vision_towers import CONFIG, GRID, _fixture
        else:
            from test_qwen4_vision_towers import CONFIG, GRID, _fixture

        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.packed = root / "packed"
        cls.dense = root / "bf16"
        cls.dense.mkdir()
        cls.pixels, weights = _fixture(cls.dense)
        cls.grid = GRID
        names = [name[:-7] for name, w in weights.items()
                 if name.startswith(("blocks.", "merger.")) and name.endswith(".weight") and w.ndim == 2]
        matrices = [(n, f, weights[n + ".weight"].shape) for n, f in zip(names, WIDTHS, strict=True)]
        kept = {n: t for n, t in weights.items() if n.removesuffix(".weight") not in names}
        cls.manifest, _, decoded = _write_bundle(cls.packed, CONFIG, matrices, kept)
        weights.update({n + ".weight": torch.from_numpy(w).bfloat16() for n, w in decoded.items()})
        cls.decoded_bytes = sum(t.nbytes for t in weights.values())
        cls.stage_for_fmt = {fmt: name.rsplit(".", 2)[0] if name.startswith("blocks.") else "merger"
                             for name, fmt, _ in matrices}
        save_file(weights, cls.dense / "vision_bf16.safetensors")
        tower = Qwen4VisionCUDA(cls.dense, mode="resident", device="cpu")
        cls.expected = _as_numpy(tower.encode(cls.pixels, cls.grid))

    def check_tower(self, backend):
        make, options, _, _ = _backend(backend)
        dense_outputs = {}
        if backend == "mlx":
            import mlx.core as mx
            for device in (mx.default_device(), mx.cpu):
                with mx.stream(device):
                    dense = make(self.dense, mode="stream")
                    dense_outputs[str(mx.default_device())] = _as_numpy(dense.encode(self.pixels, self.grid))
        modes = [("stream", False), ("cpu", False), ("offload", False), ("resident", False)]
        if backend != "cuda":  # An NVIDIA test runner may have other models occupying its GPU.
            modes.extend([("auto", False), ("auto", True)])
        for mode, split in modes:
            resolved = ("stream" if split else "offload") if mode == "auto" else mode
            with self.subTest(backend=backend, mode=mode, split=split):
                measure_metal = backend == "mlx" and mode == "resident" and mx.default_device() == mx.gpu
                if measure_metal:
                    mx.synchronize()
                    baseline = mx.get_active_memory()
                with patch.object(make, "_dequantize_linear", side_effect=AssertionError("decoded at construction")):
                    tower = make(self.packed, mode=mode, is_split=split, **options)
                if measure_metal:
                    mx.synchronize()
                    retained = mx.get_active_memory() - baseline
                    self.assertGreaterEqual(retained, self.manifest["payload_bytes"])
                    self.assertLess(retained, self.decoded_bytes)
                native_expected = self.expected
                if backend == "mlx":
                    if mode == "auto" and not split and mx.default_device() == mx.cpu:
                        resolved = "cpu"
                    device = mx.Device(mx.cpu) if resolved == "cpu" else mx.default_device()
                    native_expected = dense_outputs[str(device)]
                self.check_encode(tower, resolved, backend, native_expected)
                stats = tower.vision_stats
                self.assertEqual(stats["resolved_mode"], resolved)
                self.assertEqual(stats["visual_tokens"], len(self.expected))
                self.assertEqual(stats["variant"], self.manifest["variant"])
                self.assertEqual(stats["avg_bpw"], self.manifest["avg_bpw"])
                self.assertEqual(stats["resident_bytes"], self.manifest["payload_bytes"] if resolved == "resident" else 0)
                if resolved == "resident":
                    self.assertLess(stats["resident_bytes"], 0.8 * self.decoded_bytes)
                    # Hide every bundle file. This detects reopening metadata too.
                    hidden = self.packed.with_name("hidden")
                    self.packed.rename(hidden)
                    try:
                        with patch.object(tower, "_open_weights", side_effect=AssertionError("warm disk read")):
                            self.check_encode(tower, resolved, backend, native_expected)
                    finally:
                        hidden.rename(self.packed)

    def check_encode(self, tower, mode, backend, native_expected):
        decoded_stages, weights, raw = [], [], []
        decode = tower._dequantize_linear
        staged = mode in ("stream", "resident", "cpu")

        def watch(collection, label, array):
            try:
                collection.append((label, weakref.ref(array)))
            except TypeError:
                # Older MLX bindings expose no weak references to arrays.
                if backend != "mlx":
                    raise

        open_weights = tower._open_weights
        opened = set()

        @contextmanager
        def watch_file(path, mode):
            with open_weights(path, mode) as (keys, get_tensor):
                def get(key):
                    if path.name == WEIGHTS and mode in ("stream", "cpu"):
                        # The next stage may open only after the previous stage ran.
                        # Lookup tables are shared across stages and live separately.
                        stage = tower.stages[stage_number]
                        prefix = (ROOT + "patch_embed.", ROOT + "pos_embed.") if stage == "patch" else ROOT + stage + "."
                        self.assertTrue(key.startswith(prefix), f"read {key} while computing {stage}")
                        self.assertTrue(all(ref() is None for earlier, ref in raw if earlier not in (stage, LUTS)),
                                        "file-backed weights survived into the next stage")
                    tensor = get_tensor(key)
                    watch(raw, tower.stages[stage_number] if path.name == WEIGHTS else LUTS, tensor)
                    return tensor
                opened.add(path.name)
                yield keys, get

        def track(desc, *fields):
            stage = self.stage_for_fmt[desc["fmt"]]
            if backend == "mlx" and mode == "cpu":
                self.assertEqual(mx.default_device(), mx.Device(mx.cpu))
            if staged:
                self.assertTrue(all(ref() is None for group, ref in weights if group != stage),
                                "decoded weight survived into the next stage")
            weight = decode(desc, *fields)
            watch(weights, stage, weight)
            decoded_stages.append(stage)
            return weight

        stage_number = 0

        def observe(method):
            def run(*args, **kwargs):
                nonlocal stage_number
                stage = tower.stages[stage_number]
                stage_number += 1
                if staged:
                    expected = [s for s in self.stage_for_fmt.values() if s in tower.stages[:stage_number]]
                    self.assertCountEqual(decoded_stages, expected, f"decode order at {stage}")
                return method(*args, **kwargs)
            return run

        with ExitStack() as stack:
            stack.enter_context(patch.object(tower, "_dequantize_linear", new=track))
            stack.enter_context(patch.object(tower, "_open_weights", new=watch_file))
            for name in ("_patch", "_block", "_merger"):
                stack.enter_context(patch.object(tower, name, new=observe(getattr(tower, name))))
            if backend == "mlx" and mode == "cpu":
                import mlx.core as mx
                # Arrays use unified memory; checking the selected execution stream
                # at the actual matrix multiplication distinguishes CPU from Metal.
                devices = []
                real_addmm = mx.addmm

                def addmm(*args, **kw):
                    stream = kw.get("stream")
                    devices.append(mx.default_device() if stream is None else getattr(stream, "device", stream))
                    return real_addmm(*args, **kw)

                stack.enter_context(patch.object(mx, "addmm", new=addmm))
            output = tower.encode(self.pixels, self.grid)
            self.assertIn("bfloat16", str(output.dtype))
            actual = _as_numpy(output)
            _check_numeric(actual, self.expected)
            if backend == "mlx":
                _check_numeric(actual, native_expected)
            if backend == "mlx" and mode == "cpu":
                self.assertTrue(devices)
                self.assertTrue(all(device == mx.cpu for device in devices), devices)
        self.assertCountEqual(decoded_stages, self.stage_for_fmt.values())
        self.assertEqual(opened, set() if mode == "resident" else {LUTS, WEIGHTS})
        self.assertTrue(all(ref() is None for _, ref in raw), "file-backed weights retained after encode")
        self.assertTrue(all(ref() is None for _, ref in weights), "decoded weights retained after encode")

    def test_torch_all_modes(self):
        import torch

        self.check_tower("torch")
        if torch.cuda.is_available():
            self.check_tower("cuda")

    def test_auto_uses_available_memory(self):
        from runtime_cuda.qwen4.vision import Qwen4VisionCUDA

        tower = Qwen4VisionCUDA(self.packed, device="cuda")
        for free, expected in ((2 << 30, "offload"), (256 << 20, "stream"), (128 << 20, "cpu")):
            with self.subTest(free=free), patch("torch.cuda.mem_get_info", return_value=(free, 4 << 30)):
                self.assertEqual(tower._resolve_mode(), expected)
        if HAS_MLX:
            import mlx.core as mx
            from runtime_mlx.qwen4.vision import Qwen4VisionMLX

            if mx.default_device() == mx.gpu:
                tower = Qwen4VisionMLX(self.packed)
                with patch.object(mx, "device_info", return_value={"max_recommended_working_set_size": 2 << 30}):
                    for active, expected in ((0, "offload"), ((2 << 30) - (256 << 20), "stream")):
                        with self.subTest(active=active), patch.object(mx, "get_active_memory", return_value=active):
                            self.assertEqual(tower._resolve_mode(), expected)

    @unittest.skipUnless(HAS_MLX, "requires MLX")
    def test_mlx_all_modes(self):
        self.check_tower("mlx")


if __name__ == "__main__" and sys.argv[1:2] == ["--compiler-oracle"]:
    _compiler_oracle(Path(sys.argv[2]), Path(sys.argv[3]))
elif __name__ == "__main__":
    unittest.main()
