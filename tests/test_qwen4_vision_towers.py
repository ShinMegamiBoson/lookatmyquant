"""Numerical and weight-lifetime checks for the Qwen4 BF16 vision projector."""
from __future__ import annotations

import base64
import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
import unittest
import weakref
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from runtime_cuda import _backend
from runtime_cuda.qwen4.vision import Qwen4VisionCUDA

CONFIG = {
    "depth": 2, "hidden_size": 64, "num_heads": 4, "intermediate_size": 128, "num_position_embeddings": 16,
    "out_hidden_size": 32, "in_channels": 3, "patch_size": 4, "temporal_patch_size": 2, "spatial_merge_size": 2,
    "hidden_act": "gelu_pytorch_tanh",
}
GRID = np.array([[2, 2, 4], [1, 4, 6]], dtype=np.int64)
# All ten merged token vectors from the exact upstream Qwen4MoeVisionModel
# (BF16 CPU scaled-dot-product attention). test_local_upstream reproduces these.
UPSTREAM_BF16 = (
    "kr0mvf+8BL4AvGe9xD3svPi8Gr3KvUG6FbsxPag7DzwFPjS8pzuYuwg677qEPLi84r0PPYW8DL5yPaS8nz0IvdS8Yj1lPXS9Gjy4"
    "vZw9JL26vYM9vTxlPJI9Mj5Nu4G9nL0vPFc9LD0hvYo9fz1gPSq9CbtgPXM9ib0JvcU9Sb1aPKa98z2nPBi9tbywPTC9uLuhO365"
    "kL1Pu0S9qL2xvYo8yz0tPa28p72OPA+9Lj3avc+8/T0ovdc8uT24vVy8Uz1TPd67ob2dvfI8kT0MvXY8vbwRvou9NL2iPd88yzyC"
    "Paa8tTzuPd+85j3hPZW8ur3cvFg9Iz2rvJa9qr2PvOG7UzypO5E9Vj2EvcM9eLuOvRm9j72IPQU8eD2TPCK+NT3GvWS9oT2TPEo9"
    "Wr3gO3+9XD0JPJu9gT0APuo9vz3tO828dT3LvKo8AbxwPc47J72CPf08DLwVvRs7gb2AvaW9NruQPZe8ez3mPZ09hD0rvTe8Tj3H"
    "PVm8ob0ivVe9QD0+PeK9S71pvZC8qD2JvAk957zFPc08cj0HvZa8j7zGPTO9Aj0YPoi83j2tPRo9Cr2bPdo9TD1vPX691b0gPAk+"
    "XDpfPUW9brxlvZI9lz2+PMQ8jb22vIU9Rz1XvSA8aD1yvYU98btLO+89oT0jvTq92L1kPRy8Gz1UvEu93rzWOx09Aj0jPcK9qj3x"
    "OwC9NL0bPfE8ZDuRPK68Kr2kvC29bL2Euka8lL2vPQI+rT3Bvfs7Gj7BPRM9tr3lvLe9Lj20PRu9W71yvdc9jz2Duxi9pbkOvhE9"
    "1b08Pda9Ur2jvCq9iTxvPRO7o7yNPXA8b737PGu8mL1NPWk87DwfPA=="
)


def _shapes(cfg):
    d, inner = cfg["hidden_size"], cfg["intermediate_size"]
    merged = d * cfg["spatial_merge_size"] ** 2
    p = cfg["patch_size"]
    shapes = {
        "patch_embed.proj.weight": (d, cfg["in_channels"], cfg["temporal_patch_size"], p, p),
        "patch_embed.proj.bias": (d,),
        "pos_embed.weight": (cfg["num_position_embeddings"], d),
    }

    def affine(name, output, input_=None):
        shapes[name + ".weight"] = (output,) if input_ is None else (output, input_)
        shapes[name + ".bias"] = (output,)

    for i in range(cfg["depth"]):
        block = f"blocks.{i}."
        affine(block + "norm1", d)
        affine(block + "norm2", d)
        affine(block + "attn.qkv", 3 * d, d)
        affine(block + "attn.proj", d, d)
        affine(block + "mlp.linear_fc1", inner, d)
        affine(block + "mlp.linear_fc2", d, inner)
    affine("merger.norm", d)
    affine("merger.linear_fc1", merged, merged)
    affine("merger.linear_fc2", cfg["out_hidden_size"], merged)
    return shapes


def _write_metadata(directory, cfg):
    for name, contents in (
        ("manifest", {"format": "qwen4-vision-1", "dtype": "bfloat16", "weight_file": "vision_bf16.safetensors"}),
        ("vision_config", cfg), ("preprocessor_config", {"patch_size": cfg["patch_size"]}),
    ):
        (directory / (name + ".json")).write_text(json.dumps(contents))


def _fixture(directory, prefix=""):
    rng = np.random.default_rng(20261210)
    weights = {}
    for key, shape in _shapes(CONFIG).items():
        values = 0.02 * rng.standard_normal(shape, dtype=np.float32)
        if "norm" in key and key.endswith(".weight"):
            values += 1
        weights[key] = torch.from_numpy(values).to(torch.bfloat16)
    save_file({prefix + k: v for k, v in weights.items()}, directory / "vision_bf16.safetensors")
    _write_metadata(directory, CONFIG)
    pixels = rng.standard_normal((int(GRID.prod(1).sum()), 3 * 2 * 4 * 4), dtype=np.float32)
    return pixels, weights


@contextmanager
def _reference_module():
    # Load the specified source in its real Transformers package so its config,
    # vision grid helpers, attention dispatcher, and forward decorators all run.
    source = os.environ["QWEN4_VISION_REFERENCE"]
    name = "transformers.models.qwen4_moe.modeling_qwen4_moe"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        if previous is None:
            del sys.modules[name]
        else:
            sys.modules[name] = previous


def _oracle(weights, pixels, device):
    with _reference_module() as module:
        config = module.Qwen4MoeVisionConfig(**CONFIG, attn_implementation="sdpa")
        model = module.Qwen4MoeVisionModel(config).eval()
        model.load_state_dict(weights, assign=True)  # Keep the upstream FP32 rotary buffer.
        model.to(device)
        with torch.inference_mode():
            return model(torch.tensor(pixels, device=device), torch.tensor(GRID, device=device)).pooler_output


def _golden():
    raw = np.frombuffer(base64.b64decode(UPSTREAM_BF16), dtype="<u2").copy()
    return torch.from_numpy(raw).view(torch.bfloat16).reshape(-1, CONFIG["out_hidden_size"])


def _weight_sizes(weights):
    groups = {}
    for name, tensor in weights.items():
        group = ".".join(name.split(".")[:2]) if name.startswith("blocks.") else (
            "merger" if name.startswith("merger.") else "patch"
        )
        groups[group] = groups.get(group, 0) + tensor.nbytes
    return sum(groups.values()), max(groups.values())


def _sparse_production_fixture(directory, depth=27):
    # A sparse file has the real tensor sizes and incurs the same allocator
    # cost as the released bundle without downloading or allocating 893 MB.
    cfg = dict(CONFIG, depth=depth, hidden_size=1152, num_heads=16, intermediate_size=4304,
               num_position_embeddings=2304, out_hidden_size=2048, patch_size=16)
    _write_metadata(directory, cfg)
    header, offset = {}, 0
    for key, shape in _shapes(cfg).items():
        end = offset + 2 * math.prod(shape)
        header[key] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with (directory / "vision_bf16.safetensors").open("wb") as file:
        file.write(struct.pack("<Q", len(encoded)))
        file.write(encoded)
        file.truncate(file.tell() + offset)
    return offset


class TestVisionTowers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.pixels, self.params = _fixture(self.directory, prefix="model.visual.")

    def check_lifecycle(self, make_tower, convert, modes, expected, tolerance):
        total, largest = _weight_sizes(self.params)
        outputs = {}
        for requested, resolved in modes:
            with self.subTest(mode=requested, resolved=resolved):
                tower = make_tower(requested)
                resident = resolved == "resident"
                self.assertEqual(tower.weights is not None, resident)
                pinned = tower.weights
                if resident:
                    # Loaded at construction, reused even if the bundle is no longer readable.
                    with patch.object(tower, "_reader", side_effect=AssertionError("reloaded resident weights")):
                        output = convert(tower.encode(self.pixels, GRID))
                else:
                    output = convert(tower.encode(self.pixels, GRID))
                self.assertIs(tower.weights, pinned)
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(output.shape, expected.shape)
                self.assertLess((output.float() - expected.float()).abs().max().item(), tolerance)
                outputs[requested] = output
                stats = tower.vision_stats
                self.assertEqual(stats["resolved_mode"], resolved)
                self.assertEqual(stats["visual_tokens"], len(expected))
                self.assertGreater(stats["encode_ms"], 0)
                self.assertEqual(stats["resident_bytes"], total if resident else 0)
                self.assertEqual(stats["peak_weight_bytes"], largest if resolved == "stream" else total)
                self.assertLess(stats["peak_transient_bytes"], 100_000_000)
                second = convert(tower.encode(self.pixels, GRID))
                self.assertTrue(torch.equal(output, second))
        for mode in ("stream", "offload", "auto"):
            self.assertTrue(torch.equal(outputs[mode], outputs["resident"]), mode)
        return outputs

    def test_torch_modes(self):
        modes = [(mode, mode) for mode in ("resident", "offload", "stream", "cpu")] + [("auto", "offload")]
        outputs = self.check_lifecycle(
            lambda mode: Qwen4VisionCUDA(self.directory, mode=mode, device="cpu"),
            lambda x: x, modes, _golden(), 1e-3,
        )
        self.assertTrue(torch.equal(outputs["cpu"], outputs["resident"]))
        # Repack the same tensors with unprefixed keys and exercise split auto mode.
        _fixture(self.directory)
        split = Qwen4VisionCUDA(self.directory, device="cpu", is_split=True)
        self.assertTrue(torch.equal(split.encode(self.pixels, GRID), outputs["resident"]))
        self.assertEqual(split.vision_stats["resolved_mode"], "stream")

    @unittest.skipUnless(torch.cuda.is_available(), "requires an NVIDIA GPU")
    def test_cuda_modes(self):
        outputs = {}
        for mode in ("resident", "offload", "stream", "cpu"):
            tower = Qwen4VisionCUDA(self.directory, mode=mode)
            embeddings = tower.encode(self.pixels, GRID)
            self.assertEqual(embeddings.device.type, "cuda")
            outputs[mode] = embeddings.cpu()
        for mode in ("offload", "stream"):
            self.assertTrue(torch.equal(outputs[mode], outputs["resident"]))
        self.assertLess((outputs["cpu"].float() - _golden().float()).abs().max().item(), 1e-3)
        if os.environ.get("QWEN4_VISION_REFERENCE"):
            expected = _oracle(self.params, self.pixels, "cuda").float().cpu()
            self.assertLess((outputs["resident"].float() - expected).abs().max().item(), 1e-3)

    def test_mlx_modes(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("requires MLX")
        from runtime_mlx.qwen4.vision import Qwen4VisionMLX

        expected = Qwen4VisionCUDA(self.directory, mode="resident", device="cpu").encode(self.pixels, GRID)

        def as_torch(x):
            self.assertEqual(x.dtype, mx.bfloat16)
            return torch.from_numpy(np.array(x.view(mx.uint16))).view(torch.bfloat16)

        modes = [(m, m) for m in ("resident", "offload", "stream")] + [("auto", "offload"), ("cpu", "stream")]
        outputs = self.check_lifecycle(
            lambda mode: Qwen4VisionMLX(self.directory, mode=mode), as_torch, modes, expected, 2e-2,
        )
        self.assertTrue(torch.equal(outputs["cpu"], outputs["resident"]))
        _fixture(self.directory)
        split = Qwen4VisionMLX(self.directory, is_split=True)
        self.assertTrue(torch.equal(as_torch(split.encode(self.pixels, GRID)), outputs["resident"]))
        self.assertEqual(split.vision_stats["resolved_mode"], "stream")

    def test_auto_cuda_memory_thresholds(self):
        tower = Qwen4VisionCUDA(self.directory, device="cuda")
        with patch("torch.cuda.mem_get_info", side_effect=[(n, 4 << 30) for n in (2 << 30, 1 << 30, 128 << 20)]):
            self.assertEqual([tower._resolve_mode() for _ in range(3)], ["offload", "stream", "cpu"])

    def test_row_and_head_tiles_preserve_frame_attention(self):
        tower = Qwen4VisionCUDA(self.directory, mode="stream", device="cpu")
        with patch.object(tower, "_patch_rows", 8), patch.object(tower, "_heads_per_tile", return_value=2):
            tiled = tower.encode(self.pixels, GRID)
        self.assertLess((tiled.float() - _golden().float()).abs().max().item(), 1e-3)
        if importlib.util.find_spec("mlx"):
            import mlx.core as mx

            from runtime_mlx.qwen4.vision import Qwen4VisionMLX

            tower = Qwen4VisionMLX(self.directory, mode="stream")
            with patch.object(tower, "_patch_rows", 8), patch.object(tower, "_heads_per_tile", return_value=2):
                tiled = np.array(tower.encode(self.pixels, GRID).astype(mx.float32))
            self.assertLess(np.abs(tiled - _golden().float().numpy()).max(), 2e-2)

    def test_host_staged_parity_with_native_and_chunked_keys(self):
        factories = [(lambda mode: Qwen4VisionCUDA(self.directory, mode=mode, device="cpu"), 1e-3)]
        if importlib.util.find_spec("mlx"):
            from runtime_mlx.qwen4.vision import Qwen4VisionMLX
            factories.append((lambda mode: Qwen4VisionMLX(self.directory, mode=mode), 2e-2))
        for factory, tolerance in factories:
            for budget in (1024, 64):
                outputs = []
                for mode in ("resident", "offload", "stream", "cpu", "auto"):
                    tower = factory(mode)
                    with (patch.object(tower, "_device_patch_limit", 0), patch.object(tower, "_patch_rows", 8),
                          patch.object(tower, "_attention_elements", budget)):
                        output = tower.encode(self.pixels, GRID)
                    stats = tower.vision_stats
                    self.assertTrue(stats["host_staged"])
                    self.assertIsNotNone(stats["peak_workspace_bytes"])
                    self.assertEqual(stats["output_bytes"], _golden().nbytes)
                    self.assertEqual(tower.weights is not None, mode == "resident")
                    if isinstance(output, torch.Tensor):
                        output = output.float().numpy()
                    else:
                        import mlx.core as mx
                        output = np.array(output.astype(mx.float32))
                    self.assertLess(np.abs(output - _golden().float().numpy()).max(), tolerance)
                    outputs.append(output)
                for output in outputs[1:]:
                    np.testing.assert_array_equal(output, outputs[0])

    def test_staged_failure_can_retry(self):
        tower = Qwen4VisionCUDA(self.directory, mode="stream", device="cpu")
        with patch.object(tower, "_device_patch_limit", 0):
            with patch.object(tower, "_sdpa", side_effect=ValueError("injected")), self.assertRaises(ValueError):
                tower.encode(self.pixels, GRID)
            self.assertIsNone(tower.weights)
            self.assertEqual(tower.vision_stats["output_bytes"], 0)
            self.assertLess((tower.encode(self.pixels, GRID).float() - _golden().float()).abs().max().item(), 1e-3)

    def test_staged_weights_released_before_output_upload(self):
        for mode in ("stream", "offload"):
            self._check_output_upload(Qwen4VisionCUDA(self.directory, mode=mode, device="cpu"))

    def _check_output_upload(self, tower):
        loaded = []
        output_uploads = []
        original_reader, upload = tower._reader, tower._from_bits

        @contextmanager
        def reader(mode):
            with original_reader(mode) as read:
                def tracked(stage):
                    group = read(stage)
                    loaded.extend(map(weakref.ref, group.values()))
                    return group
                yield tracked

        def check_upload(bits, mode):
            if bits.shape == (10, CONFIG["out_hidden_size"]):
                self.assertEqual(len(loaded), len(self.params))
                self.assertTrue(all(ref() is None for ref in loaded))
                output_uploads.append(bits.nbytes)
            return upload(bits, mode)

        with (patch.object(tower, "_device_patch_limit", 0), patch.object(tower, "_reader", reader),
              patch.object(tower, "_from_bits", check_upload)):
            output = tower.encode(self.pixels, GRID)
        self.assertEqual(output_uploads, [output.nbytes])

    def test_auto_recovers_from_an_allocation_failure(self):
        tower = Qwen4VisionCUDA(self.directory, device="cpu")
        # Exercise the fallback on a CPU machine. Each retry runs the actual
        # reader again, and the final pass computes all layers on the CPU.
        original = tower._reader
        attempted = []

        @contextmanager
        def pressure(mode):
            attempted.append(mode)
            if mode != "cpu":
                raise torch.OutOfMemoryError("injected pressure")
            with original(mode) as read:
                yield read

        with patch.object(tower, "_oom_error", torch.OutOfMemoryError), patch.object(tower, "_reader", pressure):
            actual = tower.encode(self.pixels, GRID)
        self.assertEqual(attempted, ["offload", "stream", "cpu"])
        self.assertEqual(tower.vision_stats["resolved_mode"], "cpu")
        self.assertIsNone(tower.weights)
        self.assertLess((actual.float() - _golden().float()).abs().max().item(), 1e-3)

    def test_stream_lifetime_and_failed_encode(self):
        self._check_stream_lifetime(Qwen4VisionCUDA(self.directory, mode="stream", device="cpu"))
        if importlib.util.find_spec("mlx"):
            from runtime_mlx.qwen4.vision import Qwen4VisionMLX
            self._check_stream_lifetime(Qwen4VisionMLX(self.directory, mode="stream"))

    def _check_stream_lifetime(self, tower):
        original = tower._reader
        loaded = []

        @contextmanager
        def tracked_reader(mode):
            with original(mode) as read:
                def tracked(stage):
                    self.assertTrue(all(ref() is None for ref in loaded))
                    group = read(stage)
                    # MLX arrays do not support Python weak references. Its
                    # allocator is checked separately after the injected failure.
                    if isinstance(next(iter(group.values())), torch.Tensor):
                        loaded.extend(map(weakref.ref, group.values()))
                    return group
                yield tracked

        with patch.object(tower, "_reader", tracked_reader):
            tower.encode(self.pixels, GRID)
            self.assertTrue(all(ref() is None for ref in loaded))
            if not loaded:
                import mlx.core as mx
                baseline = mx.get_active_memory()

            def fail(*args):
                raise ValueError("injected")

            with patch.object(tower, "_block", fail), self.assertRaises(ValueError):
                tower.encode(self.pixels, GRID)
            self.assertIsNone(tower.weights)
            self.assertEqual(tower.vision_stats["visual_tokens"], 0)
            self.assertEqual(tower.vision_stats["resident_bytes"], 0)
            if not loaded:
                self.assertLessEqual(mx.get_active_memory(), baseline)
            self.assertEqual(tower.encode(self.pixels, GRID).shape, (10, 32))

    def test_production_shape_stream_peak(self):
        towers = []
        if importlib.util.find_spec("mlx"):
            from runtime_mlx.qwen4.vision import Qwen4VisionMLX
            towers.append(Qwen4VisionMLX)
        if torch.cuda.is_available():
            towers.append(Qwen4VisionCUDA)
        if not towers:
            self.skipTest("requires a device allocator for the memory check")
        # HIP may lack a flash kernel: the fallback peaks near 152 MB on an RX 9060 XT.
        limit = _backend.pick(100_000_000, 200_000_000)
        self.assertEqual(_sparse_production_fixture(self.directory), 893_142_496)
        for factory in towers:
            tower = factory(self.directory, mode="stream")
            output = tower.encode(np.ones((1024, 1536), dtype=np.float32), np.array([[1, 32, 32]]))
            self.assertEqual(output.shape, (256, 2048))
            stats = tower.vision_stats
            self.assertEqual(stats["peak_weight_bytes"], 61_359_616)
            self.assertGreaterEqual(stats["peak_transient_bytes"], stats["peak_weight_bytes"])
            self.assertLess(stats["peak_transient_bytes"], limit)
            self.assertEqual(stats["resident_bytes"], 0)

        # Two full-width blocks test allocation reuse at both image sizes.
        _sparse_production_fixture(self.directory, depth=2)
        for factory in towers:
            tower = factory(self.directory, mode="stream")
            for side in (80, 128):  # 1280x1280 and 2048x2048 images.
                output = tower.encode(np.zeros((side**2, 1536), np.float32), np.array([[1, side, side]]))
                stats = tower.vision_stats
                self.assertEqual(output.shape, (side**2 // 4, 2048))
                self.assertTrue(stats["host_staged"])
                self.assertEqual(stats["peak_weight_bytes"], 61_359_616)
                self.assertLess(stats["peak_workspace_bytes"], limit)
                self.assertLess(stats["peak_transient_bytes"], limit)
                self.assertEqual(stats["output_bytes"], output.nbytes)
                self.assertIsNone(tower.weights)
                del output

    def test_return_larger_than_workspace_budget(self):
        towers = []
        if importlib.util.find_spec("mlx"):
            from runtime_mlx.qwen4.vision import Qwen4VisionMLX
            towers.append(Qwen4VisionMLX)
        if torch.cuda.is_available():
            towers.append(Qwen4VisionCUDA)
        if not towers:
            self.skipTest("requires a device allocator for the output allocation check")
        # Two maximum-size image grids with the real output width. A four-wide
        # patch encoder and no transformer blocks isolate the final upload.
        cfg = dict(CONFIG, depth=0, hidden_size=4, num_heads=1, intermediate_size=8, patch_size=1,
                   temporal_patch_size=1, in_channels=1, out_hidden_size=2048)
        _write_metadata(self.directory, cfg)
        weights = {k: torch.zeros(shape, dtype=torch.bfloat16) for k, shape in _shapes(cfg).items()}
        save_file(weights, self.directory / "vision_bf16.safetensors")
        grid = np.array([[1, 256, 256], [1, 256, 256]])
        for factory in towers:
            tower = factory(self.directory, mode="stream")
            output = tower.encode(np.zeros((2 * 256**2, 1), np.float32), grid)
            stats = tower.vision_stats
            self.assertEqual(stats["output_bytes"], 134_217_728)
            self.assertEqual(output.nbytes, stats["output_bytes"])
            self.assertLess(stats["peak_workspace_bytes"], 100_000_000)
            self.assertGreaterEqual(stats["peak_transient_bytes"], output.nbytes - 4096)
            self.assertLess(stats["peak_transient_bytes"], output.nbytes + 2**21)
            self.assertIsNone(tower.weights)
            del output

    @unittest.skipUnless(os.environ.get("QWEN4_VISION_REFERENCE"), "set QWEN4_VISION_REFERENCE to the upstream file")
    def test_local_upstream(self):
        expected = _oracle(self.params, self.pixels, "cpu")
        self.assertLess((_golden().float() - expected.float()).abs().max().item(), 1e-3)
        tower = Qwen4VisionCUDA(self.directory, device="cpu")
        for limit, budget in ((2048, 1 << 20), (0, 1024), (0, 64)):
            with patch.object(tower, "_device_patch_limit", limit), patch.object(tower, "_attention_elements", budget):
                actual = tower.encode(self.pixels, GRID)
            self.assertLess((expected.float() - actual.float()).abs().max().item(), 1e-3)
