"""Image preprocessing, geometry, bundle resolution and both public inference transports."""

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from runtime_mlx import cli, server
from runtime_mlx.vision_common import (
    IMAGE_PLACEHOLDER,
    IMAGE_TOKEN_ID,
    QWEN4_VISION_REPO,
    VIDEO_TOKEN_ID,
    VISION_END,
    VISION_START,
    compute_interleaved_mrope_cos_sin,
    compute_mrope_position_ids,
    compute_vision_interp_and_pos,
    expand_image_tokens,
    image_prompt,
    load_image,
    preprocess_images,
    read_vision_bundle,
    resolve_vision_dir,
    smart_resize,
)

PROCESSOR = {"patch_size": 4, "temporal_patch_size": 2, "merge_size": 2,
             "size": {"shortest_edge": 256, "longest_edge": 1024}, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}


def picture(h, w, seed=18):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("h,w", [(32, 32), (33, 75), (83, 21), (5, 6), (11, 200), (12, 20)])
def test_bicubic_patches_against_reference_processor(h, w):
    ref = pytest.importorskip("transformers.models.qwen2_vl.image_processing_pil_qwen2_vl")
    assert smart_resize(h, w, 8, 256, 1024) == ref.smart_resize(h, w, 8, 256, 1024)
    images = [picture(h, w), picture(w, h)]
    oracle = ref.Qwen2VLImageProcessorPil(**PROCESSOR)(images, return_tensors="np")
    pixels, grid = preprocess_images(images, PROCESSOR)
    np.testing.assert_array_equal(grid, oracle.image_grid_thw)
    np.testing.assert_allclose(pixels, oracle.pixel_values, rtol=0, atol=2e-7)
    assert pixels.dtype == np.float32 and grid.dtype == np.int64


def test_fast_torchvision_processor():
    pytest.importorskip("torchvision")
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )
    oracle = Qwen2VLImageProcessor(**PROCESSOR)
    for dims, tolerance in [([(32, 32), (16, 24), (24, 16)], 2e-7),
                            ([(33, 75), (257, 119), (12, 20)], 2 / 255 + 2e-7)]:
        imgs = [picture(h, w) for h, w in dims]
        out = oracle(imgs, return_tensors="np")
        pixels, grid = preprocess_images(imgs, PROCESSOR)
        np.testing.assert_array_equal(grid, out.image_grid_thw)
        # Resized PIL and Torchvision uint8 bicubic pixels can round one intensity level apart.
        np.testing.assert_allclose(pixels, out.pixel_values, rtol=0, atol=tolerance)


def test_resize_rejects_extreme_aspect_ratio():
    with pytest.raises(ValueError, match="aspect ratio"):
        smart_resize(1, 201)
    assert min(smart_resize(1, 200)) > 0


def test_image_helpers_run_without_either_backend_or_transformers():
    program = """
import sys
for name in ("mlx", "torch", "transformers"):
    sys.modules[name] = None
from PIL import Image
from runtime_mlx.vision_common import preprocess_images, compute_mrope_position_ids
pixels, grid = preprocess_images([Image.new("RGB", (256, 256))], {})
assert pixels.shape == (256, 1536) and grid.tolist() == [[1, 16, 16]]
positions, delta = compute_mrope_position_ids([248056] * 64, grid)
assert positions.shape == (3, 64) and delta == -56
"""
    subprocess.run([sys.executable, "-c", program], check=True, cwd=Path(__file__).resolve().parents[1])


def test_interpolation_positions_and_independent_attention_frames():
    torch = pytest.importorskip("torch")
    utils = pytest.importorskip("transformers.vision_utils")
    grids = np.array([[1, 4, 4], [2, 6, 14], [1, 14, 6]], dtype=np.int64)
    t = torch.from_numpy(grids)
    idx, mix, xy, boundaries = compute_vision_interp_and_pos(grids, 48, 2)
    ref_idx, ref_mix = utils.get_vision_interpolation_indices_and_weights(
        t, 48, mode="bilinear", align_corners=True, spatial_merge_size=2)
    np.testing.assert_array_equal(idx, ref_idx.numpy())
    np.testing.assert_array_equal(mix, ref_mix.numpy())
    np.testing.assert_array_equal(xy, utils.get_vision_position_ids(t, 2).numpy())
    np.testing.assert_array_equal(boundaries, utils.get_vision_cu_seqlens(t).numpy())


def multimodal_example():
    grids = [[1, 2, 6], [1, 4, 4]]
    marker = [VISION_START, IMAGE_TOKEN_ID, VISION_END]
    ids = expand_image_tokens([19, *marker, 20, *marker, 21], grids)
    return ids, grids


def test_mixed_text_image_video_positions_and_token_expansion():
    ids, grids = multimodal_example()
    assert ids == [19, VISION_START, *[IMAGE_TOKEN_ID] * 3, VISION_END, 20,
                   VISION_START, *[IMAGE_TOKEN_ID] * 4, VISION_END, 21]
    pos, delta = compute_mrope_position_ids(ids, grids)
    np.testing.assert_array_equal(pos, [
        [0, 1, 2, 2, 2, 5, 6, 7, 8, 8, 8, 8, 10, 11],
        [0, 1, 2, 2, 2, 5, 6, 7, 8, 8, 9, 9, 10, 11],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 9, 10, 11],
    ])
    assert delta == -2
    frames = [VISION_START, *[VIDEO_TOKEN_ID] * 4, VISION_END]
    vpos, vdelta = compute_mrope_position_ids([*ids, *frames, 95, *frames], grids, [[2, 4, 4]])
    assert vdelta == delta - 4
    np.testing.assert_array_equal(vpos[:, len(ids) + 1:len(ids) + 5], [[13]*4, [13,13,14,14], [13,14,13,14]])
    text, zero = compute_mrope_position_ids([10, 20, 30])
    np.testing.assert_array_equal(text, [[0, 1, 2]] * 3)
    assert zero == 0
    assert image_prompt("look", 2) == (IMAGE_PLACEHOLDER + "\n") * 2 + "look"
    assert image_prompt(f"before{IMAGE_PLACEHOLDER}after", 1) == f"before{IMAGE_PLACEHOLDER}after"
    assert image_prompt("here<|image_pad|>there", 1) == f"here{IMAGE_PLACEHOLDER}there"
    assert image_prompt("<|vision_start|><|image_pad|>", 1) == IMAGE_PLACEHOLDER
    with pytest.raises(ValueError, match="placeholder"):
        expand_image_tokens([*ids, IMAGE_TOKEN_ID], grids)
    with pytest.raises(ValueError, match="run length"):
        compute_mrope_position_ids([IMAGE_TOKEN_ID], grids)


def test_interleaved_rotary_frequencies():
    torch = pytest.importorskip("torch")
    ids, grids = multimodal_example()
    pos, _ = compute_mrope_position_ids(ids, grids)
    inv = 1 / 10000000 ** (torch.arange(0, 64, 2).float() / 64)
    freq = torch.from_numpy(pos).float()[:, :, None] * inv
    cos, sin = compute_interleaved_mrope_cos_sin(pos, inv.numpy())
    for trig, actual in [(torch.cos, cos), (torch.sin, sin)]:
        axes = trig(freq)
        expected = axes[0].clone()
        expected[:, 1:33:3] = axes[1, :, 1:33:3]
        expected[:, 2:30:3] = axes[2, :, 2:30:3]
        np.testing.assert_allclose(actual, expected.repeat(1, 2).unsqueeze(0).numpy(), rtol=0, atol=1e-7)


@pytest.mark.skipif(not os.getenv("QWEN4_VISION_REFERENCE"), reason="provide the reference modeling_qwen4_moe.py")
def test_local_get_rope_index():
    from types import MethodType, SimpleNamespace

    import torch
    from test_qwen4_vision_towers import _reference_module

    ids, grids = multimodal_example()
    frames = [VISION_START, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, VISION_END]
    cases = [(ids, grids, None), ([4, 10, 20], None, None), ([*ids, *frames, 88, *frames], grids, [[2, 2, 4]])]
    with _reference_module() as upstream:
        ref = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
        ref.get_vision_position_ids = MethodType(upstream.Qwen4MoeModel.get_vision_position_ids, ref)
        rope = upstream.Qwen4MoeTextRotaryEmbedding(upstream.Qwen4MoeTextConfig(
            head_dim=256, rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                                           "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}))
        for seq, images, videos in cases:
            tid = torch.tensor([seq])
            types = (tid == IMAGE_TOKEN_ID).int() + 2 * (tid == VIDEO_TOKEN_ID).int()
            expected, delta = upstream.Qwen4MoeModel.get_rope_index(
                ref, tid, types, None if images is None else torch.tensor(images),
                None if videos is None else torch.tensor(videos))
            pos, actual = compute_mrope_position_ids(seq, images, videos)
            np.testing.assert_array_equal(pos, expected[:, 0].numpy())
            assert actual == delta.item()
            phases = compute_interleaved_mrope_cos_sin(pos, rope.inv_freq)
            for value, reference in zip(phases, rope(torch.empty(1), expected)):
                np.testing.assert_allclose(value, reference.numpy(), atol=1e-7, rtol=0)


def test_sources_and_bounded_download(tmp_path, monkeypatch):
    from runtime_mlx import vision_common

    img = picture(9, 16).convert("L")
    raw = png_bytes(img)
    path = tmp_path / "gray.png"
    path.write_bytes(raw)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as http, ThreadPoolExecutor(1) as pool:
        url = f"http://127.0.0.1:{http.server_port}/image"
        for source in [path, img, "data:image/png;base64," + base64.b64encode(raw).decode(), url]:
            if source == url:
                served = pool.submit(http.handle_request)
            np.testing.assert_array_equal(load_image(source), img.convert("RGB"))
        served.result(timeout=3)
        monkeypatch.setattr(vision_common, "MAX_IMAGE_BYTES", len(raw) - 1)
        served = pool.submit(http.handle_request)
        with pytest.raises(ValueError, match="byte limit"):
            load_image(url)
        served.result(timeout=3)
        with pytest.raises(ValueError, match="public"):
            load_image(url, public_only=True)
    with pytest.raises(ValueError, match="base64"):
        load_image("data:image/png;base64,!")


@pytest.fixture(scope="module")
def companion(tmp_path_factory):
    from test_qwen4_vision_towers import CONFIG, _fixture
    root = tmp_path_factory.mktemp("vision-bundle")
    with patch.dict(CONFIG, out_hidden_size=64):
        _fixture(root, prefix="model.visual.")
    config = json.loads((root / "vision_config.json").read_text())
    config.update(image_token_id=201, vision_start_token_id=202, vision_end_token_id=203, video_token_id=204)
    (root / "vision_config.json").write_text(json.dumps(config))
    (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))
    return root


def test_bundle_resolution_hashes_and_info(companion, tmp_path, monkeypatch, capsys):
    from shutil import copytree

    from runtime_cuda import cli as cuda_cli
    bundle = copytree(companion, tmp_path / "vision")
    weights = bundle / "vision_bf16.safetensors"
    meta = json.loads((bundle / "manifest.json").read_text())
    meta["sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    (bundle / "manifest.json").write_text(json.dumps(meta))
    calls = []

    def download(repo_id, **kwargs):
        calls.append(repo_id)
        return str(bundle)
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    assert resolve_vision_dir(weights) == bundle
    assert resolve_vision_dir("auto") == bundle
    assert resolve_vision_dir("auto", manifest={"vision_repo": "example/custom"}) == bundle
    assert resolve_vision_dir("example/vision") == bundle
    assert calls == [QWEN4_VISION_REPO, "example/custom", "example/vision"]
    for entry in cli.main, cuda_cli.main:
        for arg in (bundle, weights):
            assert entry(["info", str(arg)]) == 0
            assert json.loads(capsys.readouterr().out)["format"] == "qwen4-vision-1"
    with weights.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_vision_dir(bundle)
    with patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")), pytest.raises(ValueError, match="--vision"):
        resolve_vision_dir("auto")


def test_combined_bundle_preserves_vision_theta_and_checks_metadata(companion, tmp_path):
    from shutil import copytree
    directory = copytree(companion, tmp_path / "combined")
    cfg_path = directory / "vision_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg_path.write_text(json.dumps({"vision_config": cfg, "rope_theta": 10000000, "image_token_id": 45}))
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"] = {cfg_path.name: {"sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest()}}
    manifest_path.write_text(json.dumps(manifest))
    _, visual, _, _ = read_vision_bundle(directory)
    assert visual["image_token_id"] == 45 and visual.get("rope_theta", 10000) == 10000
    cfg_path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_vision_dir(directory)


@pytest.fixture(scope="module")
def text_pack(tmp_path_factory, companion):
    import torch
    from test_qwen4_runtime import _make_mini_qwen4_fixture
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _, split, _ = _make_mini_qwen4_fixture(tmp_path_factory.mktemp("text-bundle"))
        vocab = [str(i) for i in range(256)]
        special = ["<|image_pad|>", "<|vision_start|>", "<|vision_end|>", "<|video_pad|>"]
        vocab[201:205] = special
        tokenizer = Tokenizer(models.WordLevel({token: i for i, token in enumerate(vocab)}, unk_token="0"))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer.add_special_tokens(special)
        tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0", eos_token="248")
        tok.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"
        tok.save_pretrained(split)
        manifest = json.loads((split / "manifest.json").read_text())
        manifest["vision_repo"] = str(companion)
        (split / "manifest.json").write_text(json.dumps(manifest))
        yield split
    finally:
        torch.set_num_threads(old_threads)


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_generate_cli_two_images(text_pack, companion, device, tmp_path, capsys):
    from runtime_cuda import cli as cuda_cli
    if device == "mlx":
        pytest.importorskip("mlx.core")
    path = tmp_path / "image.png"
    picture(16, 24).save(path)
    entry = cli.main if device == "mlx" else cuda_cli.main
    assert entry(["generate", str(text_pack), "--raw", "-p", "41", "--image", str(path), "--image", str(path),
                  "--vision", str(companion), "--vision-mode", "stream", "--max-tokens", "1", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["prompt_tokens"] == 17
    assert result["vision_stats"]["visual_tokens"] == 12


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_public_api_auto_resolution(text_pack, device):
    img = picture(16, 24)
    if device == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx import Runtime
        with patch("runtime_mlx.vision_common.resolve_vision_dir", side_effect=AssertionError("text requested vision")):
            rt = Runtime.load(text_pack)
            assert rt.generate("41", max_tokens=1).prompt_tokens == 1
            assert rt.vision_stats["resident_bytes"] == 0
        result = rt.generate("41", images=[img], max_tokens=2)
        assert result.prompt_tokens == 9
        stats = rt.vision_stats
    else:
        from runtime_cuda import open_model, prepare_multimodal_inputs, stream_tokens
        with open_model(text_pack) as (model, tokenizer):
            with patch("runtime_mlx.vision_common.resolve_vision_dir", side_effect=AssertionError("text requested vision")):
                assert len(list(stream_tokens(model, [41], max_tokens=1))) == 1
                assert model.vision.directory is None and model.vision_stats["resident_bytes"] == 0
            ids = tokenizer.encode(IMAGE_PLACEHOLDER + " 41")
            inputs = prepare_multimodal_inputs(model, np.array([ids]), [img])
            assert model.target.forward(**inputs).shape == (1, 9, 256)
            stats_out = {}
            assert len(list(stream_tokens(model, ids, images=[img], max_tokens=2, stats_out=stats_out))) >= 1
            assert stats_out["prompt_tokens"] == 9
            stats = model.vision_stats
    assert stats["resolved_mode"] == "stream" and stats["visual_tokens"] == 6 and stats["resident_bytes"] == 0


def test_text_only_fallback():
    msgs = [{"role": "user", "content": [{"type": "image", "source": {"type": "base64"}}]}]
    assert server.normalize_messages(server.anthropic_to_openai({"messages": msgs})["messages"])[0]["content"] == (
        "[image omitted: this server is text-only]")


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_both_http_protocols(text_pack, companion, device, monkeypatch, tmp_path):
    from runtime_cuda import server as cuda_server
    if device == "mlx":
        pytest.importorskip("mlx.core")
    img64 = base64.b64encode(png_bytes(picture(16, 24))).decode()
    text = {"type": "text", "text": "41 "}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img64}}
    local = tmp_path / "input.png"
    local.write_bytes(base64.b64decode(img64))
    local_image = {"type": "image_url", "image_url": {"url": str(local)}}
    anthropic = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img64}}
    cases = [("/v1/chat/completions", [text, local_image, text, image, text], 19),
             ("/v1/messages", [text, anthropic, text], 10)]

    def post(port, endpoint, content):
        conn = HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            body = {"messages": [{"role": "user", "content": content}], "max_tokens": 1}
            conn.request("POST", endpoint, json.dumps(body), {"Content-Type": "application/json"})
            res = conn.getresponse()
            return res.status, json.loads(res.read())
        finally:
            conn.close()

    def serve_requests(http):
        with ThreadPoolExecutor(1) as pool:
            for path, content, expected in cases:
                request = pool.submit(post, http.server_port, path, content)
                http.handle_request()
                status, result = request.result(timeout=30)
                assert status == 200, result
                key = "input_tokens" if path.endswith("messages") else "prompt_tokens"
                assert result["usage"][key] == expected
            bad = pool.submit(post, http.server_port, "/v1/chat/completions", [{"type": "image_url", "image_url": {}}])
            http.handle_request()
            assert bad.result(timeout=5)[0] == 400
            large = pool.submit(post, http.server_port, "/v1/chat/completions", [local_image] * 8)
            http.handle_request()
            status, body = large.result(timeout=5)
            assert status == 400 and body["error"]["type"] == "exceed_context_size_error"

    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    monkeypatch.setattr(server.BoundedHTTPServer, "serve_forever", serve_requests)
    entry = server.main if device == "mlx" else cuda_server.main
    assert entry([str(text_pack), "--host", "127.0.0.1", "--port", "0", "--context", "64", "--max-tokens", "1",
                  "--vision", str(companion), "--vision-mode", "offload", "--no-warmup", "--max-batch", "1"]) == 0
