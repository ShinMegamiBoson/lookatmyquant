"""Verify vision companion selection, integrity and the public CLI entry points."""
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from fnmatch import fnmatch
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from runtime_mlx.vision_common import (
    VISION_VARIANTS, _normalize_vision_variant, read_vision_bundle, resolve_vision_dir,
)


def _write_bundle(path, tier):
    path.mkdir(parents=True, exist_ok=True)
    (path / "vision_config.json").write_text("{}")
    (path / "preprocessor_config.json").write_text("{}")
    manifest = {"format": "qwen4-vision-1", "weight_file": "vision_bf16.safetensors"}
    if tier == "bf16":
        header = b'{"model.visual.pos_embed.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}'
        header += b" " * (-len(header) % 8)
        (path / manifest["weight_file"]).write_bytes(len(header).to_bytes(8, "little") + header + bytes(8))
    else:
        key = "model.visual.blocks.0.attn.qkv"
        desc = {"shape": [2, 16], "fmt": "lm8", "bits": 8, "block_size": 16, "in_seed": 1, "lut_key": "table"}
        (path / "vision_meta.json").write_text(json.dumps({"format": "qwen4-vision-packed-1", "linears": {key: desc}}))
        save_file({key + ".codes": np.arange(32, dtype=np.uint8).reshape(2, 16),
                   key + ".scales": np.ones(2, np.float16), key + ".in_sign_bits": np.array([43, 191], np.uint8)},
                  path / "vision_packed.safetensors")
        save_file({"table": np.linspace(-1, 1, 256, dtype=np.float16)}, path / "luts.safetensors")
        manifest.update(quantized=True, variant=tier, avg_bpw=3.98, weight_file="vision_packed.safetensors",
                        luts_file="luts.safetensors", meta_file="vision_meta.json")
    files = {f.name: {"bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
             for f in path.iterdir()}
    manifest.update(files=files, sha256=files[manifest["weight_file"]]["sha256"],
                    weight_bytes=sum(info["bytes"] for name, info in files.items() if name.endswith(".safetensors")))
    (path / "manifest.json").write_text(json.dumps(manifest))
    return manifest


class VisionVariantTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name).resolve()
        self.remote, self.snapshot = self.directory / "remote", self.directory / "snapshot"
        self.requests = []
        self.repo = "example/vision"
        self.target = self.directory / "text"
        self.target.mkdir()
        (self.target / "manifest.json").write_text(json.dumps({
            "format": "qwen4-packed-1", "vision_repo": self.repo, "vision_variant": "4.0bpw",
        }))

    def snapshot_download(self, repo_id, *, allow_patterns, **kwargs):
        self.requests.append((repo_id, tuple(allow_patterns), kwargs.get("local_files_only", False)))
        for src in self.remote.rglob("*"):
            relative = src.relative_to(self.remote).as_posix()
            if src.is_file() and any(fnmatch(relative, pattern) for pattern in allow_patterns):
                dst = self.snapshot / relative
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        return str(self.snapshot)

    def test_selects_only_the_requested_variant(self):
        for tier in VISION_VARIANTS:
            _write_bundle(self.remote / tier, tier)
        for value, tier in ((None, "4.0bpw"), ("auto", "4.0bpw"), ("2.5BPW", "2.5bpw"), ("2.5", "2.5bpw"),
                            ("4", "4.0bpw"), ("4.0", "4.0bpw"), ("5.5bpw", "5.5bpw"), ("5.5", "5.5bpw"),
                            ("BF16", "bf16"), (self.repo, "4.0bpw"), ("other/repo:5.5bpw", "5.5bpw")):
            with self.subTest(value=value), patch("huggingface_hub.snapshot_download", self.snapshot_download):
                self.requests.clear()
                repo = "other/repo" if value == "other/repo:5.5bpw" else self.repo
                self.assertEqual(resolve_vision_dir(value, self.target), self.snapshot / tier)
                self.assertEqual(self.requests, [(repo, (f"{tier}/*.json", f"{tier}/*.safetensors"), False)])
                self.assertEqual([p.name for p in self.snapshot.iterdir()], [tier])
                shutil.rmtree(self.snapshot)
        self.assertIsNone(_normalize_vision_variant("some/path"))
        with self.assertRaisesRegex(ValueError, "variant"):
            resolve_vision_dir("example/vision:unknown")

    def test_root_probe_preserves_flat_bundles_and_defaults_multi_variant_hub_to_four(self):
        for tier in VISION_VARIANTS:
            _write_bundle(self.remote / tier, tier)
        with patch("huggingface_hub.snapshot_download", self.snapshot_download):
            self.assertEqual(resolve_vision_dir(self.repo), self.snapshot / "4.0bpw")
            self.assertEqual([r[1] for r in self.requests],
                             [("manifest.json",), ("4.0bpw/*.json", "4.0bpw/*.safetensors")])
            shutil.rmtree(self.snapshot)
            # A flat bundle at the same root wins even if other variants are published below it.
            legacy = self.directory / "legacy"
            _write_bundle(legacy, "bf16")
            shutil.copytree(legacy, self.remote, dirs_exist_ok=True)
            self.requests.clear()
            self.assertEqual(resolve_vision_dir(self.repo), self.snapshot)
        self.assertEqual(self.requests[0][1], ("manifest.json",))
        self.assertTrue((self.snapshot / "vision_bf16.safetensors").is_file())
        self.assertFalse(any(f.is_dir() for f in self.snapshot.iterdir()))

    def test_offline_fallback_only_requires_the_requested_cached_tier(self):
        from huggingface_hub import snapshot_download

        tier = "5.5bpw"
        hub = self.directory / "hub"
        repo_cache = hub / "models--example--vision"
        commit = "1" * 40
        (repo_cache / "refs").mkdir(parents=True)
        (repo_cache / "refs/main").write_text(commit)
        bundle = repo_cache / "snapshots" / commit / tier
        _write_bundle(bundle, tier)
        patterns = [f"{tier}/*.json", f"{tier}/*.safetensors"]

        def partial_cache(repo_id, *, allow_patterns, local_files_only=False, **kwargs):
            self.assertEqual((repo_id, allow_patterns), (self.repo, patterns))
            if not local_files_only:
                raise ConnectionError("Hub is offline")
            return snapshot_download(repo_id, cache_dir=hub, allow_patterns=allow_patterns, local_files_only=True)
        with patch("huggingface_hub.snapshot_download", side_effect=partial_cache) as download:
            self.assertEqual(resolve_vision_dir(tier, self.target), bundle)
        self.assertEqual(download.call_count, 2)

    def test_local_bundles_parents_and_file_paths(self):
        for tier in VISION_VARIANTS:
            _write_bundle(self.remote / tier, tier)
        with patch("huggingface_hub.snapshot_download", side_effect=AssertionError("local access contacted Hub")):
            self.assertEqual(resolve_vision_dir(self.remote, self.target), self.remote / "4.0bpw")
            self.assertEqual(resolve_vision_dir(self.remote), self.remote / "bf16")
            self.assertEqual(resolve_vision_dir(self.remote / "2.5bpw", self.target), self.remote / "2.5bpw")
            self.assertEqual(resolve_vision_dir(self.remote / "5.5bpw/vision_packed.safetensors"),
                             self.remote / "5.5bpw")
            self.assertEqual(resolve_vision_dir("5.5", manifest={"vision_repo": str(self.remote)}),
                             self.remote / "5.5bpw")
            with self.assertRaisesRegex(ValueError, "weight_file"):
                resolve_vision_dir(self.remote / "5.5bpw/luts.safetensors")

    def test_tampering_fails_before_weight_loading(self):
        for filename in ("vision_packed.safetensors", "luts.safetensors", "vision_meta.json"):
            with self.subTest(filename=filename):
                path = self.directory / filename.split(".")[0]
                _write_bundle(path, "4.0bpw")
                file = path / filename
                data = bytearray(file.read_bytes())
                data[-1] ^= 1
                file.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    read_vision_bundle(path)
        path = self.directory / "bad-manifest"
        manifest = _write_bundle(path, "4.0bpw")
        manifest["sha256"] = "0" * 64
        (path / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_vision_bundle(path)

    def test_invalid_rotation_and_meta_format(self):
        for field in ("format", "block_size", "shape", "lut_key"):
            with self.subTest(field=field):
                path = self.directory / field
                manifest = _write_bundle(path, "4.0bpw")
                meta_file = path / manifest["meta_file"]
                meta = json.loads(meta_file.read_bytes())
                if field == "format":
                    meta[field] = "unknown"
                else:
                    next(iter(meta["linears"].values()))[field] = {
                        "block_size": 8, "shape": [2, 15], "lut_key": "missing",
                    }[field]
                data = json.dumps(meta).encode()
                meta_file.write_bytes(data)
                manifest["files"][meta_file.name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                (path / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    read_vision_bundle(path)

    def test_both_clis_describe_and_inspect_vision_tiers(self):
        from runtime_cuda import cli as cuda_cli
        from runtime_mlx import cli as mlx_cli
        manifest = _write_bundle(self.remote / "4.0bpw", "4.0bpw")
        for cli in (cuda_cli, mlx_cli):
            for command in ("generate", "serve"):
                with redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit) as usage:
                    cli.main([command, "--help"])
                self.assertEqual(usage.exception.code, 0)
                for tier in VISION_VARIANTS:
                    self.assertIn(tier, stdout.getvalue())
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(cli.main(["info", str(self.target)]), 0)
            info = json.loads(stdout.getvalue())
            self.assertEqual((info["vision_repo"], info["vision_variant"]), (self.repo, "4.0bpw"))
            with (patch("huggingface_hub.snapshot_download", self.snapshot_download),
                  redirect_stdout(io.StringIO()) as stdout):
                self.assertEqual(cli.main(["info", self.repo + ":4"]), 0)
            info = json.loads(stdout.getvalue())
            for key in ("variant", "avg_bpw", "weight_bytes"):
                self.assertEqual(info[key], manifest[key])
            self.assertEqual(self.requests[-1][1], ("4.0bpw/manifest.json",))
            self.assertFalse(any(self.snapshot.rglob("*.safetensors")))
            with (patch("huggingface_hub.snapshot_download", self.snapshot_download),
                  redirect_stdout(io.StringIO()) as stdout):
                self.assertEqual(cli.main(["info", self.repo]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["variant"], "4.0bpw")
            self.assertFalse(any(self.snapshot.rglob("*.safetensors")))
        stats = {"variant": "4.0bpw", "avg_bpw": 3.98, "resolved_mode": "stream", "visual_tokens": 1, "encode_ms": 8}
        last = SimpleNamespace(prompt_tokens=1, prompt_tps=1, generation_tokens=1, generation_tps=1,
                               tokens_per_check=None, finish_reason=None, stats={"vision_stats": stats})
        self.assertIn("4.0bpw (3.98 bits/weight)", mlx_cli._format_stats(last))
