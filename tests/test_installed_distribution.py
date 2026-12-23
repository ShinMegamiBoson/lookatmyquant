"""Exercise the public examples outside the source tree, with no model downloads."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_install_from_wheel(tmp_path):
    # Use the same build backend as pip, in scratch space so stale build products
    # and editable installs cannot supply a file missing from the distribution.
    pytest.importorskip("setuptools", minversion="70.1")
    source = tmp_path / "source"
    source.mkdir()
    for name in ("runtime_mlx", "runtime_cuda", "opgraph", "deepseek_v41"):
        shutil.copytree(
            ROOT / name, source / name,
            ignore=shutil.ignore_patterns("__pycache__", "ref", ".pytest_cache"),
        )
    for path in [*ROOT.glob("*.py"), ROOT / "pyproject.toml", ROOT / "README.md", ROOT / "LICENSE"]:
        shutil.copy2(path, source / path.name)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run(
        [sys.executable, "-I", "-c", "from setuptools.build_meta import build_wheel; build_wheel('dist')"],
        cwd=source, env=env, check=True, stdout=subprocess.DEVNULL,
    )
    (wheel,) = (source / "dist").glob("*.whl")
    installed = tmp_path / "installed"
    with zipfile.ZipFile(wheel) as archive:
        files = set(archive.namelist())
        for name in (
            "accuracy_quant.py",
            "runtime_mlx/decode_automata/__init__.py",
            "runtime_cuda/automaton_cuda.py",
            "runtime_mlx/automaton_mlx.py",
            "runtime_cuda/qwen4/_unified_lru.c",
            "runtime_mlx/inkling/stacked/_metal4_stacked.mm",
            "runtime_mlx/qwen4/_metal4_qwen4.mm",
            "runtime_mlx/mistral5/_metal4_mistral5.mm",
            "runtime_mlx/strategies/tree_gdn_dfs_q35.py",
            "runtime_cuda/turbo4/deltanet_dfs_tree.py",
            "deepseek_v41/bundle.py",
            "runtime_mlx/deepseek_v41/runtime.py",
            "runtime_cuda/deepseek_v41/runtime.py",
        ):
            assert name in files, f"missing wheel entry: {name}"
        archive.extractall(installed)
    subprocess.run(
        [sys.executable, "-I", "-c", """
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import accuracy_quant
import runtime_mlx.cli as cli
from runtime_mlx.decode_automata import resolve_automaton_profile
from runtime_mlx.bounded_kv_config import parse_bounded_kv_config
assert Path(accuracy_quant.__file__).parent == Path.cwd()
assert Path(cli.__file__).parents[1] == Path.cwd()
assert callable(accuracy_quant.allocate_accuracy_first)
assert parse_bounded_kv_config("bounded_recall_pq_8k").readout_window == 8192
parser = cli.build_parser()
for name in ("auto", "qwen35_4b_v5_adaptive"):
    args = parser.parse_args(["generate", "pack", "--thinking", "--automaton-profile", name, "-p", "Hello"])
    assert resolve_automaton_profile(args.automaton_profile, model_family="qwen35")
"""],
        cwd=installed, env=env, check=True,
    )
