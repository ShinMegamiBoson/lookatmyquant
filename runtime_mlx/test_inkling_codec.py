"""Unit tests for Inkling Latin codec, empirical 32K shortlist, chain_L31 suffix copy, and DynBeam topologies."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from runtime_mlx.cli import build_parser, _validate_generate
from runtime_mlx.inkling_codec import (
    CODEC_NAMES,
    DYNBEAM_TOPOLOGIES,
    build_latin_codec_mask,
    choose_dynbeam_topology,
    resolve_codec,
)


class _DummyTokenizer:
    all_special_ids = [1, 200006]

    def __init__(self, table: dict[int, str]):
        self._table = table

    def decode(self, ids, skip_special_tokens=False):
        return self._table.get(int(ids[0]), "")


class TestInklingCodecAndTurbo(unittest.TestCase):
    def test_codec_resolution_and_latin_mask(self):
        self.assertEqual(CODEC_NAMES, ("full", "latin"))
        self.assertEqual(resolve_codec(None), "full")
        self.assertEqual(resolve_codec("FULL"), "full")
        self.assertEqual(resolve_codec("latin"), "latin")
        with self.assertRaises(ValueError):
            resolve_codec("invalid")

        tok = _DummyTokenizer({
            1: "特殊",
            10: "hello",
            11: "café",
            12: "→ ∑ ±",
            13: "日本語",
            14: "привет",
            15: "🚀",
            16: "\ufffd",
            200010: "中文特殊",
        })
        order_ids = [1, 10, 11, 12, 13, 14, 15, 16, 200010]
        mask = build_latin_codec_mask(tok, order_ids)
        self.assertEqual(mask, [True, True, True, True, False, False, False, False, True])

    def test_dynbeam_topologies_and_selector(self):
        self.assertEqual(choose_dynbeam_topology(0.40), "dyn6")
        self.assertEqual(choose_dynbeam_topology(0.62), "dyn8_bal")
        self.assertEqual(choose_dynbeam_topology(0.75), "dyn8_deep")
        self.assertEqual(choose_dynbeam_topology(0.84, max_T=16), "dyn12")
        self.assertEqual(choose_dynbeam_topology(0.84, max_T=8), "dyn8_lin")
        self.assertEqual(choose_dynbeam_topology(0.95, max_T=16), "dyn16")
        self.assertEqual(choose_dynbeam_topology(0.95, max_T=12), "dyn12")

        for name, parents in DYNBEAM_TOPOLOGIES.items():
            self.assertEqual(parents[0], -1, name)
            self.assertGreaterEqual(len(parents), 6, name)
            self.assertLessEqual(len(parents), 16, name)
            depths = [0] * len(parents)
            for i in range(1, len(parents)):
                p = parents[i]
                self.assertGreaterEqual(p, 0, name)
                self.assertLess(p, i, name)
                depths[i] = depths[p] + 1
            self.assertLessEqual(max(depths), 7, name)

    def test_make_tree_spec_supports_16_nodes(self):
        try:
            from runtime_mlx.inkling.fast_kernels import make_tree_spec
        except ImportError:
            self.skipTest("mlx not installed")
        for name, parents in DYNBEAM_TOPOLOGIES.items():
            spec = make_tree_spec(parents)
            self.assertEqual(spec["T"], len(parents), name)
            self.assertEqual(len(spec["depth"]), len(parents), name)

    def test_ngram_chain_l31_escalation_and_strict_gate(self):
        try:
            from runtime_mlx.inkling.generate import NgramDraftIndex
        except ImportError:
            self.skipTest("mlx not installed")

        # 60-token unique repeating span so cursor/suffix hits have >= 31 continuation tokens
        span = list(range(100, 160))
        idx = NgramDraftIndex(span + span[:5])
        anchor = span[4]

        # Round 1: consec_hits == 0 -> capped at 8 tokens
        d1 = idx.propose(anchor, max_draft=32, min_cont=5, min_n=5, adaptive_wide=True)
        self.assertIsNotNone(d1)
        self.assertEqual(len(d1), 8)
        idx.observe(d1[1:] + [span[12]], k_match=7, block_size=8, was_ngram=True)
        self.assertEqual(idx.consec_hits, 1)

        # Round 2: consec_hits == 1 -> escalates to 16 tokens
        d2 = idx.propose(span[12], max_draft=32, min_cont=5, min_n=5, adaptive_wide=True)
        self.assertIsNotNone(d2)
        self.assertEqual(len(d2), 16)

        # Mid-block mismatch on T=16 (k_match=9 < 16 - 3 = 13) resets streak instead of escalating to 32
        idx.observe(d2[1:10] + [999], k_match=9, block_size=16, was_ngram=True)
        self.assertEqual(idx.consec_hits, 0)

        # Two clean hits escalate 8 -> 16 -> 32
        idx2 = NgramDraftIndex(span + span[:5])
        p1 = idx2.propose(span[4], max_draft=32, min_cont=5, min_n=5, adaptive_wide=True)
        self.assertEqual(len(p1), 8)
        idx2.observe(p1[1:] + [span[12]], k_match=7, block_size=8, was_ngram=True)
        p2 = idx2.propose(span[12], max_draft=32, min_cont=5, min_n=5, adaptive_wide=True)
        self.assertEqual(len(p2), 16)
        idx2.observe(p2[1:] + [span[28]], k_match=15, block_size=16, was_ngram=True)
        self.assertEqual(idx2.consec_hits, 2)
        p3 = idx2.propose(span[28], max_draft=32, min_cont=5, min_n=5, adaptive_wide=True)
        self.assertIsNotNone(p3)
        self.assertEqual(len(p3), 32)

    def test_cli_codec_flag_mlx_and_cuda(self):
        parser = build_parser()
        for argv in (
            ["generate", "m", "-p", "hi", "--codec", "latin"],
            ["generate", "m", "-p", "hi", "--device", "cuda", "--codec", "latin"],
            ["chat", "m", "--codec", "latin"],
            ["serve", "m", "--codec", "latin"],
            ["serve", "m", "--device", "cuda", "--codec", "latin"],
        ):
            args = parser.parse_args(argv)
            self.assertEqual(args.codec, "latin")
            if args.command == "generate":
                _validate_generate(args, parser)

    def test_codec_module_importable_without_mlx(self):
        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
            "from runtime_mlx.inkling_codec import resolve_codec, build_latin_codec_mask, DYNBEAM_TOPOLOGIES; "
            "assert resolve_codec('latin') == 'latin' and 'dyn16' in DYNBEAM_TOPOLOGIES"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
