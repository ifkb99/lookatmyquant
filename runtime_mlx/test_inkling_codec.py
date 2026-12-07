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
    SuffixCopyIndex,
    build_latin_codec_mask,
    choose_dynbeam_topology,
    m5_verify_ms_for_ctx,
    resolve_codec,
    select_optimal_eagle2_subtree,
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

    def test_eagle2_subtree_selector_and_suffix_copy_index(self):
        v_short = m5_verify_ms_for_ctx(40, max_T=16)
        v_long = m5_verify_ms_for_ctx(1000, max_T=16)
        self.assertEqual(len(v_short), 16)
        self.assertGreater(v_long[16], v_short[16])

        # Low-confidence step 1 skips to serial (T=1)
        toks_lo, pars_lo = select_optimal_eagle2_subtree(
            99, [10, 11, 12], [0, 1, 0], [0.05, 0.01, 0.04], verify_ms=v_short, max_T=16, allow_serial=True
        )
        self.assertEqual(toks_lo, [99])
        self.assertIsNone(pars_lo)

        # High-confidence branching candidates produce a valid causal prefix-closed tree
        toks_hi, pars_hi = select_optimal_eagle2_subtree(
            99,
            [10, 20, 11, 12, 21],
            [0, 0, 1, 3, 2],
            [0.90, 0.40, 0.85, 0.80, 0.35],
            verify_ms=v_short,
            max_T=16,
            allow_serial=True,
        )
        self.assertGreaterEqual(len(toks_hi), 4)
        self.assertEqual(toks_hi[0], 99)
        if pars_hi is not None:
            self.assertEqual(pars_hi[0], -1)
            for i in range(1, len(pars_hi)):
                self.assertGreaterEqual(pars_hi[i], 0)
                self.assertLess(pars_hi[i], i)

        # SuffixCopyIndex escalates 8 -> 16 -> 32 cleanly on consecutive matches and cools down on miss
        span = list(range(200, 260))
        idx = SuffixCopyIndex(min_ngram=7)
        idx.ingest(span + span[:7])
        p1 = idx.propose(span[6], 64, enable_wide_16=True, enable_wide_32=True)
        self.assertIsNotNone(p1)
        self.assertEqual(len(p1), 8)
        idx.record_outcome(7, 8)
        idx.ingest(span[7:14])
        p2 = idx.propose(span[13], 64, enable_wide_16=True, enable_wide_32=True)
        self.assertIsNotNone(p2)
        self.assertEqual(len(p2), 16)
        idx.record_outcome(15, 16)
        idx.ingest(span[14:29])
        p3 = idx.propose(span[28], 64, enable_wide_16=True, enable_wide_32=True)
        self.assertIsNotNone(p3)
        self.assertEqual(len(p3), 32)
        idx.record_outcome(0, 32)
        self.assertEqual(idx.consec_hits, 0)
        self.assertIsNone(idx.propose(span[28], 64))

    def test_stream_dspark_defaults_to_lossless_eagle2_exact_parity(self):
        try:
            import json
            import tempfile
            import mlx.core as mx
            import numpy as np
            from safetensors.numpy import save_file as save_st_np
            from runtime_mlx.inkling.drafter import DSparkDrafterMLX
            from runtime_mlx.inkling.generate import generate_dspark, generate_serial
            from runtime_mlx.inkling.model import Inkling2LoopPackedMLX
            from runtime_mlx.test_inkling import build_mini_packed_dir
        except ImportError:
            self.skipTest("mlx not installed")

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            build_mini_packed_dir(pdir)
            model = Inkling2LoopPackedMLX(pdir)
            rng = np.random.default_rng(7)
            H, V, nh, hd, mr = 256, 512, 4, 64, 64
            st_d: dict[str, np.ndarray] = {
                "fuse_weight": np.zeros((3, 4), dtype=np.float32),
                "mask_embed": rng.standard_normal((H,)).astype(np.float16) * 0.02,
                "norm.weight": np.ones((H,), dtype=np.float32),
                "markov_head.markov_w1.weight": rng.standard_normal((V, mr)).astype(np.float16) * 0.02,
                "markov_head.rnn_proj.weight": rng.standard_normal((3 * mr, 2 * mr + 2 * H)).astype(np.float16) * 0.02,
                "markov_head.rnn_proj.bias": np.zeros((3 * mr,), dtype=np.float32),
                "markov_head.hidden_out.weight": rng.standard_normal((H, mr)).astype(np.float16) * 0.02,
                "markov_head.hidden_out.bias": np.zeros((H,), dtype=np.float32),
                "markov_head.dflare_norm.weight": np.ones((H,), dtype=np.float32),
            }
            for li in range(2):
                p = f"layers.{li}."
                st_d[p + "dflare_norm.weight"] = np.ones((H,), dtype=np.float32)
                st_d[p + "input_layernorm.weight"] = np.ones((H,), dtype=np.float16)
                st_d[p + "post_attention_layernorm.weight"] = np.ones((H,), dtype=np.float16)
                st_d[p + "self_attn.q_norm.weight"] = np.ones((hd,), dtype=np.float16)
                st_d[p + "self_attn.k_norm.weight"] = np.ones((hd,), dtype=np.float16)
                st_d[p + "self_attn.k_norm_ctx.weight"] = np.ones((hd,), dtype=np.float16)
                st_d[p + "self_attn.q_proj.weight"] = rng.standard_normal((nh * hd, H)).astype(np.float16) * 0.02
                st_d[p + "self_attn.k_proj.weight"] = rng.standard_normal((nh * hd, H)).astype(np.float16) * 0.02
                st_d[p + "self_attn.v_proj.weight"] = rng.standard_normal((nh * hd, H)).astype(np.float16) * 0.02
                st_d[p + "self_attn.k_proj_ctx.weight"] = rng.standard_normal((nh * hd, H)).astype(np.float16) * 0.02
                st_d[p + "self_attn.v_proj_ctx.weight"] = rng.standard_normal((nh * hd, H)).astype(np.float16) * 0.02
                st_d[p + "self_attn.o_proj.weight"] = rng.standard_normal((H, nh * hd)).astype(np.float16) * 0.02
                st_d[p + "mlp.gate_proj.weight"] = rng.standard_normal((512, H)).astype(np.float16) * 0.02
                st_d[p + "mlp.up_proj.weight"] = rng.standard_normal((512, H)).astype(np.float16) * 0.02
                st_d[p + "mlp.down_proj.weight"] = rng.standard_normal((H, 512)).astype(np.float16) * 0.02
            d_cfg = {
                "text_config": {"final_logit_softcapping": 30.0},
                "mtp_config": {
                    "hidden_size": H,
                    "num_hidden_layers": 2,
                    "num_attention_heads": nh,
                    "num_key_value_heads": nh,
                    "head_dim": hd,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000.0,
                    "local_layer_ids": [0],
                    "sliding_window_size": 16,
                    "block_size": 6,
                    "markov_rank": mr,
                    "target_layer_ids": [1, 5, 7, 10],
                },
            }
            (pdir / "d_cfg.json").write_text(json.dumps(d_cfg))
            mtp_path = pdir / "d_mini.safetensors"
            save_st_np(st_d, str(mtp_path))
            drafter = DSparkDrafterMLX(mtp_path, pdir / "d_cfg.json")
            out_s, _ = generate_serial(model, [1, 2, 3, 4], max_tokens=16, eos_ids=())
            out_d, st_d_run = generate_dspark(model, drafter, [1, 2, 3, 4], max_tokens=16, eos_ids=())
            self.assertEqual(st_d_run["mode"], "dspark_eagle2")
            self.assertEqual(out_d, out_s)
            out_lin, st_lin = generate_dspark(model, drafter, [1, 2, 3, 4], max_tokens=16, eos_ids=(), tree="linear")
            self.assertEqual(st_lin["mode"], "dspark_adaptive")
            self.assertEqual(out_lin, out_s)
            mx.clear_cache()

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
