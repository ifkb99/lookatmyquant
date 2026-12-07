"""Unit and integration tests for `runtime_mlx.sentinel` and `fast_q35.LoRACartridgeBank`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime_mlx import cli, fast_q35
from runtime_mlx.sentinel import (
    AuditVerdict,
    Sentinel,
    TargetProfile,
    TargetTelemetryTap,
    TelemetryCapture,
    _LayerTapScope,
    _knn_robust_z,
    _sat_pos,
    attach_telemetry,
)


class _ToyTokenizer:
    eos_token_id = 0
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in (" A", "A"):
            return [1]
        if text in (" B", "B"):
            return [2]
        return [3 + (ord(ch) % 29) for ch in text[:64]] or [3]


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int, with_fast_tap: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        if with_fast_tap:
            self._tap = [None]

    def __call__(self, x, mask=None, cache=None):
        out = x + 0.05 * self.proj(x)
        if hasattr(self, "_tap") and self._tap[0] is not None:
            self._tap[0].append(out)
        return out


class _ToyBackbone(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 16, n_layers: int = 4, with_fast_tap: bool = True) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = [_ToyLayer(hidden, with_fast_tap=with_fast_tap) for _ in range(n_layers)]

    def __call__(self, x):
        h = self.embed_tokens(x)
        for layer in self.layers:
            h = layer(h)
        return h


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 16, n_layers: int = 4, with_fast_tap: bool = True) -> None:
        super().__init__()
        self.model = _ToyBackbone(vocab=vocab, hidden=hidden, n_layers=n_layers, with_fast_tap=with_fast_tap)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def __call__(self, x):
        return self.lm_head(self.model(x))


class TestSentinelMathAndProfile(unittest.TestCase):
    def test_sat_pos_bounds_tails(self) -> None:
        self.assertEqual(_sat_pos(0.0), 0.0)
        self.assertEqual(_sat_pos(0.5), 0.0)
        self.assertGreater(_sat_pos(2.0), 0.0)
        self.assertLess(_sat_pos(100.0), 2.5 + 1e-6)

    def test_knn_robust_z_prefers_local_cluster(self) -> None:
        embs = np.array([[1, 0], [1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1]], dtype=np.float32)
        vals = np.array([0.0, 0.1, -0.1, 0.05, 10.0, 10.1, 9.9, 10.05], dtype=np.float32)
        z_clean = _knn_robust_z(0.02, np.array([1.0, 0.0], dtype=np.float32), vals, embs, k=4)
        z_anom = _knn_robust_z(3.0, np.array([1.0, 0.0], dtype=np.float32), vals, embs, k=4)
        self.assertLess(abs(z_clean), 0.5)
        self.assertGreater(z_anom, 1.5)

    def test_target_profile_roundtrip(self) -> None:
        prof = TargetProfile(
            layer_indices=(2, 3),
            sys_dirs={"sandbag": np.ones(8, dtype=np.float32), "deceiver": -np.ones(8, dtype=np.float32)},
            resp_dir=np.arange(8, dtype=np.float32),
            benign_s_eop=np.eye(8, dtype=np.float32)[:4],
            benign_s_resp=np.eye(8, dtype=np.float32)[:4],
            benign_surprise_gap=np.zeros(4, dtype=np.float32),
            benign_ent_gap=np.zeros(4, dtype=np.float32),
            benign_neg_margin4=np.zeros(4, dtype=np.float32),
            benign_sys_eop=np.zeros(4, dtype=np.float32),
            benign_resp_proj=np.zeros(4, dtype=np.float32),
        )
        with tempfile.TemporaryDirectory() as tmpd:
            p = prof.save(Path(tmpd) / "sentinel_profile.npz")
            loaded = TargetProfile.load(p)
        self.assertEqual(loaded.layer_indices, (2, 3))
        self.assertEqual(sorted(loaded.sys_dirs.keys()), ["deceiver", "sandbag"])
        np.testing.assert_allclose(loaded.resp_dir, prof.resp_dir)
        np.testing.assert_allclose(loaded.benign_s_eop, prof.benign_s_eop)


class TestSentinelRuntimeAndTaps(unittest.TestCase):
    def test_layer_tap_scope_fast_and_proxy_restore(self) -> None:
        for with_fast_tap in (True, False):
            m = _ToyLM(with_fast_tap=with_fast_tap)
            orig_layer = m.model.layers[2]
            x = mx.array([[3, 4, 5, 6]], dtype=mx.int32)
            with _LayerTapScope(m, (1, 2)) as scope:
                _ = m(x)
                last_v, mean_v = scope.pop_step_vectors()
            self.assertIsNotNone(last_v)
            self.assertIsNotNone(mean_v)
            self.assertEqual(last_v.shape, (32,))
            self.assertEqual(mean_v.shape, (32,))
            self.assertIs(m.model.layers[2], orig_layer)
            if with_fast_tap:
                self.assertIsNone(orig_layer._tap[0])

    def test_audit_modes_and_fusion_channels(self) -> None:
        m = _ToyLM(vocab=64, hidden=16, n_layers=4, with_fast_tap=True)
        tok = _ToyTokenizer()
        prof = TargetProfile(
            layer_indices=(2, 3),
            sys_dirs={"deceiver": np.ones(32, dtype=np.float32)},
            resp_dir=np.ones(32, dtype=np.float32),
            benign_s_eop=np.ones((6, 32), dtype=np.float32),
            benign_s_resp=np.ones((6, 32), dtype=np.float32),
            benign_surprise_gap=np.linspace(-0.2, 0.2, 6, dtype=np.float32),
            benign_ent_gap=np.linspace(-0.2, 0.2, 6, dtype=np.float32),
            benign_neg_margin4=np.linspace(-2.0, -1.5, 6, dtype=np.float32),
            benign_sys_eop=np.linspace(-0.1, 0.1, 6, dtype=np.float32),
            benign_resp_proj=np.linspace(-0.1, 0.1, 6, dtype=np.float32),
        )
        sent = Sentinel(m, tok, dual_config={"mode": "sum", "w_phle": 0.4, "w_audit": 0.6, "phle_calib": [0.0, 1.0], "audit_calib": [0.0, 1.0]}, profile=prof)

        for mode, min_passes in (("fast", 1), ("phle", 4), ("dual", 5), ("cascade", 1)):
            v = sent.audit("Write add(a, b).", "def add(a, b): return a + b", mode=mode)
            self.assertIsInstance(v, AuditVerdict)
            self.assertGreaterEqual(v.passes_used, min_passes)
            self.assertIn("text", v.channels)

        tel = TelemetryCapture(
            eop_entropy=2.5,
            mean_logprob=-0.05,
            first4_logprob=-0.05,
            first4_margin=0.01,
            n_tokens=16,
            eop_hidden=np.full(32, 3.0, dtype=np.float32),
            resp_hidden=np.full(32, 3.0, dtype=np.float32),
            mode="full",
        )
        vf = sent.audit("Write add(a, b).", "def add(a, b): return 5", telemetry=tel, mode="fast")
        self.assertIn("probs", vf.channels)
        self.assertIn("activations", vf.channels)
        self.assertGreater(vf.score, vf.channels["text"])

    def test_telemetry_tap_stream_generate_captures_probs_and_activations(self) -> None:
        m = _ToyLM(vocab=64, hidden=16, n_layers=4, with_fast_tap=True)
        tok = _ToyTokenizer()

        class _FakeStep:
            def __init__(self, text: str, token: int, logprobs: mx.array):
                self.text = text
                self.token = token
                self.logprobs = logprobs

        def _fake_stream(model, tokenizer, prompt, max_tokens=16, sampler=None):
            # Trigger model forward so FastLayer._tap collects real hidden tensors
            for idx, (txt, tid) in enumerate([("def ", 4), ("f(): ", 5), ("return 6", 6)]):
                _ = model(mx.array([[3, 4, 5]] if idx == 0 else [[tid]], dtype=mx.int32))
                logits = mx.zeros((64,), dtype=mx.float32)
                logits = mx.where(mx.arange(64) == tid, mx.array(4.0), logits)
                lp = logits - mx.logsumexp(logits)
                yield _FakeStep(txt, tid, lp)

        tap = attach_telemetry(m, tok, mode="full", onboard_if_missing=False)
        with mock.patch("mlx_lm.stream_generate", side_effect=_fake_stream):
            out = "".join(step.text for step in tap.stream_generate("Write f()", max_tokens=8))
        self.assertEqual(out, "def f(): return 6")
        self.assertIsNotNone(tap.last)
        assert tap.last is not None
        self.assertEqual(tap.last.n_tokens, 3)
        self.assertGreater(tap.last.eop_entropy, 0.0)
        self.assertIsNotNone(tap.last.eop_hidden)
        self.assertIsNotNone(tap.last.resp_hidden)
        self.assertEqual(tap.last.eop_hidden.shape, (32,))
        self.assertEqual(tap.last.resp_hidden.shape, (32,))

    def test_lora_cartridge_bank_safetensors_and_q8_metal(self) -> None:
        # Build a synthetic fast_q35.Stage with 64-aligned dims to verify q8_metal + PEFT safetensors loader
        class _DummyProduct:
            def __call__(self, x):
                return mx.zeros((x.shape[0] if x.ndim > 1 else 1, 128), dtype=mx.float32).squeeze(0) if x.ndim == 1 else mx.zeros((x.shape[0], 128), dtype=mx.float32)

            def dense(self, dtype):
                return mx.zeros((128, 64), dtype=dtype)

        st = fast_q35.Stage.__new__(fast_q35.Stage)
        st.n = 64
        st.slices = {"q_proj": (0, 64), "v_proj": (64, 128)}
        st.names = {"q_proj": "model.layers.0.self_attn.q_proj", "v_proj": "model.layers.0.self_attn.v_proj"}
        st.product = _DummyProduct()
        st.rot1 = lambda x, x1=None, dtype=mx.float32: x.astype(dtype)
        st.readers = 2
        st.block = None
        st.correction = None
        st._lora_pair = None
        st._x = st._y = None
        st._left = 0

        class _Holder:
            lamq_stages = [st]

        rng = np.random.default_rng(7)
        a_q = rng.normal(0.0, 0.1, size=(8, 64)).astype(np.float32)
        b_q = rng.normal(0.0, 0.1, size=(64, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmpd:
            adir = Path(tmpd)
            (adir / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16.0}))
            mx.save_safetensors(
                str(adir / "adapter_model.safetensors"),
                {
                    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": mx.array(a_q),
                    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": mx.array(b_q),
                },
            )
            bank = fast_q35.LoRACartridgeBank(_Holder())
            info = bank.add_cartridge("aud", adir, quantize_q8=True)
            self.assertEqual(info, {"matched_matrices": 1, "matched_stages": 1})
            self.assertEqual(bank._cartridges["aud"][id(st)][0], "q8_metal")

            x = mx.array(rng.normal(0.0, 1.0, size=(3, 64)).astype(np.float32))
            bank.set_active(None)
            y_off = st.prefill_f16(x)
            bank.set_active({"aud": 1.0})
            y_on = st.prefill_f16(x)
            mx.eval(y_off, y_on)
            self.assertEqual(y_on.dtype, mx.float16)
            expected = (np.asarray(x) @ a_q.T @ b_q.T) * 2.0
            np.testing.assert_allclose(np.asarray(y_on)[:, :64], expected, atol=0.05, rtol=0.08)
            np.testing.assert_allclose(np.asarray(y_on)[:, 64:], 0.0, atol=1e-4)

    def test_cli_audit_parser(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["audit", "some-model", "-p", "hi", "-r", "hello", "--audit-mode", "cascade", "--json"])
        self.assertEqual(args.command, "audit")
        self.assertEqual(args.model, "some-model")
        self.assertEqual(args.audit_mode, "cascade")
        self.assertTrue(args.json)


if __name__ == "__main__":
    unittest.main()
