"""The Qwen4 output-side model edit (`qwen4_abliteration.py` -> `AbliterationEdit`)."""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from runtime_cuda.qwen4.model import AbliterationEdit, _apply_out_edit

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "test_qwen4_runtime.py"
NEEDS_GPU = unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")


def write_edit(path: Path, hidden: int, layers: dict[int, dict[str, torch.Tensor]], U: dict[int, torch.Tensor],
               rows=None, scale=None) -> Path:
    t = {}
    for li, ms in layers.items():
        t[f"layer.{li}.U"] = U[li]
        for k, m in ms.items():
            t[f"layer.{li}.M_{k}"] = m
    if rows is not None:
        t["head.rows"], t["head.scale"] = torch.tensor(rows, dtype=torch.int64), torch.tensor(scale, dtype=torch.float32)
    save_file({k: v.contiguous() for k, v in t.items()}, str(path), metadata={"format": AbliterationEdit.FORMAT, "hidden_size": str(hidden), "rank": "4"})
    return path


class EditMathTest(unittest.TestCase):
    def test_output_edit_equals_the_edited_weight(self):
        g = torch.Generator().manual_seed(0)
        H, n, r = 64, 48, 4
        W = torch.randn(H, n, generator=g, dtype=torch.float64)
        U = torch.linalg.qr(torch.randn(H, r, generator=g, dtype=torch.float64))[0]
        M = torch.randn(r, r, generator=g, dtype=torch.float64)
        x = torch.randn(5, n, generator=g, dtype=torch.float64)
        want = x @ (W + U @ M @ U.T @ W).T
        got = _apply_out_edit((x @ W.T).float(), ((U @ M.T).float(), U.T.float()))
        torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-5)

    def test_rejects_other_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.safetensors"
            save_file({"x": torch.zeros(1)}, str(p), metadata={"format": "something-else"})
            with self.assertRaises(ValueError):
                AbliterationEdit(p, 64, torch.device("cpu"))


@NEEDS_GPU
@unittest.skipUnless(FIXTURE.exists(), "needs the mini Qwen4 fixture")
class EditModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("_qwen4_fixture", FIXTURE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.packed = module._make_mini_qwen4_fixture(Path(cls._tmp.name), expert_formats=("lm4", "rtr2"))[0]
        cfg = json.loads((cls.packed / "config.json").read_text())
        cls.H = int(cfg.get("text_config", cfg)["hidden_size"])
        cls.L = int(cfg.get("text_config", cfg)["num_hidden_layers"])
        cls.ids = torch.randint(0, 200, (1, 12), generator=torch.Generator().manual_seed(1))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def logits(self, edit: Path | None, decode: bool = False):
        """Last-token logits: from prefill of all ids, or (decode) prefill of all but the last and one graphed step."""
        from runtime_cuda.qwen4 import Qwen4CUDAModel

        with patch.dict(os.environ, {"LAMQ_QWEN4_EDIT": str(edit) if edit else "0"}):
            model = Qwen4CUDAModel(self.packed, device="cuda", kv_mode="bf16")
        try:
            self.assertEqual(model.edit is not None, edit is not None)
            cache = model.make_cache(max_seq=64)
            if decode:
                model.prefill(self.ids[:, :-1], cache)
                logits = model.forward(self.ids[:, -1:].cuda(), cache, use_cuda_graph=True)
                logits = logits[0] if isinstance(logits, tuple) else logits
            else:
                logits, _ = model.prefill(self.ids, cache)
            return logits.float().reshape(-1, logits.shape[-1])[-1].cpu()
        finally:
            model.close()

    def test_decode_and_prefill_apply_the_same_edit(self):
        edit = self.edit_file("paths.safetensors", 0.5, rows=[3, 17], scale=[0.4, 1.03])
        pre, dec = self.logits(edit), self.logits(edit, decode=True)
        pre0, dec0 = self.logits(None), self.logits(None, decode=True)
        effect = (pre - pre0).norm().item()
        self.assertGreater(effect, 1e-2)
        # the paths differ by their own rounding without the edit; with it, by no more than that plus a sliver
        self.assertLess((dec - pre).norm().item(), (dec0 - pre0).norm().item() + 0.05 * effect)

    def edit_file(self, name, m_scale, **head):
        g = torch.Generator().manual_seed(2)
        U = {li: torch.linalg.qr(torch.randn(self.H, 4, generator=g))[0] for li in range(self.L)}
        layers = {li: {k: m_scale * torch.randn(4, 4, generator=g) for k in ("attn", "shared", "moe")} for li in range(self.L)}
        return write_edit(Path(self._tmp.name) / name, self.H, layers, U, **head)

    def test_zero_edit_changes_nothing_and_a_real_one_does(self):
        base = self.logits(None)
        torch.testing.assert_close(self.logits(self.edit_file("zero.safetensors", 0.0)), base)
        moved = self.logits(self.edit_file("real.safetensors", 0.5))
        self.assertTrue(bool(torch.isfinite(moved).all()))
        self.assertGreater((moved - base).abs().max().item(), 1e-3)

    def test_head_scales_touch_only_their_rows(self):
        base = self.logits(None)
        rows, scale = [3, 17, 101], [0.4, 0.4, 1.03]
        got = self.logits(self.edit_file("head.safetensors", 0.0, rows=rows, scale=scale))
        want = base.clone()
        want[rows] *= torch.tensor(scale)
        torch.testing.assert_close(got, want)


if __name__ == "__main__":
    unittest.main()
