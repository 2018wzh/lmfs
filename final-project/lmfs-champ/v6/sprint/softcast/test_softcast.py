"""CPU checks for the real training loader, masked inputs and synthetic student logits."""
import json
from pathlib import Path
import sys
import unittest

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_softcast as build
from cast_loss import selected_cast_loss
from train.train_lora import choice_ids, load_rows, selected_ce


class SoftCastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.root, cls.dataset_hash = load_rows(build.OUT)
        cls.ids = choice_ids(cls.rows[0])
        cls.q = torch.tensor([r["meta"]["teacher"]["probs"] for r in cls.rows], device="cpu")
        cls.gold = torch.tensor([cls.ids[build.LETTERS.index(r["target"])] for r in cls.rows], device="cpu")

    def test_reproduction_and_gate(self):
        stats = build.build()
        self.assertEqual((stats["input_frames"], stats["observations"]), (110, 1760))
        self.assertEqual((stats["unique_complete_masks"], stats["accepted_masks_before_cap"]), (1649, 172))
        self.assertEqual((stats["distinct_frames"], stats["train_rows"], stats["gate_passes"]), (33, 66, 66))
        self.assertFalse(stats["scale_up"])
        self.assertEqual(len(self.rows), 66)

    def test_permutations_and_mask_pixels(self):
        metadata = json.loads((build.SRC / "metadata.json").read_text("utf8"))
        assert all(r["split"] == "train" for r in metadata)
        ref = {r["id"]: r for r in metadata}
        seen = set()
        for a, b in zip(self.rows[::2], self.rows[1::2]):
            self.assertEqual(a["image"], b["image"])
            k = a["meta"]["origin_id"]
            self.assertNotIn(k, seen)
            seen.add(k)
            self.assertEqual(k, b["meta"]["origin_id"])
            distributions = []
            for r in (a, b):
                self.assertEqual(r["meta"]["split"], "train")
                names = build.pp.parse_cast_candidates(r["prompt"])
                self.assertEqual(names[build.LETTERS.index(r["target"])], ref[k]["name"])
                distributions.append(dict(zip(names, r["meta"]["teacher"]["probs"])))
            self.assertEqual(distributions[0], distributions[1])
            visible = set(a["meta"]["visible_tiles"])
            self.assertEqual(len(visible), 2)
            with Image.open(build.SRC / (k + ".png")) as src, Image.open(self.root / a["image"]) as masked:
                for tile in range(1, 10):
                    r, c = divmod(tile - 1, 3)
                    box = (128 * c, 128 * r, 128 * c + 128, 128 * r + 128)
                    expected = (src.crop(box).tobytes() if tile in visible
                                else bytes(build.pp.CAST_MASK_RGB) * (128 * 128))
                    self.assertEqual(masked.crop(box).tobytes(), expected)

    def test_hard_ce_and_soft_gradient(self):
        n = len(self.rows)
        positions = torch.tensor([1, 3], device="cpu")
        labels = torch.full((n, 6), -100, device="cpu")
        row = torch.arange(n, device="cpu")
        active = row % 2
        labels[row, positions[active] + 1] = self.gold
        logits = torch.randn(n, 2, 64, generator=torch.Generator().manual_seed(734),
                             device="cpu", requires_grad=True)
        hard = selected_ce(logits, labels, positions, self.ids)
        torch.testing.assert_close(selected_cast_loss(logits, labels, positions, self.ids), hard)
        q = self.q.clone().requires_grad_(True)
        mixed = selected_cast_loss(logits, labels, positions, self.ids, q, alpha=0.2)
        logp = logits[row, active, 32:41].log_softmax(-1)
        manual = 0.8 * hard + 0.2 * (self.q * (self.q.log() - logp)).sum(-1)
        torch.testing.assert_close(mixed, manual)
        mixed.sum().backward()
        target = 0.8 * torch.nn.functional.one_hot(self.gold - 32, 9) + 0.2 * self.q
        expected = torch.zeros_like(logits)
        expected[row, active, 32:41] = logp.detach().exp() - target
        torch.testing.assert_close(logits.grad, expected)
        self.assertIsNone(q.grad)

    def test_kl_minimum_and_bf16(self):
        labels = torch.stack((torch.full_like(self.gold, -100), self.gold), dim=1)
        positions = torch.tensor([0], device="cpu")
        logits = torch.zeros(len(self.rows), 1, 64, device="cpu")
        logits[:, 0, 32:41] = self.q.log()
        pure = selected_cast_loss(logits, labels, positions, self.ids, self.q, alpha=1)
        self.assertLess(pure.abs().max().item(), 1e-6)
        bf = logits.bfloat16().requires_grad_()
        selected_cast_loss(bf, labels, positions, self.ids, self.q, alpha=0.2).mean().backward()
        self.assertTrue(torch.isfinite(bf.grad).all())

    def test_invalid_distributions_and_alignment(self):
        logits = torch.zeros(1, 1, 64, device="cpu")
        labels = torch.tensor([[-100, self.gold[0].item()]], device="cpu")
        pos = torch.tensor([0], device="cpu")
        q = self.q[:1]
        for bad in (None, q[:, :-1], q * 2, q.roll(1, dims=-1), q * float("nan"), torch.ones_like(q) / 9):
            with self.assertRaises(ValueError):
                selected_cast_loss(logits, labels, pos, self.ids, bad, alpha=0.2)
        with self.assertRaises(ValueError):
            selected_cast_loss(logits, labels, pos, self.ids[::-1], q, alpha=0.2)
        with self.assertRaises(ValueError):
            selected_cast_loss(logits, labels, pos + 1, self.ids, q, alpha=0.2)
        with self.assertRaises(ValueError):
            selected_cast_loss(logits, torch.tensor([[32, 33]], device="cpu"), pos, self.ids)


if __name__ == "__main__":
    unittest.main()
