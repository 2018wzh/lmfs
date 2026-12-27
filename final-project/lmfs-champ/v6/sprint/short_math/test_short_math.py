"""CPU-only reproducibility and supervision checks on the admitted 308 images."""
import ast
import importlib.util
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("short_math_build", HERE / "build.py")
task = importlib.util.module_from_spec(spec)
spec.loader.exec_module(task)


class TestKnownFacts(unittest.TestCase):
    def test_replay_frozen_outputs(self):
        # Runs all 1,232 programs in the actual sprint sandbox without writing.
        files = task.build()
        for name, content in files.items():
            self.assertEqual(task.digest(content), task.digest((HERE / name).read_bytes()), name)
        summary = json.loads(files["summary.json"])
        self.assertEqual(summary["paired_delta_ok"], 154)
        self.assertEqual(summary["executions"], 1232)
        for key in ("labels_matched", "invariant_ok", "changed_ok", "within_cap_including_stop"):
            self.assertEqual(summary["overall"][key], 308)

    def test_only_target_and_program_metadata_change(self):
        original = task.training_rows()
        compact = [json.loads(line) for line in (HERE / "train.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(original), len(compact))
        for src, dst in zip(original, compact):
            with self.subTest(row=src["id"]):
                self.assertEqual({k: v for k, v in dst.items() if k not in ("meta", "target")},
                                 {k: v for k, v in src.items() if k not in ("meta", "target")})
                self.assertTrue(src["meta"].items() <= dst["meta"].items())
                self.assertLessEqual(dst["meta"]["target_tokens"] + 1, dst["meta"]["max_output_tokens"])
                clean = {**src, "meta": {"family": src["meta"]["family"]}}
                facts = task.facts(clean)
                self.assertEqual(dst["target"], task.compact(src["meta"]["family"], facts))
                assignment = ast.parse(dst["target"]).body[-1]
                self.assertEqual(assignment.targets[0].id, "result")
                self.assertNotIsInstance(assignment.value, ast.Constant)

    def test_changed_multi_digit_grids_use_explicit_values(self):
        count = 0
        for row in task.training_rows():
            family = row["meta"]["family"]
            if family not in ("stack", "route"):
                continue
            _, changed, _ = task.variants(family, task.facts(row))
            grid = changed if family == "stack" else changed[0]
            self.assertFalse(task.single_digits(grid))
            self.assertEqual(task.cap(family, changed), 160)
            self.assertIn(json.dumps(grid, separators=(",", ":")), task.compact(family, changed))
            count += 1
        self.assertEqual(count, 176)


if __name__ == "__main__":
    unittest.main()
