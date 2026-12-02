"""Tests for plot_primary.py. Run: python -m unittest scripts.test_plot_primary"""

import importlib.util
import json
import os
import tempfile
import unittest

from scripts import plot_primary as pp


def model(name, a, b, ci, sig, saving, role="main", n=900):
    return {"model": name, "role": role,
            "prompt_length": {"input_token_saving_percent": saving},
            "populations": {"confirmatory": {
                "primary": {"instances": n, "mean_d": b - a, "ci95_mean_d": ci,
                            "mean_by_arm": {"instruct": a, "kg_only": b}},
                "holm": {"primary": {"significant": sig}}}}}


# Made-up numbers in the analysis's --json shape; none is a result.
RESULTS = {"models": [
    model("Llama-4-Scout", 16.0, 11.5, [-5.6, -3.4], True, 46.0),
    model("Qwen3-Coder-30B", 14.0, 14.8, [-0.4, 2.0], False, 48.0),
    model("Gemma-4-12B", 9.0, 12.0, [1.8, 4.2], True, 44.0),
    model("Qwen2.5-Coder-7B", 5.0, 4.0, [-2.0, 0.0], False, 40.0, role="breadth"),
]}


class Rows(unittest.TestCase):
    def test_main_models_only_in_order(self):
        rows = pp.rows_from(RESULTS)
        self.assertEqual([r[0] for r in rows], ["Llama-4-Scout", "Qwen3-Coder-30B", "Gemma-4-12B"])

    def test_fields(self):
        name, a, b, d, ci, sig, saving, n = pp.rows_from(RESULTS)[0]
        self.assertEqual((a, b, ci, sig, saving, n), (16.0, 11.5, [-5.6, -3.4], True, 46.0, 900))
        self.assertAlmostEqual(d, -4.5)

    def test_missing_pieces_are_none(self):
        res = {"models": [{"model": "M", "populations": {"confirmatory": {"primary": {}}}}]}
        self.assertEqual(pp.rows_from(res)[0][1:], (None, None, None, None, None, None, None))


@unittest.skipIf(importlib.util.find_spec("matplotlib") is None, "matplotlib not installed")
class Render(unittest.TestCase):
    def test_writes_pdf_and_png(self):
        with tempfile.TemporaryDirectory() as d:
            res = os.path.join(d, "results.json")
            with open(res, "w") as f:
                json.dump(RESULTS, f)
            for ext in ("pdf", "png"):
                out = os.path.join(d, f"primary.{ext}")
                pp.main(["--results", res, "--out", out])
                self.assertGreater(os.path.getsize(out), 1000)

    def test_no_main_model_is_refused(self):
        with self.assertRaises(SystemExit):
            pp.plot([], "unused.pdf")


if __name__ == "__main__":
    unittest.main()
