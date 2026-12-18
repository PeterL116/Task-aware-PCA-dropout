"""Host C 上的合成 CSV 单元检查；不加载 checkpoint、数据集或模型。

在仓库根目录：python -m unittest src.analysis.tests.test_postprocessing -v
此脚本是测试方案；是否实际通过以远程运行结果为准。
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.analysis import plots
from src.analysis.statistics import load_component_losses, load_pca_ratios, statistical_analysis


class PostprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pca_postprocessing_")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.loss_path = self.root / "component_losses.csv"
        self.ratio_path = self.root / "pca_ratios.csv"
        self.manifest = {
            "status": "completed", "layer_index": 8, "checkpoint_id": "000123",
            "fit_split": "train", "eval_split": "id_val", "token_scope": "cls",
            "component_indices": {"attention": [0, 1, 2], "mlp": [0, 1, 2]},
            "completed_components": 6,
        }
        self.rows, self.ratio_rows = [], []
        for module, deltas in (("attention", [0.3, 0.2, -0.4]), ("mlp", [-0.3, 0.1, 0.2])):
            ratios = [0.4, 0.3, 0.2, 0.1]
            cumulative = np.cumsum(ratios)
            for j in range(4):
                self.ratio_rows.append({
                    "module_name": module, "layer_index": 8, "component_index": j,
                    "component_number": j + 1, "individual_ratio": ratios[j],
                    "cumulative_ratio": cumulative[j], "basis_retained": j < 3,
                    "N": 100, "D": 4, "selected_R": 3,
                })
            for j, delta in enumerate(deltas):
                self.rows.append({
                    "module_name": module, "layer_index": 8, "component_index": j,
                    "component_number": j + 1, "individual_ratio": ratios[j],
                    "cumulative_ratio": cumulative[j], "baseline_ce": 1.0,
                    "ablated_ce": 1.0 + delta, "delta_ce": delta,
                    "num_samples": 5, "num_batches": 2, "input_hash": "a" * 64,
                    "hook_applications": 2, "hook_samples": 5,
                    "ablation_application_status": "applied", "checkpoint_id": "000123",
                    "fit_split": "train", "eval_split": "id_val", "token_scope": "cls",
                })
        self.write_inputs()

    def write_inputs(self):
        with (self.root / "run_manifest.json").open("w", encoding="utf-8") as stream:
            json.dump(self.manifest, stream)
        for path, rows in ((self.loss_path, self.rows), (self.ratio_path, self.ratio_rows)):
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    def test_module_separation_and_signed_vs_absolute_top_k(self):
        signed = statistical_analysis(self.loss_path, top_k_metric="delta_ce", top_k=2)
        absolute = statistical_analysis(self.loss_path, top_k_metric="abs_delta_ce", top_k=2)
        self.assertEqual(signed["checkpoint_id"], "000123")
        self.assertEqual(signed["modules"]["attention"]["intersection_ratio"], 1.0)
        self.assertEqual(signed["modules"]["mlp"]["intersection_ratio"], 0.5)
        self.assertEqual(absolute["modules"]["attention"]["delta_top_k"], [2, 0])
        self.assertAlmostEqual(signed["modules"]["attention"]["spearman_corr"], 1.0)
        self.assertAlmostEqual(signed["modules"]["mlp"]["spearman_corr"], -1.0)

    def test_csv_order_does_not_change_results(self):
        first = statistical_analysis(self.loss_path, top_k_metric="delta_ce", top_k=2)
        self.rows.reverse()
        self.write_inputs()
        second = statistical_analysis(self.loss_path, top_k_metric="delta_ce", top_k=2)
        self.assertEqual(first, second)

    def test_constant_losses_and_tie_break(self):
        for row in self.rows:
            row.update(delta_ce=0.0, ablated_ce=1.0)
        self.write_inputs()
        result = statistical_analysis(self.loss_path, top_k_metric="delta_ce", top_k=2)
        for values in result["modules"].values():
            self.assertEqual(values["correlation_status"], "constant_input")
            self.assertIsNone(values["spearman_corr"])
            self.assertEqual(values["delta_top_k"], [0, 1])
            self.assertTrue(values["delta_cutoff_tie"])

    def test_incomplete_run_and_duplicate_pc_rejected(self):
        self.manifest["status"] = "failed"
        self.write_inputs()
        with self.assertRaises(ValueError):
            load_component_losses(self.loss_path)
        self.manifest["status"] = "completed"
        self.rows.append(dict(self.rows[0]))
        self.write_inputs()
        with self.assertRaises(ValueError):
            load_component_losses(self.loss_path)

    def test_delta_mismatch_nan_and_too_large_k_rejected(self):
        with self.assertRaises(ValueError):
            statistical_analysis(self.loss_path, top_k_metric="delta_ce", top_k=90)
        self.rows[0]["delta_ce"] = 0.8
        self.write_inputs()
        with self.assertRaises(ValueError):
            load_component_losses(self.loss_path)
        self.rows[0]["delta_ce"] = float("nan")
        self.write_inputs()
        with self.assertRaises(ValueError):
            load_component_losses(self.loss_path)

    def test_full_ratios_and_mismatched_cumulative(self):
        self.assertEqual(len(load_pca_ratios(self.ratio_path)), 8)
        self.ratio_rows[1]["cumulative_ratio"] = 0.9
        self.write_inputs()
        with self.assertRaises(ValueError):
            load_pca_ratios(self.ratio_path)

    def test_rank_sort_keeps_losses_paired(self):
        def inspect(figure, destination):
            line = figure.axes[0].lines[0]
            np.testing.assert_array_equal(line.get_xdata(), [1, 2, 3])
            np.testing.assert_array_equal(line.get_ydata(), [40, 30, 10])
            return destination
        with patch("src.analysis.plots._save", side_effect=inspect):
            plots.rank_ce_loss([0.1, 0.4, 0.3], [10, 40, 30], output_path=self.root / "rank.png")

    def test_six_png_files_and_no_overwrite(self):
        destination = self.root / "figures"
        paths = plots.plot_results(self.loss_path, self.ratio_path, destination)
        self.assertEqual(set(paths), {"attention", "mlp"})
        for module_paths in paths.values():
            self.assertEqual(len(module_paths), 3)
            for name in module_paths.values():
                data = Path(name).read_bytes()
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(data), 100)
        with self.assertRaises(FileExistsError):
            plots.plot_results(self.loss_path, self.ratio_path, destination)
        output = self.root / "statistics.json"
        statistical_analysis(self.loss_path, top_k_metric="delta_ce", top_k=2, output_path=output)
        self.assertEqual(json.loads(output.read_text())["modules"]["attention"]["intersection_ratio"], 1.0)
        with self.assertRaises(FileExistsError):
            statistical_analysis(self.loss_path, top_k_metric="delta_ce", top_k=2, output_path=output)


if __name__ == "__main__":
    unittest.main()
