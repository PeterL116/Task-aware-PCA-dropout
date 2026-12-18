"""Host C 的小型协议检查；不读取真实 checkpoint、下载数据或执行训练。

在远程仓库根目录：
python -m unittest src.analysis.tests.test_experiment_protocol -v
使用小 Tensor 和真实 nn.MultiheadAttention 验证新入口的数据契约，不替代
目标 checkpoint、真实 OpenCLIP 和 iWildCam 的 --mode smoke 验收。
"""

import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.analysis.checkpoint import sha256_file
from src.analysis.data import VerifiedSequentialLoader, _RecordedSubset
from src.analysis.experiment import ExperimentConfig, _validate_pca_rank
from src.analysis.smoke import run_smoke
from src.models.modeling import CLIPEncoder, ClassificationHead


class _TinyBlock(nn.Module):
    def __init__(self, batch_first):
        super().__init__()
        self.attn = nn.MultiheadAttention(4, 2, dropout=0.0, batch_first=batch_first)
        self.mlp = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4))

    def forward(self, values):
        values = values + self.attn(values, values, values, need_weights=False)[0]
        return values + self.mlp(values)


class _TinyCLIP(nn.Module):
    """只模拟仓库要求的模块树；Attention 本身使用 PyTorch 的真实实现。"""

    def __init__(self, batch_first):
        super().__init__()
        self.visual = nn.Module()
        self.visual.transformer = nn.Module()
        self.visual.transformer.resblocks = nn.ModuleList([_TinyBlock(batch_first)])
        self.batch_first = batch_first

    def encode_image(self, images):
        values = images.reshape(images.shape[0], 3, 4)
        if not self.batch_first:
            values = values.transpose(0, 1)
        values = self.visual.transformer.resblocks[0](values)
        return values[:, 0, :] if self.batch_first else values[0, :, :]


def _models(batch_first=True):
    # 跳过 CLIPEncoder.__init__，避免构建/下载 OpenCLIP；保留真实外层 forward。
    with torch.random.fork_rng():
        torch.manual_seed(7)
        encoder = CLIPEncoder.__new__(CLIPEncoder)
        nn.Module.__init__(encoder)
        encoder.model = _TinyCLIP(batch_first)
        head = ClassificationHead(normalize=True, weights=torch.randn(3, 4))
    for model in (encoder, head):
        model.eval()
        model.requires_grad_(False)
    return encoder, head


def _loader(order=None):
    images = torch.arange(48, dtype=torch.float32).reshape(4, 3, 2, 2) / 48
    labels = torch.tensor([0, 1, 2, 0], dtype=torch.int64)
    base = TensorDataset(images, labels, torch.zeros((4, 1), dtype=torch.int64))
    records = [
        {"sample_id": f"sample-{index}", "global_index": index + 10,
         "y": int(labels[index]), "split": "id_val", "filename": f"{index}.jpg"}
        for index in range(4)
    ]
    recorded = _RecordedSubset(base, records)
    loader = DataLoader(recorded, batch_size=2, shuffle=False, sampler=order, num_workers=0)
    return VerifiedSequentialLoader(loader, records, "id_val"), images


class ExperimentProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pca_protocol_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / "checkpoint.pt"
        self.checkpoint.write_bytes(b"abc")  # 仅用于文件/哈希验证，绝不加载此文件。
        self.config = ExperimentConfig(
            checkpoint=self.checkpoint, data_location=self.root,
            output_dir=self.root / "new_run", mode="experiment", token_scope="cls",
            fit_split="train", eval_split="id_val", checkpoint_role="no-pca-dropout",
            fit_samples=385, eval_samples=4,
        )

    def test_fixed_protocol_and_output_protection(self):
        self.config.validate()
        for changes in (
            {"layer_index": 9}, {"R": 385}, {"token_scope": "guess"},
            {"fit_samples": 384}, {"top_k": 385}, {"component_count": 385},
            {"component_count": 2, "top_k": 3}, {"eval_split": "train"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes).validate()
        self.config.output_dir.mkdir()
        with self.assertRaises(FileExistsError):
            self.config.validate()

    def test_checkpoint_hash_tracks_actual_bytes(self):
        first = sha256_file(self.checkpoint)
        self.assertEqual(first, hashlib.sha256(b"abc").hexdigest())
        self.checkpoint.write_bytes(b"abd")
        self.assertNotEqual(sha256_file(self.checkpoint), first)
        self.assertEqual(self.checkpoint.read_bytes(), b"abd")

    def test_centered_rank_validation_rejects_deficient_spectrum(self):
        # 只用已有全谱比例，不做 SVD。前 383 个非零方向不足以支持 R=384。
        result = {
            "layer_index": 8, "selected_R": 384, "N": 385, "D": 768,
            "basis": torch.empty((768, 384), dtype=torch.float32),
            "individual_ratio": [1.0 / 383] * 383 + [0.0] * 385,
        }
        with self.assertRaises(ValueError):
            _validate_pca_rank({"attention": result}, self.config)
        result["individual_ratio"] = [1.0 / 384] * 384 + [0.0] * 384
        _validate_pca_rank({"attention": result}, self.config)
        self.assertEqual(result["rank_validation"]["numerical_rank"], 384)

    def test_loader_rechecks_inputs_and_preserves_sample_order(self):
        loader, images = _loader()
        list(loader)
        expected = dict(loader.last_pass)
        list(loader)
        self.assertTrue(expected["complete"])
        self.assertEqual(loader.last_pass, expected)
        self.assertEqual(loader.completed_passes, 2)
        images[0, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            list(loader)
        reordered, _ = _loader(order=[1, 0, 2, 3])
        with self.assertRaises(ValueError):
            list(reordered)

    def test_smoke_uses_real_attention_and_cleans_hooks_for_both_layouts(self):
        for batch_first in (True, False):
            with self.subTest(batch_first=batch_first):
                encoder, head = _models(batch_first)
                loader, _ = _loader()
                report = run_smoke(
                    encoder, head, loader, layer_index=0, expected_width=4,
                    expected_num_classes=3,
                    class_mapping_status={"status": "NOT VERIFIED", "reason": "synthetic labels"},
                )
                self.assertEqual(report["num_batches"], 1)
                self.assertEqual(report["num_samples"], 2)
                self.assertEqual(report["logits"]["shape"], [2, 3])
                self.assertEqual(report["class_mapping_status"]["status"], "NOT VERIFIED")
                self.assertFalse(report["semantic_mapping_independently_checked_by_smoke"])
                self.assertFalse(report["pca_fitted"])
                self.assertEqual(report["optimizer_updates"], 0)
                self.assertGreater(report["mean_ce"], 0)
                for name in ("attention", "mlp"):
                    self.assertEqual(report["modules"][name]["hook_triggers"], 1)
                    self.assertEqual(report["modules"][name]["cls"]["shape"], [2, 4])
                    self.assertEqual(report["modules"][name]["batch_first"], batch_first)
                self.assertEqual(report["modules"]["attention"]["output"]["type"], "tuple")
                self.assertEqual(report["modules"]["attention"]["output"]["elements"][1]["type"], "NoneType")
                self.assertTrue(all(not module._forward_hooks for module in encoder.modules()))

    def test_smoke_cleans_hooks_when_observer_rejects_shape(self):
        encoder, head = _models()
        loader, _ = _loader()
        with self.assertRaises(ValueError):
            run_smoke(
                encoder, head, loader, layer_index=0, expected_width=5,
                expected_num_classes=3, class_mapping_status="NOT VERIFIED",
            )
        self.assertTrue(all(not module._forward_hooks for module in encoder.modules()))


if __name__ == "__main__":
    unittest.main()
