"""Host C 上运行的微型数据契约测试；不读取 WILDS 数据或模型。"""

import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from src.analysis.data import VerifiedSequentialLoader, write_sample_records
from src.analysis.loss_evaluation import _hash_tensor


class _Batches:
    def __init__(self, batches):
        self.batches = batches
        self.dataset = []

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def _fixture(two_batches=True):
    records = [
        {"sample_id": f"image-{index}", "global_index": index + 10,
         "y": index % 2, "split": "id_val", "filename": f"image-{index}.jpg"}
        for index in range(3 if two_batches else 2)
    ]
    batches = []
    for start in range(0, len(records), 2):
        selected = records[start:start + 2]
        count = len(selected)
        batches.append({
            "images": torch.arange(count * 12, dtype=torch.float32).reshape(count, 3, 2, 2),
            "labels": torch.tensor([row["y"] for row in selected], dtype=torch.int64),
            "sample_ids": [row["sample_id"] for row in selected],
            "global_indices": torch.tensor([row["global_index"] for row in selected]),
        })
    source = _Batches(batches)
    return VerifiedSequentialLoader(source, records, "id_val"), source, records


class DataIntegrityTests(unittest.TestCase):
    def test_full_pass_hash_matches_ce_input_hash_and_repeat(self):
        loader, source, _ = _fixture()
        list(loader)
        digest = hashlib.sha256()
        for batch in source.batches:
            _hash_tensor(digest, "images", batch["images"])
            _hash_tensor(digest, "labels", batch["labels"])
        self.assertEqual(loader.last_pass["input_hash"], digest.hexdigest())
        self.assertEqual(loader.last_pass["num_samples"], 3)
        self.assertEqual(loader.last_pass["num_batches"], 2)
        self.assertTrue(loader.last_pass["complete"])
        expected = dict(loader.last_pass)
        list(loader)
        self.assertEqual(loader.last_pass, expected)
        self.assertEqual(loader.completed_passes, 2)

    def test_changed_input_rejected_on_later_pass(self):
        loader, source, _ = _fixture()
        list(loader)
        source.batches[0]["images"][0, 0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, "首次完整遍历"):
            list(loader)
        self.assertEqual(loader.completed_passes, 1)

    def test_id_order_rejected_even_when_labels_do_not_change(self):
        loader, source, _ = _fixture()
        source.batches[0]["sample_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "样本 ID"):
            list(loader)

    def test_wrong_global_index_rejected(self):
        loader, source, _ = _fixture()
        source.batches[0]["global_indices"][0] = 999
        with self.assertRaisesRegex(ValueError, "全局索引"):
            list(loader)

    def test_wrong_label_rejected(self):
        loader, source, _ = _fixture()
        source.batches[0]["labels"][0] = 1
        with self.assertRaisesRegex(ValueError, "标签与固定样本清单"):
            list(loader)

    def test_partial_pass_does_not_claim_complete(self):
        loader, _, _ = _fixture()
        iterator = iter(loader)
        next(iterator)
        iterator.close()
        self.assertFalse(loader.last_pass["complete"])
        self.assertIsNone(loader.last_pass["input_hash"])
        self.assertIsNone(loader.first_pass)
        self.assertEqual(loader.completed_passes, 0)

    def test_one_batch_smoke_finalizes_before_yield(self):
        loader, _, _ = _fixture(two_batches=False)
        next(iter(loader))
        self.assertTrue(loader.last_pass["complete"])
        self.assertEqual(loader.last_pass["num_samples"], 2)
        self.assertEqual(loader.completed_passes, 1)

    def test_missing_final_batch_is_not_complete(self):
        loader, source, _ = _fixture()
        source.batches.pop()
        with self.assertRaisesRegex(ValueError, "全部样本"):
            list(loader)
        self.assertFalse(loader.last_pass["complete"])

    def test_sample_list_never_overwrites_existing_file(self):
        _, _, records = _fixture()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "samples.csv"
            write_sample_records(path, records)
            content = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_sample_records(path, records)
            self.assertEqual(path.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
