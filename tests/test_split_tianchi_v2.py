import sys
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import split_tianchi_v2 as splitter


class SplitTianchiV2Tests(unittest.TestCase):
    def test_validation_quota_keeps_training_samples(self):
        self.assertEqual(splitter.validation_quota(11, 0.2), 3)
        self.assertEqual(splitter.validation_quota(100, 0.2), 20)

    def test_assign_split_preserves_normal_ratio_and_rare_classes(self):
        records = []
        for index in range(100):
            if index < 40:
                records.append(
                    {
                        "stem": f"normal_{index}",
                        "classes": [],
                        "n_boxes": 0,
                    }
                )
            elif index < 50:
                records.append(
                    {
                        "stem": f"rare_{index}",
                        "classes": [1],
                        "n_boxes": 1,
                    }
                )
            else:
                records.append(
                    {
                        "stem": f"common_{index}",
                        "classes": [2],
                        "n_boxes": 1,
                    }
                )

        assigned, val_counts = splitter.assign_split(records, 0.2, 42)
        self.assertEqual(len(assigned), 20)
        normal_in_val = sum(not records[index]["classes"] for index in assigned)
        self.assertEqual(normal_in_val, 7)
        self.assertGreaterEqual(val_counts[1], 2)
        self.assertGreaterEqual(val_counts[2], 2)

        train_counts = Counter()
        for index, record in enumerate(records):
            if index not in assigned:
                train_counts.update(record["classes"])
        self.assertGreaterEqual(train_counts[1], 5)


if __name__ == "__main__":
    unittest.main()
