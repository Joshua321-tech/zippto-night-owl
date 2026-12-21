import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from analysis import (
    ROOT,
    _allocate_night_store_costs,
    _parse_ist_timestamps,
    _read_csv,
    load_and_clean,
)


class AnalysisTests(unittest.TestCase):
    def test_source_csv_can_be_read_from_dataset_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "dataset.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("sample.csv", "value\n42\n")

            frame = _read_csv(Path(directory), "sample.csv")

        self.assertEqual(frame["value"].tolist(), [42])

    def test_mixed_timestamps_are_normalized_to_ist_before_windowing(self):
        values = pd.Series([
            "2026-09-27T18:30:00Z",
            "2026-09-28 00:00:00",
        ])

        parsed, utc_mask = _parse_ist_timestamps(values)

        self.assertEqual(parsed.iloc[0], pd.Timestamp("2026-09-28 00:00:00"))
        self.assertEqual(parsed.iloc[0], parsed.iloc[1])
        self.assertEqual(utc_mask.tolist(), [True, False])

    def test_zero_order_store_night_cost_is_included_and_reconciles(self):
        rows = pd.DataFrame([
            {
                "order_id": "O1",
                "store_id": "S1",
                "city": "Bengaluru",
                "order_date": "2026-09-28",
                "week_start": "2026-09-28",
                "is_since_launch": True,
                "is_night": True,
                "night_store_cost_allocated": 0.0,
                "zero_night_store_cost": 0.0,
            },
            {
                "order_id": "O2",
                "store_id": "S1",
                "city": "Bengaluru",
                "order_date": "2026-09-29",
                "week_start": "2026-09-28",
                "is_since_launch": True,
                "is_night": False,
                "night_store_cost_allocated": 0.0,
                "zero_night_store_cost": 0.0,
            },
        ])
        stores = pd.DataFrame([
            {"store_id": "S1", "city": "Bengaluru", "night_enabled": True}
        ])

        store_nights, allocated = _allocate_night_store_costs(rows, stores, 2300.0)

        self.assertEqual(len(store_nights), 2)
        self.assertEqual(store_nights["fixed_cost"].sum(), 4600.0)
        self.assertEqual(
            allocated.loc[allocated["is_night"], "night_store_cost_allocated"].sum(),
            4600.0,
        )
        self.assertEqual(store_nights["unallocated_cost"].sum(), 0.0)

    def test_dataset_cleaning_counts_and_delivered_population(self):
        delivered, context = load_and_clean(ROOT)

        self.assertEqual(context["metadata"]["raw_rows"], 340249)
        self.assertEqual(context["metadata"]["duplicate_rows_removed"], 3702)
        self.assertEqual(context["metadata"]["exact_duplicate_rows"], 1133)
        self.assertEqual(context["metadata"]["utc_rows"], 102224)
        self.assertEqual(context["metadata"]["city_rows_normalized"], 102359)
        self.assertEqual(len(delivered), 316981)
        self.assertTrue(delivered["order_id"].is_unique)
        self.assertTrue(delivered["status"].eq("DELIVERED").all())
        self.assertFalse(delivered["is_test"].astype(bool).any())
        self.assertEqual(context["metadata"]["unmatched_refund_rows"], 0)
        self.assertAlmostEqual(
            delivered.loc[delivered["is_since_launch"], "night_store_cost_allocated"].sum(),
            context["metadata"]["night_store_cost_total"],
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
