"""작은 텍스처 묶음에서 비교표 형식과 재현성을 확인한다."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mono_damage_study import format_table, run_study


class MonoDamageStudyTest(unittest.TestCase):
    def test_table_is_reproducible_for_one_product(self):
        settings = dict(products=(7,), exposures=(0.8,), strengths=(1,), repeats=1, normal_repeats=1)
        first = run_study(workers=2, **settings)
        second = run_study(workers=2, **settings)
        self.assertEqual(first, second)

        header, separator, *rows = format_table(first).splitlines()
        self.assertIn("| 정상 오검 |", header)
        self.assertIn("| 전체 검출 |", header)
        self.assertTrue(separator.startswith("| ---"))
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertTrue(row.startswith("| 0.8배 | 약함 |"))
            cells = row.split("|")[1:-1]
            self.assertEqual(len(cells), 10)
            for cell in (cells[4], *cells[6:9]):
                self.assertIn("/2 (", cell)
            self.assertIn("/6 (", cells[9])
