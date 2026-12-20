import sys
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from real_box_dielines import CONFIG, Spec, barcode_dimensions, make_net, model


class DielineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    def test_fold_spans_allow_for_stock_and_dust_flaps(self):
        for stock in (0, 0.4, 0.65):
            for product in self.config["products"]:
                with self.subTest(stock=stock, product=product):
                    net = make_net(Spec(product, "top"), self.config, stock)
                    length, width, height = net.size
                    _, _, hinge_to_hinge, top_span = net.panels["top"].rect
                    _, _, _, side_span = net.panels["side"].rect
                    self.assertAlmostEqual(hinge_to_hinge - 3 * stock, length)
                    self.assertAlmostEqual(top_span - stock, width)
                    self.assertAlmostEqual(side_span - stock, height)
                    self.assertAlmostEqual(net.panels["front"].rect[2], height)
                    self.assertAlmostEqual(net.panels["back"].rect[3], top_span)
                    self.assertIn(((0, top_span), (hinge_to_hinge, top_span)), net.folds)

    def test_ean13_check_digits_and_patterns(self):
        for product, check in enumerate("8529630741"):
            code, bars = model.ean13(product)
            self.assertEqual(code, f"2{product:011d}{check}")
            self.assertEqual(len(bars), 95)
            self.assertEqual((bars[:3], bars[45:50], bars[-3:]), ("101", "01010", "101"))

    def test_barcode_scale_uses_nominal_face_dimensions(self):
        for size, scale in [((40, 25), 1.0), ((30, 25), 0.8), ((29, 25), None), ((40, 16), None)]:
            self.assertEqual(model.barcode_scale(*size), scale)
        width, height, module = barcode_dimensions(0.8)
        self.assertAlmostEqual(width, 29.832)
        self.assertAlmostEqual(height, 17.056)
        self.assertAlmostEqual(module, 0.264)


if __name__ == "__main__":
    unittest.main()
