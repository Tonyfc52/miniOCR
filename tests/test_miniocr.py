import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_merge_ocr_lines():
    """Load merge_ocr_lines from app.py without requiring a Qt display/install."""
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "merge_ocr_lines":
            module = ast.Module(body=[node], type_ignores=[])
            ns = {"List": list}
            exec(compile(module, str(ROOT / "app.py"), "exec"), ns)
            return ns["merge_ocr_lines"]
    raise AssertionError("merge_ocr_lines not found in app.py")


class TestMergeOcrLines(unittest.TestCase):
    def setUp(self):
        self.merge = _load_merge_ocr_lines()

    def test_chinese_lines_no_extra_space(self):
        self.assertEqual(
            self.merge(["第一行繁體中文", "第二行接續文字"]),
            "第一行繁體中文第二行接續文字",
        )

    def test_english_lines_insert_space(self):
        self.assertEqual(
            self.merge(["Hello", "world", "2026"]),
            "Hello world 2026",
        )

    def test_mixed_cjk_and_english(self):
        self.assertEqual(
            self.merge(["使用MiniOCR", "辨識PDF", "files", "很快"]),
            "使用MiniOCR辨識PDF files很快",
        )

    def test_empty_and_whitespace_lines_safe(self):
        self.assertEqual(
            self.merge(["", "   ", "第一行", "", "第二行", "  "]),
            "第一行第二行",
        )


class TestOcrEngineLogic(unittest.TestCase):
    def test_strip_ranges_and_reading_order(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")

        import ocr_engine

        # Short image -> single strip
        self.assertEqual(ocr_engine._strip_ranges(300, 960), [(0, 300)])

        # Tall image -> overlapping strips covering full height
        ranges = ocr_engine._strip_ranges(2000, 960)
        self.assertGreater(len(ranges), 1)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], 2000)
        for (_, y1), (next_y0, _) in zip(ranges, ranges[1:]):
            self.assertEqual(y1 - next_y0, ocr_engine.STRIP_OVERLAP)

        # Reading order: same line sorted left-to-right, lines sorted top-to-bottom
        b_right = np.array([[100, 10], [180, 10], [180, 30], [100, 30]], dtype=np.float32)
        b_left = np.array([[10, 12], [80, 12], [80, 32], [10, 32]], dtype=np.float32)
        b_next = np.array([[10, 60], [120, 60], [120, 80], [10, 80]], dtype=np.float32)
        ordered = ocr_engine._sort_reading_order([
            (b_next, "line2", 0.9),
            (b_right, "right", 0.9),
            (b_left, "left", 0.9),
        ])
        self.assertEqual([t for _, t, _ in ordered], ["left", "right", "line2"])


if __name__ == "__main__":
    unittest.main()
