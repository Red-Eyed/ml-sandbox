import unittest

from task_language_lab.data import DataConfig, generate_sample, sample_boxes
from task_language_lab.languages import (
    Box, Grid, LANGUAGES, Token, canonical_order, square_trace,
)
from task_language_lab.metrics import DetectionCounts, iou, match_count


class LanguageTests(unittest.TestCase):
    def test_exact_roundtrip_and_grammar(self):
        grid = Grid(10, 8, 3)
        for name, factory in LANGUAGES.items():
            language = factory(grid)
            with self.subTest(language=name):
                for x in range(grid.width):
                    for y in range(grid.height):
                        for h in range(1, grid.max_side + 1):
                            for w in range(h, grid.width - x + 1):
                                box = Box(x, y, x + w, y + h)
                                if not grid.supports(box):
                                    continue
                                ids = language.encode([box])
                                decoded = language.decode(ids)
                                self.assertTrue(decoded.valid)
                                self.assertEqual(decoded.boxes, (box,))
                                for i in range(1, len(ids)):
                                    self.assertIn(
                                        ids[i], language.allowed_next(ids[:i])
                                    )

    def test_multiple_objects_and_empty(self):
        config = DataConfig()
        for factory in LANGUAGES.values():
            language = factory(config.grid)
            self.assertTrue(language.decode(language.encode([])).valid)
            self.assertEqual(
                language.allowed_next([Token.BOS, Token.EOS, Token.PAD]),
                [Token.PAD],
            )
            for i in range(100):
                boxes = sample_boxes(config, i)
                prediction = language.decode(language.encode(boxes))
                self.assertTrue(prediction.valid)
                self.assertEqual(list(prediction.boxes), canonical_order(boxes))

    def test_bad_sequences(self):
        for factory in LANGUAGES.values():
            language = factory(Grid())
            for ids in (
                [],
                [Token.BOS, Token.OPEN, Token.CLOSE, Token.EOS],
                [Token.BOS, Token.OPEN, Token.EOS],
                [Token.BOS, Token.EOS, Token.OPEN],
                [Token.BOS],
            ):
                self.assertFalse(language.decode(ids).valid)
            prefix = language.encode([Box(0, 0, 4, 2)])[:-1]
            self.assertFalse(language.decode(prefix).valid)
            self.assertEqual(language.decode(prefix).boxes, (Box(0, 0, 4, 2),))

    def test_square_trace_overlaps_at_end(self):
        self.assertEqual(
            square_trace(Box(2, 1, 9, 4)),
            [Box(2, 1, 5, 4), Box(5, 1, 8, 4), Box(6, 1, 9, 4)],
        )

    def test_dataset_repeatability(self):
        import numpy as np

        a, boxes_a = generate_sample(DataConfig(), 27)
        b, boxes_b = generate_sample(DataConfig(), 27)
        self.assertEqual(boxes_a, boxes_b)
        self.assertTrue(np.array_equal(a, b))


class MetricTests(unittest.TestCase):
    def test_duplicate_is_false_positive(self):
        a = Box(0, 0, 4, 2)
        b = Box(6, 2, 8, 4)
        self.assertEqual(iou(a, b), 0.0)
        self.assertEqual(match_count([a, a, b], [a, b], 0.5), 2)
        counts = DetectionCounts()
        counts.add([a, a, b], [a, b], 0.5)
        self.assertEqual((counts.tp, counts.fp, counts.fn), (2, 1, 0))


if __name__ == "__main__":
    unittest.main()
