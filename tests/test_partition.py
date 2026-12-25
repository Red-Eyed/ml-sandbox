import itertools
import unittest

from task_language_lab.partition import (
    Instruction,
    Operation,
    allowed_lengths,
    allowed_operations,
    canonicalize,
    encode,
    execute,
    pointer_distances,
)
from task_language_lab.partition_benchmark import Config, measure


class PartitionTests(unittest.TestCase):
    def test_exhaustive_roundtrip(self):
        for size in range(7):
            for labels in itertools.product((None, 0, 1, 2), repeat=size):
                for max_run in (1, 2, 4):
                    program = encode(labels, max_run)
                    decoded = execute(program, size, max_run)
                    self.assertEqual(decoded, canonicalize(labels))
                    self.assertEqual(encode(decoded, max_run), program)

    def test_example_and_pointer_distance(self):
        labels = [17, 17, 17, 90, 90, None, 17, 17]
        program = encode(labels, max_run=8)
        self.assertEqual(
            program,
            [
                Instruction(Operation.NEW, 3),
                Instruction(Operation.NEW, 2),
                Instruction(Operation.HOLD),
                Instruction(Operation.JOIN, 2, 0),
            ],
        )
        self.assertEqual(pointer_distances(program), [6])

    def test_split_runs(self):
        program = encode([7] * 9, max_run=4)
        self.assertEqual(
            program,
            [
                Instruction(Operation.NEW, 4),
                Instruction(Operation.JOIN, 4, 0),
                Instruction(Operation.JOIN, 1, 0),
            ],
        )

    def test_invalid_programs(self):
        for program, size, max_run in (
            ([Instruction(Operation.JOIN, 1, 0)], 1, 1),
            ([Instruction(Operation.NEW, 0)], 1, 1),
            ([Instruction(Operation.NEW, 1.0)], 1, 1),
            ([Instruction(Operation.NEW), Instruction(Operation.JOIN, 1, 0.0)], 2, 1),
            ([Instruction(Operation.NEW, 2)], 1, 2),
            ([Instruction(Operation.NEW, 2)], 2, 1),
            ([Instruction(Operation.HOLD, 1, 1)], 1, 1),
            ([Instruction(Operation.NEW, 1, 0)], 1, 1),
            ([Instruction(Operation.NEW)], 2, 1),
            ([Instruction(Operation.NEW), Instruction(Operation.NEW)], 1, 1),
            ([Instruction(Operation.NEW), Instruction(Operation.JOIN, 1, 1)], 2, 1),
        ):
            with self.subTest(program=program):
                with self.assertRaises(ValueError):
                    execute(program, size, max_run)

    def test_masks(self):
        self.assertEqual(allowed_operations(0, 0), ())
        self.assertNotIn(Operation.JOIN, allowed_operations(3, 0))
        self.assertIn(Operation.JOIN, allowed_operations(3, 1))
        self.assertEqual(list(allowed_lengths(2, 4)), [1, 2])

    def test_rle_never_increases_instruction_count(self):
        for labels in itertools.product((None, 0, 1), repeat=6):
            self.assertLessEqual(len(encode(labels, 4)), len(encode(labels, 1)))

    def test_benchmark_is_reproducible(self):
        config = Config(nodes=40, samples=3)
        result = measure(config, [1, 4])
        self.assertEqual(result, measure(config, [1, 4]))
        for entry in result["results"]:
            self.assertEqual(entry["exact_roundtrip_rate"], 1.0)
            if entry["max_run"] == 1:
                self.assertEqual(entry["nodes_per_action"], 1.0)


if __name__ == "__main__":
    unittest.main()
