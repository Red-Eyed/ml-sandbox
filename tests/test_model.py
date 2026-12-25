"""A tiny forward/backward/inference smoke test when PyTorch is installed."""
import importlib.util
import unittest


@unittest.skipUnless(
    all(importlib.util.find_spec(x) for x in ("torch", "einops")),
    "PyTorch and einops are not installed",
)
class ModelTests(unittest.TestCase):
    def test_train_and_generate(self):
        import torch
        from torch.utils.data import DataLoader

        from task_language_lab.data import DataConfig
        from task_language_lab.languages import Grid, LANGUAGES
        from task_language_lab.model import Detector, ModelConfig
        from task_language_lab.train import (
            TextDataset, collate, generate, train_epoch,
        )

        grid = Grid(6, 4, 2)
        data = DataConfig(grid=grid, cell_px=4, max_objects=2)
        device = torch.device("cpu")
        for factory in LANGUAGES.values():
            language = factory(grid)
            dataset = TextDataset(data, language, 2, 42, 0)
            loader = DataLoader(dataset, batch_size=2, collate_fn=collate)
            model = Detector(
                grid, data.cell_px, language.vocab_size,
                ModelConfig(d_model=16, heads=2, max_tokens=20),
            )
            optimizer = torch.optim.AdamW(model.parameters())
            self.assertGreater(train_epoch(model, loader, optimizer, device), 0)
            model.eval()
            images, _, _ = next(iter(loader))
            ids = generate(model, images, language, 20, constrained=True)
            self.assertEqual(len(ids), len(images))
            for sequence in ids:
                for i in range(1, len(sequence)):
                    self.assertIn(
                        sequence[i], language.allowed_next(sequence[:i])
                    )
