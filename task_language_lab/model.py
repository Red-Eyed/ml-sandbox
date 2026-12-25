"""Small encoder-decoder transformer shared by all dialects."""
from dataclasses import dataclass

from einops import rearrange
import torch
from torch import Tensor, nn

from .languages import Grid


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 64
    heads: int = 4
    encoder_layers: int = 1
    decoder_layers: int = 2
    dropout: float = 0.0
    ff_multiplier: int = 2
    max_tokens: int = 180


class Detector(nn.Module):
    def __init__(
        self, grid: Grid, cell_px: int, vocab_size: int, config: ModelConfig
    ) -> None:
        super().__init__()
        d = config.d_model
        self.backbone = nn.Sequential(
            nn.Conv2d(1, d // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(d // 2, d, cell_px, stride=cell_px),
        )
        self.image_pos = nn.Parameter(
            torch.randn(grid.height * grid.width, d) * 0.02
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, config.heads, d * config.ff_multiplier, config.dropout,
                batch_first=True, norm_first=True,
            ),
            config.encoder_layers,
            enable_nested_tensor=False,
        )
        self.token_embedding = nn.Embedding(vocab_size, d)
        self.token_pos = nn.Embedding(config.max_tokens, d)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d, config.heads, d * config.ff_multiplier, config.dropout,
                batch_first=True, norm_first=True,
            ),
            config.decoder_layers,
        )
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, vocab_size))

    def encode(self, image: Tensor) -> Tensor:
        features = rearrange(self.backbone(image), "b c h w -> b (h w) c")
        return self.encoder(features + self.image_pos)

    def decode(self, tokens: Tensor, memory: Tensor) -> Tensor:
        positions = torch.arange(tokens.size(1), device=tokens.device)
        inputs = self.token_embedding(tokens) + self.token_pos(positions)
        causal = torch.ones(
            (tokens.size(1), tokens.size(1)), dtype=torch.bool,
            device=tokens.device,
        ).triu(1)
        # Padding is only on the right; causal attention masks future padding.
        return self.head(self.decoder(inputs, memory, tgt_mask=causal))

    def forward(self, image: Tensor, tokens: Tensor) -> Tensor:
        return self.decode(tokens, self.encode(image))
