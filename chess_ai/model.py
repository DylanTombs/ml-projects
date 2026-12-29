"""A small neural network that looks at the 64 squares and answers two things: what to play, and who is winning."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .board import KINDS

WEIGHTS = Path("weights/chess.pt")


@dataclass(frozen=True)
class Size:
    width: int = 96
    layers: int = 8


class Block(nn.Module):
    """Each square looks at its neighbours, twice. Stack enough of these and every square sees the whole board."""

    def __init__(self, width: int):
        super().__init__()
        self.look = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return F.relu(x + self.look(x))


class ChessNet(nn.Module):
    def __init__(self, size: Size = Size()):
        super().__init__()
        self.size = size
        self.piece = nn.Embedding(KINDS, size.width)
        self.place = nn.Parameter(torch.randn(64, size.width) * 0.02)
        self.blocks = nn.Sequential(*(Block(size.width) for _ in range(size.layers)))
        self.start, self.end = nn.Linear(size.width, 128), nn.Linear(size.width, 128)
        self.winner = nn.Sequential(nn.Linear(size.width, 128), nn.ReLU(), nn.Linear(128, 1), nn.Tanh())

    def forward(self, boards):
        x = (self.piece(boards) + self.place).transpose(1, 2).reshape(-1, self.size.width, 8, 8)
        x = self.blocks(x).flatten(2).transpose(1, 2)
        # Score every pair of squares: how good is it to move from here to there?
        moves = self.start(x) @ self.end(x).transpose(1, 2) / 128**0.5
        return moves.flatten(1), self.winner(x.mean(1)).squeeze(-1)


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def save(model: ChessNet, path: Path = WEIGHTS) -> None:
    path.parent.mkdir(exist_ok=True)
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    small = {k: v.half() if v.is_floating_point() else v for k, v in weights.items()}
    torch.save({"size": asdict(model.size), "weights": small}, path)


def load(path: Path = WEIGHTS, device: str | None = None) -> ChessNet:
    if not Path(path).exists():
        raise SystemExit(f"No trained model at {path}. Run: python -m chess_ai.train")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = ChessNet(Size(**saved["size"]))
    model.load_state_dict(saved["weights"])
    return model.float().to(device or best_device()).eval()
