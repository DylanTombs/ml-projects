"""python -m chess_ai.train: teach the model to pick the move Stockfish would."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import FILE
from .model import WEIGHTS, ChessNet, Size, best_device, save

HELD_BACK = 10_000


def batch(data, rows, device):
    boards = torch.from_numpy(data["boards"][rows].astype(np.int64)).to(device)
    moves = torch.from_numpy(data["moves"][rows].astype(np.int64)).to(device)
    return boards, moves, torch.from_numpy(data["values"][rows]).to(device)


@torch.no_grad()
def check(model, data, device) -> tuple[float, float]:
    """How often it picks Stockfish's move, and how far off it is on who's winning, on unseen positions."""
    model.eval()
    right, off = 0, 0.0
    for start in range(0, HELD_BACK, 1000):
        boards, moves, values = batch(data, np.arange(start, start + 1000), device)
        scores, winner = model(boards)
        right += (scores.argmax(1) == moves).sum().item()
        off += (winner - values).abs().sum().item()
    model.train()
    return right / HELD_BACK, off / HELD_BACK


def train(minutes: float, size: Size, batch_size: int, rate: float, out: Path) -> None:
    if not FILE.exists():
        raise SystemExit("No positions yet. Run: python -m chess_ai.data")
    device = best_device()
    data = dict(np.load(FILE))
    model = ChessNet(size).to(device)
    learner = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}, {len(data['moves']):,} positions")
    order, began, step, checked = np.random.default_rng(0), time.time(), 0, 0.0
    while (spent := (time.time() - began) / 60) < minutes:
        rows = order.integers(HELD_BACK, len(data["moves"]), batch_size)
        for group in learner.param_groups:
            group["lr"] = rate * min(1, (step + 1) / 500) * (0.02 + 0.98 * (1 + math.cos(math.pi * spent / minutes)) / 2)
        boards, moves, values = batch(data, rows, device)
        scores, winner = model(boards)
        loss = F.cross_entropy(scores, moves) + F.mse_loss(winner, values)
        learner.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        learner.step()
        step += 1
        if spent - checked >= min(1, minutes / 5):
            checked = spent
            same, off = check(model, data, device)
            print(f"{spent:5.1f} min  step {step:6,}  same move as Stockfish {same:.1%}  winner off by {off:.3f}", flush=True)
            save(model, out)
    same, off = check(model, data, device)
    save(model, out)
    print(f"Done: same move as Stockfish {same:.1%}, winner off by {off:.3f}. Saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    a = parser.parse_args()
    train(a.minutes, Size(a.width, a.layers), a.batch, a.rate, a.out)
