"""python -m chess_ai.data: download positions that Stockfish has already scored, from Lichess's free database."""

import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
import requests
import zstandard

from .board import encode_fen, read_move

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
FILE = Path("data/positions.npz")
WIN_CURVE = 0.00368208  # Lichess's own formula for turning centipawns into winning chances


def winning_chances(pv: dict, white: bool) -> float:
    """-1 lost, 0 even, 1 won, for the side to move."""
    if "mate" in pv:
        score = 1.0 if pv["mate"] > 0 else -1.0
    else:
        score = 2 / (1 + math.exp(-WIN_CURVE * max(-2000, min(2000, pv["cp"])))) - 1
    return score if white else -score


def read_position(line: str) -> tuple[np.ndarray, int, float]:
    entry = json.loads(line)
    fen = entry["fen"]
    best = max(entry["evals"], key=lambda e: e["depth"])["pvs"][0]
    return encode_fen(fen), read_move(best["line"].split(" ", 1)[0], fen), winning_chances(best, fen.split()[1] == "w")


def download(count: int) -> None:
    """Reads the 22 GB file as a stream and stops once it has enough, so only a slice is ever downloaded."""
    boards, moves = np.zeros((count, 64), np.uint8), np.zeros(count, np.int16)
    values, found = np.zeros(count, np.float32), 0
    with requests.get(URL, stream=True, timeout=60) as reply:
        reply.raise_for_status()
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(reply.raw), encoding="utf-8")
        for line in text:
            try:
                boards[found], moves[found], values[found] = read_position(line)
            except (KeyError, IndexError, ValueError):
                continue  # a few entries have no best move
            found += 1
            if found % 100_000 == 0:
                print(f"{found:,} positions", flush=True)
            if found == count:
                break
    FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(FILE, boards=boards[:found], moves=moves[:found], values=values[:found])
    print(f"Saved {found:,} positions to {FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=int, default=2_000_000)
    download(parser.parse_args().positions)
