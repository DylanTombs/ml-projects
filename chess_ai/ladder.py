"""python -m chess_ai.ladder: play Stockfish at rising strength until it beats you."""

import argparse
import json
import random
import shutil
from pathlib import Path

import chess
import chess.engine

from .model import WEIGHTS, load
from .search import think

RUNGS = range(1320, 3191, 150)
RESULTS = Path("data/ladder.json")
TOO_LONG = 200  # half-moves before a game is called a draw
OPENING = 4  # random half-moves, so no two games are the same


def find_stockfish(given: str | None) -> str:
    local = (p for p in Path("engines").rglob("stockfish*") if p.is_file() and p.stat().st_size > 10_000_000)
    path = given or shutil.which("stockfish") or next(local, None)
    if not path:
        raise SystemExit("Stockfish isn't installed. Get it from stockfishchess.org/download, then add --stockfish PATH")
    return str(path)


def opening(seed: int) -> chess.Board:
    chance, board = random.Random(seed), chess.Board()
    for _ in range(OPENING):
        board.push(chance.choice(list(board.legal_moves)))
    return board if not board.is_game_over() else opening(seed + 10_000)


def play(model, stockfish, thoughts: int, we_are_white: bool, seed: int) -> tuple[float, chess.Board]:
    """1 for a win, 0.5 for a draw, 0 for a loss."""
    board = opening(seed)
    while not board.is_game_over(claim_draw=True) and board.ply() < TOO_LONG:
        if board.turn == we_are_white:
            board.push_uci(think(model, board, thoughts)[0].move)
        else:
            board.push(stockfish.play(board, chess.engine.Limit(time=0.05)).move)
    result = board.result(claim_draw=True)
    if result not in ("1-0", "0-1"):
        return 0.5, board
    return float((result == "1-0") == we_are_white), board


def climb(model, path: str, thoughts: int, games: int) -> list[dict]:
    rungs = []
    with chess.engine.SimpleEngine.popen_uci(path) as stockfish:
        for level in RUNGS:
            stockfish.configure({"UCI_LimitStrength": True, "UCI_Elo": level, "Threads": 1})
            # Each opening is played twice, once with each colour
            scores = [play(model, stockfish, thoughts, g % 2 == 0, g // 2)[0] for g in range(games)]
            beaten = sum(scores) > games / 2
            rungs = [*rungs, {"level": level, "score": sum(scores), "games": games, "beaten": beaten}]
            print(f"Stockfish {level}: {sum(scores):g} out of {games}  {'beaten' if beaten else 'not beaten'}", flush=True)
            if not beaten:
                break
    return rungs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stockfish", help="where Stockfish is, if it isn't found on its own")
    parser.add_argument("--thoughts", type=int, default=200, help="positions to look at before each move")
    parser.add_argument("--games", type=int, default=10, help="games on each rung")
    parser.add_argument("--model", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    rungs = climb(load(args.model), find_stockfish(args.stockfish), args.thoughts, args.games)
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"thoughts": args.thoughts, "rungs": rungs}, indent=2))
