"""python -m chess_ai.play: play against your model in the browser and see what it's thinking."""

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess

from .model import WEIGHTS, load
from .search import think

PAGE = Path(__file__).parent / "board.html"
MOST_THOUGHTS = 2000
SHOWN = 4


def replay(moves: list[str]) -> chess.Board:
    board = chess.Board()
    for move in moves:
        board.push_uci(move)  # raises ValueError if it isn't legal
    return board


def describe(board: chess.Board) -> dict:
    over = board.outcome(claim_draw=True)
    return {
        "fen": board.board_fen(),
        "white": board.turn,
        "legal": [] if over else [m.uci() for m in board.legal_moves if m.promotion in (None, chess.QUEEN)],
        "check": chess.square_name(board.king(board.turn)) if board.is_check() else None,
        "over": None if not over else ("Draw" if over.winner is None else f"{'White' if over.winner else 'Black'} wins"),
    }


def answer(model, lock, asked: dict) -> dict:
    board = replay([str(m) for m in asked.get("moves", [])][:600])
    if not asked.get("think") or board.is_game_over(claim_draw=True):
        return describe(board)
    thoughts = max(0, min(MOST_THOUGHTS, int(asked.get("thoughts", 200))))
    with lock:
        ideas = think(model, board, thoughts)
    shown = [{"move": i.move, "share": round(i.share, 3), "score": round(i.score, 3)} for i in ideas[:SHOWN]]
    return {**describe(board), "ideas": shown}


def handler(model):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, kind: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
            else:
                self.reply(404, "text/plain", b"Not found")

        def do_POST(self):
            try:
                size = min(int(self.headers.get("Content-Length", 0)), 20_000)
                result, code = answer(model, lock, json.loads(self.rfile.read(size))), 200
            except (ValueError, TypeError, AttributeError) as problem:
                result, code = {"error": f"That didn't work: {problem}"}, 400
            self.reply(code, "application/json", json.dumps(result).encode())

        def log_message(self, *_):
            pass

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--model", type=Path, default=WEIGHTS)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(load(args.model)))
    address = f"http://127.0.0.1:{args.port}"
    print(f"Playing at {address}. Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
