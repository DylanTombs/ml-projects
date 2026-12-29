"""Turn a chess position into 64 numbers, always seen from the side that is about to move."""

import chess
import numpy as np

EMPTY, EN_PASSANT, MY_CASTLE_ROOK, THEIR_CASTLE_ROOK = 0, 13, 14, 15
KINDS = 16
PIECES = {letter: i + 1 for i, letter in enumerate("PNBRQK")}
CASTLE_CORNERS = {"K": 7, "Q": 0, "k": 63, "q": 56}
CASTLES = {(4, 7): 6, (4, 0): 2, (60, 63): 62, (60, 56): 58}
FLIP = 56  # square ^ 56 swaps rank 1 with rank 8


def square(name: str) -> int:
    return ord(name[0]) - 97 + 8 * (int(name[1]) - 1)


def encode_fen(fen: str) -> np.ndarray:
    """0 empty, 1-6 my pieces, 7-12 theirs, 13 en passant square, 14/15 rooks that can still castle."""
    placement, turn, castling, passant = fen.split()[:4]
    white = turn == "w"
    flip = 0 if white else FLIP
    cells = np.zeros(64, dtype=np.uint8)
    for down, row in enumerate(placement.split("/")):
        at = 8 * (7 - down)
        for letter in row:
            if letter.isdigit():
                at += int(letter)
                continue
            mine = letter.isupper() == white
            cells[at ^ flip] = PIECES[letter.upper()] + (0 if mine else 6)
            at += 1
    for right in castling:
        if right in CASTLE_CORNERS:
            mine = right.isupper() == white
            cells[CASTLE_CORNERS[right] ^ flip] = MY_CASTLE_ROOK if mine else THEIR_CASTLE_ROOK
    if passant != "-":
        cells[square(passant) ^ flip] = EN_PASSANT
    return cells


def move_index(start: int, end: int, white: bool) -> int:
    """One of 64 x 64 from-to pairs, seen from the side to move."""
    flip = 0 if white else FLIP
    return (start ^ flip) * 64 + (end ^ flip)


def read_move(uci: str, fen: str) -> int:
    """Lichess writes castling as the king taking its own rook, so turn that into the normal king move."""
    white = fen.split()[1] == "w"
    start, end = square(uci[:2]), square(uci[2:4])
    if (start, end) in CASTLES:
        cells, flip = encode_fen(fen), 0 if white else FLIP
        if cells[start ^ flip] == PIECES["K"] and cells[end ^ flip] in (PIECES["R"], MY_CASTLE_ROOK):
            end = CASTLES[(start, end)]
    return move_index(start, end, white)


def legal_moves(board: chess.Board) -> list[tuple[chess.Move, int]]:
    """Every legal move with its index. Pawns always promote to a queen."""
    return [
        (move, move_index(move.from_square, move.to_square, board.turn))
        for move in board.legal_moves
        if move.promotion in (None, chess.QUEEN)
    ]
