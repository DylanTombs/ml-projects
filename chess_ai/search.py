"""Think ahead: try the moves the model likes, look at what could follow, and spend more time on what works."""

import math
from dataclasses import dataclass, field

import chess
import numpy as np
import torch

from .board import encode_fen, legal_moves

CURIOSITY = 1.6  # higher tries more unusual moves
AT_ONCE = 16


@dataclass
class Node:
    prior: float
    visits: int = 0
    total: float = 0.0
    children: dict = field(default_factory=dict)

    @property
    def value(self) -> float:
        return self.total / self.visits if self.visits else 0.0


@dataclass(frozen=True)
class Idea:
    move: str
    share: float  # share of the thinking time
    score: float  # -1 losing, 1 winning, for the side to move


@torch.no_grad()
def ask(model, boards: list[chess.Board]) -> list[tuple[dict, float]]:
    """The model's first instinct on each board: how much it likes each legal move, and who is winning."""
    device = next(model.parameters()).device
    cells = np.stack([encode_fen(b.fen()) for b in boards]).astype(np.int64)
    scores, winners = (t.float().cpu().numpy() for t in model(torch.from_numpy(cells).to(device)))
    answers = []
    for board, row, winner in zip(boards, scores, winners):
        moves = legal_moves(board)
        liked = np.array([row[i] for _, i in moves])
        liked = np.exp(liked - liked.max())
        answers.append(({m: float(p) for (m, _), p in zip(moves, liked / liked.sum())}, float(winner)))
    return answers


def finished(board: chess.Board) -> float | None:
    """The result for the side to move, or None if the game goes on."""
    if board.is_checkmate():
        return -1.0
    drawn = board.is_stalemate() or board.is_insufficient_material() or board.is_repetition(2) or board.halfmove_clock >= 100
    return 0.0 if drawn else None


def pick(node: Node) -> tuple[chess.Move, Node]:
    """Balance moves that look good so far with moves that haven't had a proper look."""
    explore = CURIOSITY * math.sqrt(node.visits + 1)
    untried = node.value - 0.2

    def appeal(child: Node) -> float:
        known = -child.value if child.visits else untried
        return known + explore * child.prior / (1 + child.visits)

    return max(node.children.items(), key=lambda c: appeal(c[1]))


def walk(root: Node, board: chess.Board) -> tuple[list[Node], chess.Board]:
    path, node, board = [root], root, board.copy()
    while node.children:
        move, node = pick(node)
        board.push(move)
        path.append(node)
    return path, board


def record(path: list[Node], value: float) -> None:
    for node in reversed(path):
        node.total += value
        value = -value


def think(model, board: chess.Board, thoughts: int = 200) -> list[Idea]:
    """The best moves first. With 0 thoughts it plays on instinct alone."""
    instinct, winner = ask(model, [board])[0]
    if thoughts <= 0:
        ranked = sorted(instinct.items(), key=lambda m: -m[1])
        return [Idea(m.uci(), p, winner) for m, p in ranked]
    root = Node(1.0, 1, winner, {m: Node(p) for m, p in instinct.items()})
    while root.visits < thoughts:
        waiting = []
        for _ in range(min(AT_ONCE, thoughts)):
            path, leaf = walk(root, board)
            for node in path:
                node.visits += 1
            result = finished(leaf)
            if result is not None:
                record(path, result)
            elif any(path[-1] is other[-1] for other, _ in waiting):
                for node in path:
                    node.visits -= 1
                break
            else:
                waiting.append((path, leaf))
        if waiting:
            for (path, _), (liked, value) in zip(waiting, ask(model, [b for _, b in waiting])):
                path[-1].children = {m: Node(p) for m, p in liked.items()}
                record(path, value)
    ranked = sorted(root.children.items(), key=lambda c: -c[1].visits)
    tried = sum(n.visits for _, n in ranked)
    return [Idea(m.uci(), n.visits / tried, -n.value) for m, n in ranked]
