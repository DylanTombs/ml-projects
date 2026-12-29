import chess
import pytest

from chess_ai.board import encode_fen, legal_moves, move_index, read_move
from chess_ai.data import winning_chances
from chess_ai.model import ChessNet, Size
from chess_ai.search import think

TINY = ChessNet(Size(8, 1)).eval()


def test_black_sees_the_same_board_as_white():
    white = chess.Board("r3k2r/pp3ppp/2n5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq d6 0 1")
    assert (encode_fen(white.fen()) == encode_fen(white.mirror().fen())).all()


def test_start_position():
    cells = encode_fen(chess.STARTING_FEN)
    assert list(cells[:8]) == [14, 2, 3, 5, 6, 3, 2, 14]
    assert (cells[8:16] == 1).all() and (cells[48:56] == 7).all()


@pytest.mark.parametrize("uci,end", [("e1h1", chess.G1), ("e1a1", chess.C1)])
def test_lichess_castling(uci, end):
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -"
    assert read_move(uci, fen) == move_index(chess.E1, end, True)


def test_black_castling_and_rook_moves():
    assert read_move("e8h8", "r3k2r/8/8/8/8/8/8/R3K2R b KQkq -") == move_index(chess.E8, chess.G8, False)
    assert read_move("e1h1", "4k3/8/8/8/8/8/8/K3R3 w - -") == move_index(chess.E1, chess.H1, True)


def test_every_legal_move_has_its_own_index():
    moves = legal_moves(chess.Board("8/P6k/8/8/8/8/8/K7 w - - 0 1"))
    assert len({i for _, i in moves}) == len(moves)


def test_scores_flip_for_black():
    assert winning_chances({"cp": 300}, True) == -winning_chances({"cp": 300}, False) > 0
    assert winning_chances({"mate": -2}, False) == 1


@pytest.mark.parametrize("fen", ["6k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1", "k3r3/8/8/8/8/8/5PPP/6K1 b - - 0 1"])
def test_search_finds_mate_in_one_even_untrained(fen):
    board = chess.Board(fen)
    board.push_uci(think(TINY, board, 400)[0].move)
    assert board.is_checkmate()


def test_shares_add_up():
    for thoughts in (0, 60):
        ideas = think(TINY, chess.Board(), thoughts)
        assert len(ideas) == 20 and sum(i.share for i in ideas) == pytest.approx(1)


def test_page_rejects_illegal_moves_and_limits_thinking():
    import threading

    from chess_ai.play import answer

    with pytest.raises(ValueError):
        answer(TINY, threading.Lock(), {"moves": ["e2e5"]})
    reply = answer(TINY, threading.Lock(), {"moves": ["e2e4"], "think": True, "thoughts": 0})
    assert reply["white"] is False and len(reply["ideas"]) == 4


def test_openings_are_repeatable_and_playable():
    from chess_ai.ladder import opening

    assert opening(3).fen() == opening(3).fen() != opening(4).fen()
