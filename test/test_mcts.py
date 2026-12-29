"""PUCT探索の手番、合法手、終局とGTP連携を検証する。"""

import unittest

import torch

from src.mcts import MCTS
from src.policy_gtp_engine import PolicyGTPEngine
from src.rules import BLACK, WHITE


class _Policy(torch.nn.Module):
    board_size = 3

    def __init__(self, *order):
        super().__init__()
        self.order = order

    def forward(self, inputs):
        logits = torch.full((1, 10), -40.0)
        for rank, index in enumerate(self.order):
            logits[0, index] = -0.2 * rank
        return logits


class _Value(torch.nn.Module):
    board_size = 3

    def __init__(self):
        super().__init__()
        self.positions = []

    def forward(self, inputs):
        self.positions.append(inputs.clone())
        return torch.zeros(1, 1)


class _TacticalValue(_Value):
    def forward(self, inputs):
        # 左上への初手は一見よいが、白の応手後は黒負けと評価する。
        _, own, other = inputs[0]
        if own.sum() + other.sum() == 1:
            return torch.tensor([[-0.8 if other[0, 0] else 0.0]])
        return (other[0, 0] - own[0, 0]).reshape(1, 1)


class MCTSTest(unittest.TestCase):
    def setUp(self):
        self.board = [[0] * 3 for _ in range(3)]

    def test_reply_reverses_initial_preference(self):
        policy = _Policy(0, 1, 2)
        for color in (BLACK, WHITE):
            short = MCTS(policy, _TacticalValue(), 1)
            deep = MCTS(policy, _TacticalValue(), 6)
            self.assertEqual(short.get_move(self.board, color), (0, 0))
            self.assertNotEqual(deep.get_move(self.board, color), (0, 0))
        self.assertEqual(self.board, [[0] * 3 for _ in range(3)])

    def test_capture_and_superko(self):
        board = [[WHITE, BLACK, 0], [0, 0, 0], [0, 0, 0]]
        value = _Value()
        search = MCTS(_Policy(0, 3, 4), value, 1)
        self.assertEqual(search.get_move(board, BLACK), (0, 1))
        self.assertEqual(value.positions[0][0, 0, 0, 0], 1)
        forbidden = [[0, BLACK, 0], [BLACK, 0, 0], [0, 0, 0]]
        self.assertEqual(search.get_move(board, BLACK, history=[forbidden, self.board]), (1, 1))

    def test_suicide_excluded(self):
        self.board[0][1] = self.board[1][0] = WHITE
        self.assertEqual(MCTS(_Policy(0, 4), _Value(), 1).get_move(self.board, BLACK), (1, 1))

    def test_second_pass_uses_komi_and_prisoners(self):
        for komi, prisoners, expected in [(0.5, 0, (0, 0)), (0.5, 1, None), (1.5, 1, (0, 0))]:
            value = _Value()
            search = MCTS(_Policy(9, 0), value, 3)
            move = search.get_move(self.board, BLACK, history=[self.board],
                                   komi=komi, white_captures=prisoners)
            self.assertEqual(move, expected)
            self.assertTrue(all(p[0, 0].sum() < 9 for p in value.positions))

    def test_gtp_pass_and_reset(self):
        value = _Value()
        engine = PolicyGTPEngine(3, model=_Policy(9), value_model=value, simulations=2)
        self.assertEqual(engine.send_command("name"), "uchugo MCTS AI")
        self.assertTrue(engine.play("black", "pass"))
        self.assertEqual(engine.genmove("white"), "pass")
        self.assertFalse(value.positions)
        engine.clear_board()
        self.assertEqual(engine.genmove("black"), "pass")
        self.assertEqual(len(value.positions), 1)

    def test_invalid_settings(self):
        for options in (dict(simulations=0), dict(simulations=True), dict(c_puct=float("nan"))):
            with self.assertRaises(ValueError):
                MCTS(_Policy(0), _Value(), **options)
        with self.assertRaises(ValueError):
            PolicyGTPEngine(3, model=_Policy(0), simulations=2)
