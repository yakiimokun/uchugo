"""学習済みの Policy と Value による PUCT 木探索。"""

from dataclasses import dataclass, field
import math

import torch

from .board_encoder import encode_board, model_device, point_to_index
from .rules import BLACK, EMPTY, Board, Point, calculate_score_japanese, play_move


@dataclass
class _Node:
    """評価値は常にこの局面で着手する側の視点で保持する。"""

    prior: float = 1.0
    visits: int = 0
    total: float = 0.0
    children: dict[Point | None, "_Node"] = field(default_factory=dict)

    def select(self, c_puct):
        scale = c_puct * math.sqrt(max(1, self.visits))

        def score(item):
            child = item[1]
            # 子の手番での平均評価を親の視点に戻す。
            q = -child.total / child.visits if child.visits else 0.0
            return q + scale * child.prior / (1 + child.visits)

        return max(self.children.items(), key=score)


def _key(board):
    return tuple(map(tuple, board))


@dataclass(frozen=True)
class _Position:
    board: Board
    color: int
    black_captures: int
    white_captures: int
    passes: int

    def play(self, move):
        if move is None:
            return _Position(self.board, -self.color, self.black_captures,
                             self.white_captures, self.passes + 1)
        result = play_move(self.board, *move, self.color)
        if not result.legal:
            raise RuntimeError("illegal move in search tree")
        return _Position(
            result.board, -self.color,
            self.black_captures + (result.captured if self.color != BLACK else 0),
            self.white_captures + (result.captured if self.color == BLACK else 0), 0,
        )

    def outcome(self, komi):
        black, white = calculate_score_japanese(
            self.board, komi, self.black_captures, self.white_captures
        )
        return self.color * ((black > white) - (black < white))


class MCTS:
    """合法手とパスを PUCT で探索し、最多訪問手を選ぶ。"""

    def __init__(self, policy_model, value_model, simulations=64, c_puct=1.5):
        if type(simulations) is not int or simulations <= 0:
            raise ValueError("simulations must be a positive integer")
        if type(c_puct) not in (int, float) or not math.isfinite(c_puct) or c_puct <= 0:
            raise ValueError("c_puct must be finite and positive")
        if value_model is None or policy_model.board_size != value_model.board_size:
            raise ValueError("MCTS requires matching policy and value models")
        self.policy = policy_model.eval()
        self.value = value_model.eval()
        self.device = model_device(self.policy)
        if model_device(self.value) != self.device:
            raise ValueError("policy and value must use the same device")
        self.simulations = simulations
        self.c_puct = c_puct

    def _expand(self, node, position, seen, *, evaluate=True):
        """履歴と探索経路の両方で超劫を除外してから確率を正規化する。"""
        board, color = position.board, position.color
        size = len(board)
        inputs = encode_board(board, color).unsqueeze(0).to(self.device)
        # MPSの結果を待つ前に両ネットを実行し、CPUで合法手を列挙する。
        logits = self.policy(inputs)
        prediction = self.value(inputs) if evaluate else None
        moves = []
        for y, row in enumerate(board):
            for x, stone in enumerate(row):
                if stone != EMPTY:
                    continue
                result = play_move(board, x, y, color)
                if result.legal and _key(result.board) not in seen:
                    moves.append((x, y))
        moves.append(None)
        indices = [point_to_index(move, size) for move in moves]
        logits = logits.cpu()
        if logits.shape != (1, size * size + 1) or not torch.isfinite(logits).all():
            raise ValueError("invalid policy logits")
        priors = torch.softmax(logits[0, indices], dim=0).tolist()
        node.children = {move: _Node(p) for move, p in zip(moves, priors)}
        if not evaluate:
            return None
        if prediction.shape != (1, 1):
            raise ValueError("invalid value prediction")
        value = prediction.item()
        if not -1 <= value <= 1:
            raise ValueError("invalid value prediction")
        return value

    @torch.inference_mode()
    def get_move(self, board, color, previous_board=None, history=None, *,
                 komi=6.5, black_captures=0, white_captures=0):
        """実戦の盤面を変更せず、指定回数の探索後に座標またはパスを返す。"""
        if len(board) != self.policy.board_size or not math.isfinite(komi):
            raise ValueError("invalid board size or komi")
        past = [_key(old) for old in history] if history is not None else []
        if previous_board is not None and (not past or past[-1] != _key(previous_board)):
            past.append(_key(previous_board))
        current = _key(board)
        passes = 0
        for old in reversed(past):
            if old != current:
                break
            passes += 1
            if passes == 2:
                return None
        initial = _Position(board, color, black_captures, white_captures, passes)
        seen = set(past)
        seen.add(current)
        root = _Node()
        self._expand(root, initial, seen, evaluate=False)
        for _ in range(self.simulations):
            position, node = initial, root
            path = [root]
            branch = seen.copy()
            while node.children:
                move, node = node.select(self.c_puct)
                position = position.play(move)
                branch.add(_key(position.board))
                path.append(node)
            if position.passes == 2:
                value = position.outcome(komi)
            else:
                value = self._expand(node, position, branch)
            for visited in reversed(path):
                visited.visits += 1
                visited.total += value
                value = -value
        return max(root.children, key=lambda m: (root.children[m].visits, root.children[m].prior))
