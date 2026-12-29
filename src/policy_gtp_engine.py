"""Policy Network を使う、プロセス不要の GTP 互換エンジン。"""

import math
import pickle
import sys

import torch

from .mcts import MCTS
from .policy_ai import PolicyAI
from .policy_network import PolicyNetwork
from .policy_value_ai import PolicyValueAI
from .value_network import ValueNetwork
from .random_gtp_engine import (
    _COLUMNS,
    color_to_int,
    point_to_vertex,
    vertex_to_point,
)
from .rules import BLACK, calculate_score_japanese, play_move


class PolicyGTPEngine:
    """学習済みモデルと盤面を保持し、GTP コマンドに応答する。"""

    def __init__(
        self, board_size=19, komi=6.5, model_path=None, model=None,
        value_model_path=None, value_model=None,
        policy_weight=None, value_weight=None, simulations=None, c_puct=1.5, device="cpu",
    ):
        """学習済みモデルと初期コミから対局エンジンを生成する。

        Args:
            board_size: モデルと一致する盤面サイズ。
            komi: 白に与える有限のコミ。
            model_path: Policyの重みファイル。modelと同時指定しない。
            model: 読み込み済みのPolicyモデル。
            value_model_path: 3面入力のValue重みファイル。
            value_model: 読み込み済みのValueモデル。value_model_pathと同時指定しない。
            policy_weight: Policyの評価係数。Noneなら既定値を使う。
            value_weight: Valueの評価係数。Noneなら既定値を使う。
            simulations: MCTSの探索回数。Noneなら従来の選択方式を使う。
            c_puct: MCTSの探索係数。
            device: 両ネットの推論先。cpu または mps。

        Raises:
            ValueError: 設定が不正、サイズ不一致、または重みを読み込めない場合。
        """
        if device not in ("cpu", "mps"):
            raise ValueError("device must be cpu or mps")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available on this system")
        if not 2 <= board_size <= len(_COLUMNS):
            raise ValueError("unacceptable board size")
        if model is not None and model_path is not None:
            raise ValueError("provide either model or model_path, not both")
        if model is None:
            if not model_path:
                raise ValueError("a trained policy model or model_path is required")
            model = PolicyNetwork(board_size=board_size)
            try:
                state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
                model.load_state_dict(state_dict)
            except (OSError, RuntimeError, ValueError, TypeError, pickle.UnpicklingError) as error:
                raise ValueError(f"cannot load policy model: {error}") from error
        if getattr(model, "board_size", None) != board_size:
            raise ValueError("board size does not match policy model")
        if value_model is not None and value_model_path is not None:
            raise ValueError("provide either value_model or value_model_path, not both")
        if value_model is None and value_model_path is not None:
            value_model = ValueNetwork(board_size=board_size)
            try:
                state_dict = torch.load(value_model_path, map_location="cpu", weights_only=True)
                value_model.load_state_dict(state_dict)
            except (OSError, RuntimeError, ValueError, TypeError, pickle.UnpicklingError) as error:
                raise ValueError(f"cannot load value model: {error}") from error
        if value_model is not None and getattr(value_model, "board_size", None) != board_size:
            raise ValueError("board size does not match value model")
        if value_model is None and (policy_weight is not None or value_weight is not None):
            raise ValueError("policy/value weights require a value model")
        self.policy_model = model.to(device)
        if value_model is not None:
            value_model.to(device)
        if simulations is not None:
            if policy_weight is not None or value_weight is not None:
                raise ValueError("MCTS does not use policy/value weights")
            self.ai = MCTS(model, value_model, simulations, c_puct)
        elif value_model is not None:
            weights = {}
            if policy_weight is not None:
                weights["policy_weight"] = policy_weight
            if value_weight is not None:
                weights["value_weight"] = value_weight
            self.ai = PolicyValueAI(model, value_model, **weights)
        else:
            self.ai = PolicyAI(model)
        self.board_size = board_size
        self.komi_value = float(komi)
        if not math.isfinite(self.komi_value):
            raise ValueError("komi must be finite")
        self.clear_board()

    def clear_board(self):
        self.board = [[0] * self.board_size for _ in range(self.board_size)]
        self.history = [[row[:] for row in self.board]]
        self.black_captures = 0
        self.white_captures = 0
        return True

    def _play(self, color, point):
        if point is None:
            self.history.append([row[:] for row in self.board])
            return
        previous = self.history[-2] if len(self.history) >= 2 else None
        result = play_move(self.board, *point, color, previous_board=previous)
        if not result.legal:
            raise ValueError(f"illegal move: {result.reason}")
        self.board = result.board
        if color == BLACK:
            self.white_captures += result.captured
        else:
            self.black_captures += result.captured
        self.history.append([row[:] for row in self.board])

    def send_command(self, command):
        """GTPコマンドを処理し、コミ変更を得点計算に反映する。

        Args:
            command: コマンド名と引数を含むGTP文字列。

        Returns:
            成功時は応答本文。未対応コマンドや不正な引数などの失敗時はNone。
        """
        parts = command.strip().split()
        if not parts:
            return None
        name, args = parts[0].lower(), parts[1:]
        try:
            if name == "protocol_version":
                return "2"
            if name == "name":
                if isinstance(self.ai, MCTS):
                    return "uchugo MCTS AI"
                return (
                    "uchugo PolicyValue AI"
                    if isinstance(self.ai, PolicyValueAI) else "uchugo Policy AI"
                )
            if name == "version":
                return "1.0"
            if name == "boardsize":
                size = int(args[0])
                if size != self.policy_model.board_size:
                    raise ValueError("board size does not match policy model")
                self.board_size = size
                self.clear_board()
                return ""
            if name == "clear_board":
                self.clear_board()
                return ""
            if name == "komi":
                komi = float(args[0])
                if not math.isfinite(komi):
                    raise ValueError("komi must be finite")
                self.komi_value = komi
                return ""
            if name == "play":
                self._play(color_to_int(args[0]), vertex_to_point(args[1], self.board_size))
                return ""
            if name == "genmove":
                color = color_to_int(args[0])
                previous = self.history[-2] if len(self.history) >= 2 else None
                options = {}
                if isinstance(self.ai, MCTS):
                    options = dict(komi=self.komi_value, black_captures=self.black_captures,
                                   white_captures=self.white_captures)
                move = self.ai.get_move(
                    self.board, color, previous_board=previous, history=self.history[:-1], **options
                )
                self._play(color, move)
                return "pass" if move is None else point_to_vertex(move, self.board_size)
            if name == "final_score":
                black, white = calculate_score_japanese(
                    self.board, self.komi_value, self.black_captures, self.white_captures
                )
                return f"B+{black - white:.1f}" if black > white else f"W+{white - black:.1f}"
            if name == "quit":
                return ""
        except (IndexError, ValueError, RuntimeError, OSError):
            return None
        return None

    def genmove(self, color):
        return self.send_command(f"genmove {color}")

    def play(self, color, vertex):
        return self.send_command(f"play {color} {vertex}") is not None

    def set_board_size(self, size):
        return self.send_command(f"boardsize {size}") is not None

    def komi(self, value):
        return self.send_command(f"komi {value}") is not None

    def get_final_score(self):
        return self.send_command("final_score")

    def showboard(self):
        return [row[:] for row in self.board], self.black_captures, self.white_captures

    def is_resign(self, move):
        return bool(move and move.lower() == "resign")

    def is_pass(self, move):
        return bool(move and move.lower() == "pass")

    def get_last_analysis(self):
        """直前のPolicyValue推論結果を返す。"""
        return getattr(self.ai, "last_analysis", None)

    def close(self):
        """外部プロセスを使わないため解放は不要。"""

    def run(self, input_stream=sys.stdin, output_stream=sys.stdout):
        """標準入出力で GTP 2 の要求を処理する。"""
        for line in input_stream:
            command = line.strip()
            if not command:
                continue
            response = self.send_command(command)
            output_stream.write("? command failed\n\n" if response is None else f"= {response}\n\n")
            output_stream.flush()
            if command.split()[0].lower() == "quit":
                break
