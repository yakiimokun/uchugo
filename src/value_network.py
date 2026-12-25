"""盤面から手番視点の勝敗評価を出す Value Network。"""

import torch
from torch import nn


class ValueNetwork(nn.Module):
    """空点・手番の石・相手の石の3面から [-1, 1] の価値を予測する。

    Attributes:
        board_size: 入力盤面の一辺の交点数。
    """

    def __init__(self, board_size: int = 19):
        """盤面サイズを指定してモデルを生成する。

        Args:
            board_size: 入力盤面の一辺の交点数。

        Raises:
            ValueError: 盤面サイズが正の整数でない場合。
        """
        super().__init__()
        if not isinstance(board_size, int) or board_size <= 0:
            raise ValueError("board_size must be a positive integer")
        self.board_size = board_size
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(32 * board_size * board_size, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """盤面から手番視点の価値を計算する。

        Args:
            x: shape (N, 3, size, size)。

        Returns:
            shape (N, 1)、値域 [-1, 1] の勝敗期待値。

        Raises:
            ValueError: 入力の形状がモデルと一致しない場合。
        """
        if x.ndim != 4 or x.shape[1:] != (3, self.board_size, self.board_size):
            raise ValueError("input shape must be (N, 3, board_size, board_size)")
        return self.value_head(self.conv(x).flatten(1))
