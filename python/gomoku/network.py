"""
network.py — ニューラルネットワーク定義
AlphaZero スタイルの残差ネットワーク（ResNet）。

2つのヘッドを持つ:
- 方策ヘッド（Policy Head）: 各マスに置く確率（225次元）を出力
- 価値ヘッド（Value Head）: 現在手番から見た勝率（-1〜+1）を出力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BOARD_SIZE, INPUT_CHANNELS, NUM_ACTIONS


class ResBlock(nn.Module):
    """
    残差ブロック。

    2層の 3x3 畳み込みの後、入力を足し合わせるスキップ接続を使う。
    これにより勾配が浅い層まで流れやすくなり、学習安定性が向上する。
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """残差接続つき畳み込みブロックを適用する。"""
        residual = x
        # shape: (batch, channels, 15, 15)

        out = self.conv1(x)
        # shape: (batch, channels, 15, 15)
        out = self.bn1(out)
        # shape: (batch, channels, 15, 15)
        out = F.relu(out, inplace=True)
        # shape: (batch, channels, 15, 15)

        out = self.conv2(out)
        # shape: (batch, channels, 15, 15)
        out = self.bn2(out)
        # shape: (batch, channels, 15, 15)

        out = out + residual
        # shape: (batch, channels, 15, 15)
        out = F.relu(out, inplace=True)
        # shape: (batch, channels, 15, 15)
        return out


class GomokuNet(nn.Module):
    """
    五目並べ用のデュアルヘッド ResNet。

    構造:
      入力 (batch, 4, 15, 15)
        → 初期 Conv (4→channels) + BN + ReLU
        → N 個の ResBlock
        → 方策ヘッド: Conv1x1(channels→2) + BN + ReLU → FC(2*15*15 → 225)
        → 価値ヘッド: Conv1x1(channels→1) + BN + ReLU → FC(15*15 → 128) → ReLU → FC(128 → 1) → tanh
    """

    def __init__(self, num_res_blocks: int = 10, num_channels: int = 128):
        super().__init__()

        self.input_conv = nn.Conv2d(
            INPUT_CHANNELS,
            num_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.input_bn = nn.BatchNorm2d(num_channels)

        self.res_blocks = nn.Sequential(*[ResBlock(num_channels) for _ in range(num_res_blocks)])

        # --- 方策ヘッド ---
        self.policy_conv = nn.Conv2d(num_channels, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * BOARD_SIZE * BOARD_SIZE, NUM_ACTIONS)

        # --- 価値ヘッド ---
        self.value_conv = nn.Conv2d(num_channels, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(BOARD_SIZE * BOARD_SIZE, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Args:
            x: 入力テンソル

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - policy_logits: shape=(batch, 225)
                - value: shape=(batch, 1)
        """
        # shape: (batch, 4, 15, 15)
        x = self.input_conv(x)
        # shape: (batch, channels, 15, 15)
        x = self.input_bn(x)
        # shape: (batch, channels, 15, 15)
        x = F.relu(x, inplace=True)
        # shape: (batch, channels, 15, 15)

        x = self.res_blocks(x)
        # shape: (batch, channels, 15, 15)

        # --- 方策ヘッド ---
        policy = self.policy_conv(x)
        # shape: (batch, 2, 15, 15)
        policy = self.policy_bn(policy)
        # shape: (batch, 2, 15, 15)
        policy = F.relu(policy, inplace=True)
        # shape: (batch, 2, 15, 15)
        policy = torch.flatten(policy, start_dim=1)
        # shape: (batch, 2*15*15)
        policy_logits = self.policy_fc(policy)
        # shape: (batch, 225)

        # --- 価値ヘッド ---
        value = self.value_conv(x)
        # shape: (batch, 1, 15, 15)
        value = self.value_bn(value)
        # shape: (batch, 1, 15, 15)
        value = F.relu(value, inplace=True)
        # shape: (batch, 1, 15, 15)
        value = torch.flatten(value, start_dim=1)
        # shape: (batch, 15*15)
        value = self.value_fc1(value)
        # shape: (batch, 128)
        value = F.relu(value, inplace=True)
        # shape: (batch, 128)
        value = self.value_fc2(value)
        # shape: (batch, 1)
        value = torch.tanh(value)
        # shape: (batch, 1)

        return policy_logits, value
