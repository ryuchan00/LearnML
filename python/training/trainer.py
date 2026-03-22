"""
trainer.py — 訓練ループ
自己対戦で生成されたデータを使って NN を訓練する。

損失関数:
  L = MSE(value_pred, outcome) + CrossEntropy(policy_pred, mcts_policy)
  + L2 正則化（Adam の weight_decay）
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gomoku.config import BATCH_SIZE, LEARNING_RATE, REPLAY_BUFFER_SIZE, WEIGHT_DECAY
from gomoku.network import GomokuNet

# 1サンプル: (盤面テンソル, 目標方策, 目標価値)
TrainingSample = Tuple[np.ndarray, np.ndarray, float]


class Trainer:
    """リプレイバッファと最適化器を管理し、1エポック訓練を実行するクラス。"""

    def __init__(self, network: GomokuNet, device: torch.device):
        """
        Args:
            network: 学習対象のネットワーク
            device: `cuda` もしくは `cpu`
        """
        self.network = network.to(device)
        self.device = device

        # Adam + weight decay で最適化する。
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        # 古いデータを自動で捨てるリングバッファとして使う。
        self.replay_buffer: Deque[TrainingSample] = deque(maxlen=REPLAY_BUFFER_SIZE)

    def add_data(self, data: List[TrainingSample]):
        """
        自己対戦データをリプレイバッファへ追加する。

        Args:
            data: [(encoded_board, mcts_policy, outcome), ...]
        """
        for encoded_board, mcts_policy, outcome in data:
            self.replay_buffer.append(
                (
                    np.asarray(encoded_board, dtype=np.float32),
                    np.asarray(mcts_policy, dtype=np.float32),
                    float(outcome),
                )
            )

    def train_epoch(self) -> Dict[str, float]:
        """
        リプレイバッファからミニバッチをサンプリングし、1エポック訓練する。

        Returns:
            dict:
                {
                  "total_loss": float,
                  "policy_loss": float,
                  "value_loss": float,
                }
        """
        buffer_size = len(self.replay_buffer)
        if buffer_size == 0:
            return {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}

        self.network.train()

        # 「1エポック = バッファサイズ相当の更新回数」に近づけるため、
        # バッチ数は floor(buffer_size / BATCH_SIZE) を基本にし、最低1回は更新する。
        updates = max(1, buffer_size // BATCH_SIZE)
        batch_size = min(BATCH_SIZE, buffer_size)

        total_loss_sum = 0.0
        policy_loss_sum = 0.0
        value_loss_sum = 0.0

        # deque はランダムアクセスが遅いので list 化してインデックス抽出を軽くする。
        buffer_list = list(self.replay_buffer)

        for _ in range(updates):
            indices = np.random.choice(buffer_size, size=batch_size, replace=False)
            batch = [buffer_list[int(i)] for i in indices]

            states = np.stack([sample[0] for sample in batch], axis=0).astype(np.float32)
            # shape: (batch, 4, 15, 15)
            target_policies = np.stack([sample[1] for sample in batch], axis=0).astype(np.float32)
            # shape: (batch, 225)
            target_values = np.asarray([sample[2] for sample in batch], dtype=np.float32)
            # shape: (batch,)

            # 方策ターゲットは確率分布である必要があるので正規化しておく。
            target_policies = np.clip(target_policies, a_min=0.0, a_max=None)
            row_sums = target_policies.sum(axis=1, keepdims=True)
            # shape: (batch, 1)
            zero_rows = row_sums.squeeze(1) <= 0.0
            if np.any(zero_rows):
                target_policies[zero_rows] = 1.0 / target_policies.shape[1]
                row_sums = target_policies.sum(axis=1, keepdims=True)
            target_policies /= row_sums

            states_t = torch.from_numpy(states).to(self.device)
            # shape: (batch, 4, 15, 15)
            target_policies_t = torch.from_numpy(target_policies).to(self.device)
            # shape: (batch, 225)
            target_values_t = torch.from_numpy(target_values).to(self.device)
            # shape: (batch,)

            pred_policy_logits, pred_values = self.network(states_t)
            # pred_policy_logits shape: (batch, 225)
            # pred_values shape: (batch, 1)
            pred_values = pred_values.squeeze(1)
            # shape: (batch,)

            # 価値ヘッド: 実際の終局結果との MSE。
            value_loss = F.mse_loss(pred_values, target_values_t)

            # 方策ヘッド: 目標分布との交差エントロピー（soft target）。
            log_probs = F.log_softmax(pred_policy_logits, dim=1)
            policy_loss = -(target_policies_t * log_probs).sum(dim=1).mean()

            total_loss = value_loss + policy_loss

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            self.optimizer.step()

            total_loss_sum += float(total_loss.item())
            policy_loss_sum += float(policy_loss.item())
            value_loss_sum += float(value_loss.item())

        return {
            "total_loss": total_loss_sum / updates,
            "policy_loss": policy_loss_sum / updates,
            "value_loss": value_loss_sum / updates,
        }

