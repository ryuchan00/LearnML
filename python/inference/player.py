"""
player.py — 推論時のAIプレイヤー
学習済み（またはランダム初期化）のニューラルネットワークと MCTS を使って、
現在局面の着手を 1 手返すためのクラスを定義する。

学習時の自己対戦と違い、推論ではルートノードへのディリクレノイズを使わず、
純粋に評価値と訪問回数に基づいて手を選ぶ。
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from gomoku.board import GomokuBoard
from gomoku.config import BOARD_SIZE, CPUCT, NUM_ACTIONS
from gomoku.mcts import MCTS


class AIPlayer:
    """
    推論用の着手決定器。

    役割:
      1. 受け取った盤面データを GomokuBoard に復元する
      2. MCTS で合法手の探索分布を得る
      3. 温度パラメータに応じて最終アクションをサンプリング/決定する
    """

    def __init__(self, network, config: dict, device: torch.device):
        """
        Args:
            network: 方策/価値を予測するニューラルネットワーク
            config: レベル別設定（mcts_simulations, inference_temperature など）
            device: 推論デバイス（cpu / cuda）
        """
        self.network = network.to(device)
        self.network.eval()
        self.config = dict(config)
        self.device = device

        self.temperature = float(self.config.get("inference_temperature", 1.0))
        self.mcts = MCTS(
            network=self.network,
            num_simulations=int(self.config["mcts_simulations"]),
            cpuct=float(self.config.get("cpuct", CPUCT)),
        )

    def get_move(
        self,
        grid: np.ndarray,
        current_player: int,
        last_move=None,
    ) -> Tuple[int, int]:
        """
        盤面情報から次の着手を 1 手返す。

        Args:
            grid: 盤面配列。shape=(15, 15)、値は 0/1/2
            current_player: 次に着手するプレイヤー（1=黒, 2=白）
            last_move: 直前手 (row, col) か None

        Returns:
            tuple[int, int]: 選択した着手座標 (row, col)
        """
        grid_arr = np.asarray(grid, dtype=np.int8)
        # shape: (15, 15)

        normalized_last_move = self._normalize_last_move(last_move)
        board = GomokuBoard.from_grid(
            grid=grid_arr,
            current_player=int(current_player),
            last_move=normalized_last_move,
        )

        raw_policy = self.mcts.search(board, add_noise=False).astype(np.float32, copy=False)
        # shape: (225,)

        # get_legal_moves は「空マス」ベースなので、終局時は is_legal で再チェックする。
        legal_moves = board.get_legal_moves()
        legal_actions = [
            row * BOARD_SIZE + col
            for row, col in legal_moves
            if board.is_legal(row, col)
        ]

        if not legal_actions:
            raise ValueError("合法手が存在しないため着手を返せません。")

        masked_policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
        # shape: (225,)
        masked_policy[legal_actions] = raw_policy[legal_actions]

        legal_mass = float(masked_policy[legal_actions].sum())
        if legal_mass <= 0.0:
            # NN/MCTS 出力が極端でも必ず合法手を返せるよう一様分布へフォールバックする。
            uniform_prob = 1.0 / len(legal_actions)
            masked_policy[legal_actions] = uniform_prob
        else:
            masked_policy[legal_actions] /= legal_mass

        action = self._select_action(masked_policy, legal_actions)
        row, col = divmod(action, BOARD_SIZE)

        if not board.is_legal(row, col):
            # 念のため不整合時の保険。合法手先頭へフォールバックして継続する。
            fallback_action = int(legal_actions[0])
            row, col = divmod(fallback_action, BOARD_SIZE)

        return int(row), int(col)

    def reset(self):
        """
        新しいゲーム開始時に探索木を破棄する。
        """
        self.mcts.reset()

    @staticmethod
    def _normalize_last_move(last_move) -> Optional[Tuple[int, int]]:
        """
        last_move 入力を (row, col) 形式へ正規化する。

        Args:
            last_move: None / [row, col] / (row, col)

        Returns:
            Optional[tuple[int, int]]: 変換後の last_move
        """
        if last_move is None:
            return None

        if isinstance(last_move, (list, tuple)) and len(last_move) == 2:
            return int(last_move[0]), int(last_move[1])

        raise ValueError("last_move は [row, col] 形式か null を指定してください。")

    def _select_action(self, policy: np.ndarray, legal_actions: Sequence[int]) -> int:
        """
        温度パラメータに基づいて最終アクションを選択する。

        温度の解釈:
          - temperature <= 0: ほぼ greedy（argmax）
          - temperature > 0: p^(1/temperature) で再重み付けしてサンプリング
        """
        if policy.shape != (NUM_ACTIONS,):
            raise ValueError(f"policy shape must be ({NUM_ACTIONS},), got {policy.shape}")

        legal_actions_arr = np.asarray(list(legal_actions), dtype=np.int32)
        if legal_actions_arr.size == 0:
            raise ValueError("legal_actions が空です。")

        legal_policy = np.clip(policy[legal_actions_arr], a_min=0.0, a_max=None).astype(
            np.float64,
            copy=False,
        )
        # shape: (num_legal,)

        temperature = float(self.temperature)
        if temperature <= 1e-8:
            best_index = int(np.argmax(legal_policy))
            return int(legal_actions_arr[best_index])

        scaled_policy = np.power(legal_policy, 1.0 / temperature)
        scaled_sum = float(np.sum(scaled_policy))

        if not np.isfinite(scaled_sum) or scaled_sum <= 0.0:
            scaled_policy = np.full(
                legal_actions_arr.shape[0],
                1.0 / legal_actions_arr.shape[0],
                dtype=np.float64,
            )
        else:
            scaled_policy /= scaled_sum

        action = int(np.random.choice(legal_actions_arr, p=scaled_policy))
        return action
