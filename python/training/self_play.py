"""
self_play.py — 自己対戦によるデータ生成
NN と MCTS を使って自分自身と対戦し、訓練データを生成する。

1ゲームから得られるデータ:
  各手番ごとに (盤面エンコード, MCTS方策, 最終結果) の三つ組を記録する。
  最終結果は「その局面で手番だったプレイヤー視点」で +1/-1/0 に変換する。

データ拡張:
  五目並べ盤面は D4 対称性（回転4通り × 反転2通り）を持つため、
  1局面から8局面を作って学習効率を上げる。
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from gomoku.board import GomokuBoard
from gomoku.config import BOARD_SIZE, NUM_ACTIONS
from gomoku.encoder import encode_board
from gomoku.mcts import MCTS

# 1サンプルは (盤面テンソル, 方策ベクトル, 結果ラベル)
TrainingSample = Tuple[np.ndarray, np.ndarray, float]


class SelfPlayWorker:
    """自己対戦を1ゲームずつ実行し、訓練サンプル列を返すワーカー。"""

    def __init__(self, network, config: dict):
        """
        Args:
            network: 方策/価値を予測するニューラルネットワーク
            config: 学習設定（mcts_simulations, temperature_threshold_move など）
        """
        self.network = network
        self.config = config
        self.temperature_threshold_move = int(config.get("temperature_threshold_move", 0))

        # 1手ごとの探索で使う MCTS。ネットワークは共有し、盤面は毎回コピーして探索する。
        self.mcts = MCTS(
            network=self.network,
            num_simulations=int(config["mcts_simulations"]),
        )

    def play_game(self) -> List[TrainingSample]:
        """
        1ゲームの自己対戦を実行する。

        Returns:
            list[TrainingSample]:
              - encoded_board: shape=(4, 15, 15), dtype=float32
              - mcts_policy: shape=(225,), dtype=float32
              - outcome: その局面の手番プレイヤー視点の最終結果 (+1/-1/0)
        """
        board = GomokuBoard()

        # 終局後に結果ラベルへ変換するため、着手時点の手番プレイヤーを保持する。
        # 要素: (encoded_board, policy, player_at_state)
        trajectory: List[Tuple[np.ndarray, np.ndarray, int]] = []

        while not board.is_terminal():
            encoded_board = encode_board(board).astype(np.float32, copy=False)
            # shape: (4, 15, 15)

            raw_policy = self.mcts.search(board, add_noise=True).astype(np.float32, copy=False)
            # shape: (225,)

            # 安全のため合法手のみへマスクして正規化する。
            legal_moves = board.get_legal_moves()
            legal_actions = [row * BOARD_SIZE + col for row, col in legal_moves]

            masked_policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
            # shape: (225,)
            if legal_actions:
                masked_policy[legal_actions] = raw_policy[legal_actions]

            policy_sum = float(masked_policy.sum())
            if policy_sum <= 0.0:
                # 稀に全0になるケースへ対処し、探索を中断しない。
                if legal_actions:
                    uniform_prob = 1.0 / len(legal_actions)
                    masked_policy[legal_actions] = uniform_prob
            else:
                masked_policy /= policy_sum

            # この局面の手番を先に保存し、終局後の価値ラベル変換に使う。
            player_at_state = board.current_player
            action = self._select_action(masked_policy, board.move_count)
            row, col = divmod(action, BOARD_SIZE)

            # 何らかの理由で不正手が選ばれた場合でも対局継続できるように保険を入れる。
            played = board.play(row, col)
            if not played:
                if not legal_moves:
                    break
                fallback_row, fallback_col = legal_moves[np.random.randint(len(legal_moves))]
                played = board.play(fallback_row, fallback_col)
                if not played:
                    break
                action = fallback_row * BOARD_SIZE + fallback_col

                masked_policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
                masked_policy[action] = 1.0

            trajectory.append((encoded_board, masked_policy, player_at_state))

        # 次ゲームの探索木へ状態を持ち越さないために明示リセットする。
        self.mcts.reset()

        final_result = board.result
        samples: List[TrainingSample] = []

        for encoded_board, policy, player_at_state in trajectory:
            if final_result == 0 or final_result is None:
                outcome = 0.0
            elif final_result == player_at_state:
                outcome = 1.0
            else:
                outcome = -1.0

            samples.append((encoded_board, policy.astype(np.float32, copy=False), float(outcome)))

        return samples

    def _select_action(self, policy: np.ndarray, move_count: int) -> int:
        """
        方策ベクトルから着手アクションを選ぶ。

        序盤はサンプリングして探索多様性を確保し、
        中盤以降は argmax で強い手を安定して選ぶ。

        Args:
            policy: shape=(225,) の確率ベクトル（想定は正規化済み）
            move_count: 現局面までの総着手数

        Returns:
            int: action index (0..224)
        """
        if policy.shape != (NUM_ACTIONS,):
            raise ValueError(f"policy shape must be ({NUM_ACTIONS},), got {policy.shape}")

        # 序盤は温度 1.0 で確率的にサンプリング。
        if move_count < self.temperature_threshold_move:
            total = float(policy.sum())
            if total <= 0.0:
                return int(np.argmax(policy))

            probs = policy / total
            action = int(np.random.choice(NUM_ACTIONS, p=probs))
            return action

        # 終盤は最頻訪問手を選択してぶれを抑える。
        return int(np.argmax(policy))

    @staticmethod
    def augment_data(data: List[TrainingSample]) -> List[TrainingSample]:
        """
        盤面と方策を同じ幾何変換で8倍に拡張する。

        変換セット:
          - 回転: 0 / 90 / 180 / 270 度
          - 各回転結果に左右反転を適用

        Args:
            data: 元データ列

        Returns:
            list[TrainingSample]: 8倍に拡張したデータ列
        """
        augmented: List[TrainingSample] = []

        for encoded_board, policy, outcome in data:
            board_tensor = np.asarray(encoded_board, dtype=np.float32)
            # shape: (4, 15, 15)
            policy_grid = np.asarray(policy, dtype=np.float32).reshape(BOARD_SIZE, BOARD_SIZE)
            # shape: (15, 15)

            for rotate_k in range(4):
                # 盤面チャンネルは (H, W) 軸を同時に回転する。
                rotated_board = np.rot90(board_tensor, k=rotate_k, axes=(1, 2))
                # shape: (4, 15, 15)
                rotated_policy = np.rot90(policy_grid, k=rotate_k)
                # shape: (15, 15)

                augmented.append(
                    (
                        np.ascontiguousarray(rotated_board, dtype=np.float32),
                        np.ascontiguousarray(rotated_policy.reshape(NUM_ACTIONS), dtype=np.float32),
                        float(outcome),
                    )
                )

                flipped_board = np.flip(rotated_board, axis=2)
                # shape: (4, 15, 15)
                flipped_policy = np.fliplr(rotated_policy)
                # shape: (15, 15)

                augmented.append(
                    (
                        np.ascontiguousarray(flipped_board, dtype=np.float32),
                        np.ascontiguousarray(flipped_policy.reshape(NUM_ACTIONS), dtype=np.float32),
                        float(outcome),
                    )
                )

        return augmented
