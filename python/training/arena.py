"""
arena.py — モデル評価（新旧対戦）
新しく訓練したモデルと直前のベストモデルを対戦させ、
新モデルの勝率を計算して採用可否の判断材料にする。
"""

from __future__ import annotations

import numpy as np

from gomoku.board import GomokuBoard
from gomoku.config import ARENA_GAMES, BOARD_SIZE
from gomoku.mcts import MCTS


class Arena:
    """MCTS 対局で 2 つのネットワークの強さを比較する評価器。"""

    def __init__(self, mcts_simulations: int = 100):
        """
        Args:
            mcts_simulations: 1手あたりの MCTS シミュレーション回数
        """
        self.mcts_simulations = int(mcts_simulations)

    def evaluate(self, new_net, old_net, num_games: int = ARENA_GAMES) -> float:
        """
        new_net vs old_net を複数回対戦させ、new_net の勝率を返す。

        公平性のため、ゲームごとに先手/後手を交互に入れ替える。
        引き分けは 0.5 点として扱う。

        Args:
            new_net: 新モデル
            old_net: 旧モデル
            num_games: 対戦ゲーム数

        Returns:
            float: new_net の勝率（0.0〜1.0）
        """
        if num_games <= 0:
            raise ValueError("num_games must be positive")

        new_score = 0.0

        for game_idx in range(num_games):
            # 偶数局: new が黒(先手)、奇数局: new が白(後手)
            if game_idx % 2 == 0:
                result = self._play_single_game(black_net=new_net, white_net=old_net)
                if result == GomokuBoard.BLACK:
                    new_score += 1.0
                elif result == 0:
                    new_score += 0.5
            else:
                result = self._play_single_game(black_net=old_net, white_net=new_net)
                if result == GomokuBoard.WHITE:
                    new_score += 1.0
                elif result == 0:
                    new_score += 0.5

        return new_score / float(num_games)

    def _play_single_game(self, black_net, white_net) -> int:
        """
        1ゲームだけ MCTS 対戦を実行し、勝者を返す。

        Returns:
            int: 1=黒勝, 2=白勝, 0=引き分け
        """
        board = GomokuBoard()
        black_mcts = MCTS(black_net, num_simulations=self.mcts_simulations)
        white_mcts = MCTS(white_net, num_simulations=self.mcts_simulations)

        while not board.is_terminal():
            if board.current_player == GomokuBoard.BLACK:
                policy = black_mcts.search(board, add_noise=False)
            else:
                policy = white_mcts.search(board, add_noise=False)

            action = self._select_action(policy, board)
            row, col = divmod(action, BOARD_SIZE)

            if not board.play(row, col):
                # 稀な不整合時は合法手の先頭へフォールバックして試合を継続する。
                legal_moves = board.get_legal_moves()
                if not legal_moves:
                    break
                fallback_row, fallback_col = legal_moves[0]
                board.play(fallback_row, fallback_col)

        if board.result is None:
            return 0
        return int(board.result)

    @staticmethod
    def _select_action(policy: np.ndarray, board: GomokuBoard) -> int:
        """
        評価対局では確率サンプリングを使わず、最大確率手を選ぶ。
        """
        legal_moves = board.get_legal_moves()
        if not legal_moves:
            return 0

        legal_actions = np.array(
            [row * BOARD_SIZE + col for row, col in legal_moves],
            dtype=np.int32,
        )

        legal_policy = policy[legal_actions]
        if legal_policy.size == 0:
            return int(legal_actions[0])

        best_index = int(np.argmax(legal_policy))
        return int(legal_actions[best_index])
