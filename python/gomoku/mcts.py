"""
mcts.py — モンテカルロ木探索（Monte Carlo Tree Search）
AlphaZero スタイルの MCTS 実装。

各シミュレーションは以下の3段階:
1. 選択（Select）: UCB 最大の子を辿って葉へ進む
2. 展開（Expand）: 葉で NN を評価し、方策（prior）で子ノードを作る
3. 逆伝播（Backup）: 評価値を根まで伝播し、手番が交代するたびに符号反転

探索後は、ルートの子ノード訪問回数を正規化した分布を方策として返す。
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .board import GomokuBoard
from .config import BOARD_SIZE, CPUCT, DIRICHLET_ALPHA, DIRICHLET_EPSILON, NUM_ACTIONS
from .encoder import encode_board


class MCTSNode:
    """探索木ノード。1ノードが1局面に対応する。"""

    def __init__(self, prior: float, parent: Optional["MCTSNode"] = None):
        self.prior = float(prior)
        self.parent = parent
        self.children: Dict[int, "MCTSNode"] = {}  # action(0-224) -> child
        self.visit_count = 0
        self.total_value = 0.0

    def is_leaf(self) -> bool:
        """子ノード未展開なら True。"""
        return len(self.children) == 0

    def ucb_score(self, cpuct: float) -> float:
        """
        UCB スコアを返す。

        UCB = Q + U
        - Q: これまでの平均価値（活用）
        - U: prior と親訪問回数に基づく探索ボーナス（探索）

        cpuct を上げると未探索手をより積極的に試す。
        """
        if self.parent is None:
            return 0.0

        # exploitation: 既知の平均価値（未訪問なら0）
        q_value = 0.0 if self.visit_count == 0 else self.total_value / self.visit_count

        # exploration: 事前確率が高く、まだ訪問が少ない子を優遇する
        u_value = (
            cpuct
            * self.prior
            * np.sqrt(self.parent.visit_count + 1.0)
            / (1.0 + self.visit_count)
        )

        return float(q_value + u_value)


class MCTS:
    """ニューラルネットワーク評価を用いた MCTS。"""

    def __init__(self, network: "GomokuNet", num_simulations: int, cpuct: float = CPUCT):
        self.network = network
        self.num_simulations = int(num_simulations)
        self.cpuct = float(cpuct)
        self.root: Optional[MCTSNode] = None

        # 推論デバイスはネットワークのパラメータ配置に合わせる。
        self.device = next(self.network.parameters()).device

    def search(self, board: GomokuBoard, add_noise: bool = False) -> np.ndarray:
        """
        指定局面から MCTS を実行し、着手確率ベクトルを返す。

        Args:
            board: 探索開始局面
            add_noise: True のとき、ルート prior に Dirichlet ノイズを混ぜて探索を拡散

        Returns:
            np.ndarray: shape=(225,), dtype=float32
        """
        self.root = MCTSNode(prior=1.0)

        # 終局済みなら行動確率は全0で返す。
        if board.is_terminal():
            return np.zeros(NUM_ACTIONS, dtype=np.float32)

        # 探索時は評価モードに固定し、終了後に呼び出し元のモードへ戻す。
        was_training = self.network.training
        self.network.eval()

        try:
            # まずルートを1回展開して合法手と prior を準備する。
            root_board = board.copy()
            _ = self._expand(self.root, root_board)

            # 自己対戦時はルートのみノイズを加え、初手の多様性を確保する。
            if add_noise and self.root.children:
                actions = list(self.root.children.keys())
                noise = np.random.dirichlet([DIRICHLET_ALPHA] * len(actions))
                for action, eps_noise in zip(actions, noise):
                    child = self.root.children[action]
                    child.prior = (
                        (1.0 - DIRICHLET_EPSILON) * child.prior
                        + DIRICHLET_EPSILON * float(eps_noise)
                    )

            for _ in range(self.num_simulations):
                sim_board = board.copy()
                leaf, sim_board = self._select(self.root, sim_board)
                value = self._expand(leaf, sim_board)
                self._backup(leaf, value)
        finally:
            if was_training:
                self.network.train()

        policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
        # shape: (225,)

        for action, child in self.root.children.items():
            policy[action] = float(child.visit_count)

        total_visits = float(policy.sum())
        if total_visits > 0.0:
            policy /= total_visits
        else:
            # 何らかの理由で訪問が無い場合は合法手一様分布にフォールバックする。
            legal_moves = board.get_legal_moves()
            if legal_moves:
                prob = 1.0 / len(legal_moves)
                for row, col in legal_moves:
                    action = row * BOARD_SIZE + col
                    policy[action] = prob

        return policy

    def _select(self, node: MCTSNode, board: GomokuBoard) -> Tuple[MCTSNode, GomokuBoard]:
        """
        選択フェーズ。

        ルートから葉まで、各局面で UCB 最大の子を1つ選んで進む。
        進むたびに board に同じ着手を適用し、ノードと盤面を同期させる。
        """
        current = node

        while not current.is_leaf():
            # 子の中で UCB が最大の手を選択。
            best_action = -1
            best_child: Optional[MCTSNode] = None
            best_score = -float("inf")

            for action, child in current.children.items():
                score = child.ucb_score(self.cpuct)
                if score > best_score:
                    best_score = score
                    best_action = action
                    best_child = child

            if best_child is None:
                break

            row, col = divmod(best_action, BOARD_SIZE)
            played = board.play(row, col)
            if not played:
                # 木と盤面が不整合なら、これ以上深掘りせず現ノードで打ち切る。
                break

            current = best_child

            if board.is_terminal():
                break

        return current, board

    def _expand(self, node: MCTSNode, board: GomokuBoard) -> float:
        """
        展開フェーズ。

        - 終局局面: 盤面結果から価値を即返却（子は作らない）
        - 非終局局面: NN で policy/value を予測し、合法手だけ子ノードとして展開

        Returns:
            float: 現在手番プレイヤー視点の価値（-1〜+1）
        """
        # 終局局面はネットワークを呼ばず、厳密なゲーム結果を使う。
        if board.is_terminal():
            if board.result == 0:
                return 0.0
            if board.result == board.current_player:
                return 1.0
            return -1.0

        # 既に展開済みノードでも、葉として再訪されるケースに備えて
        # 毎回 value は NN から再計算する。
        encoded = encode_board(board)
        # shape: (4, 15, 15)

        x = torch.from_numpy(encoded).to(self.device)
        # shape: (4, 15, 15)
        x = x.unsqueeze(0)
        # shape: (1, 4, 15, 15)

        with torch.no_grad():
            policy_logits, value_tensor = self.network(x)
            # policy_logits shape: (1, 225)
            # value_tensor shape: (1, 1)
            policy_probs = torch.softmax(policy_logits, dim=1)
            # shape: (1, 225)

        policy = policy_probs.squeeze(0).detach().cpu().numpy().astype(np.float32)
        # shape: (225,)
        value = float(value_tensor.item())

        legal_moves = board.get_legal_moves()
        legal_actions = [row * BOARD_SIZE + col for row, col in legal_moves]

        if not legal_actions:
            return value

        # 非合法手を除いた確率へ正規化。
        legal_policy = policy[legal_actions]
        # shape: (num_legal,)
        policy_sum = float(np.sum(legal_policy))

        if policy_sum <= 0.0:
            # NN が極端な出力をした場合でも探索を継続できるよう一様化する。
            legal_policy = np.full(len(legal_actions), 1.0 / len(legal_actions), dtype=np.float32)
            # shape: (num_legal,)
        else:
            legal_policy = legal_policy / policy_sum
            # shape: (num_legal,)

        if node.is_leaf():
            for action, prior in zip(legal_actions, legal_policy):
                node.children[action] = MCTSNode(prior=float(prior), parent=node)

        return value

    def _backup(self, node: MCTSNode, value: float):
        """
        逆伝播フェーズ。

        葉で得た価値を根まで伝える。
        親へ1段上がるごとに手番視点が反転するため、値の符号も反転する。
        """
        current: Optional[MCTSNode] = node
        propagated_value = float(value)

        while current is not None:
            current.visit_count += 1
            current.total_value += propagated_value

            # 対戦ゲームでは手番交代により価値の意味が反転する。
            propagated_value = -propagated_value
            current = current.parent

    def reset(self):
        """探索木を破棄して初期状態へ戻す。"""
        self.root = None
