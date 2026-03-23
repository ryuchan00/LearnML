"""
evaluate.py — 学習済みモデルの強さ評価スクリプト

評価内容:
1. ランダムプレイヤーとの対戦勝率
2. 弱AI vs 中AI の直接対決勝率
3. Elo レーティング（ランダム基準=1000）

実行方法（コマンドライン引数なし）:
    cd python
    python -m training.evaluate
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from gomoku.board import GomokuBoard
from gomoku.config import BOARD_SIZE, CPUCT, MEDIUM_CONFIG, WEAK_CONFIG
from gomoku.mcts import MCTS
from gomoku.network import GomokuNet


class RandomPlayer:
    """
    合法手から一様ランダムに着手するプレイヤー。

    ニューラルネットワークや MCTS は使わず、
    評価基準のベースラインとして利用する。
    """

    def select_move(self, board: GomokuBoard) -> Tuple[int, int]:
        """
        現局面の合法手をランダム選択して返す。
        """
        legal_moves = [move for move in board.get_legal_moves() if board.is_legal(*move)]
        if not legal_moves:
            raise ValueError("合法手が存在しないため着手できません。")

        index = int(np.random.randint(len(legal_moves)))
        row, col = legal_moves[index]
        return int(row), int(col)

    def reset(self):
        """
        RandomPlayer は内部状態を持たないため何もしない。
        """


class MCTSPlayer:
    """
    NN + MCTS で着手を選ぶ評価用プレイヤー。

    評価対局では探索ノイズを入れず、
    ルート訪問回数が最大の手（argmax）を採用する。
    """

    def __init__(self, network: GomokuNet, config: dict):
        self.network = network
        self.config = dict(config)
        self.mcts = MCTS(
            network=self.network,
            num_simulations=int(self.config["mcts_simulations"]),
            cpuct=float(self.config.get("cpuct", CPUCT)),
        )

    def select_move(self, board: GomokuBoard) -> Tuple[int, int]:
        """
        現局面を MCTS で探索し、最頻訪問手を返す。
        """
        policy = self.mcts.search(board, add_noise=False)
        # shape: (225,)

        legal_moves = [move for move in board.get_legal_moves() if board.is_legal(*move)]
        if not legal_moves:
            raise ValueError("合法手が存在しないため着手できません。")

        legal_actions = np.array(
            [row * BOARD_SIZE + col for row, col in legal_moves],
            dtype=np.int32,
        )

        legal_policy = policy[legal_actions]
        if legal_policy.size == 0:
            action = int(legal_actions[0])
        else:
            best_index = int(np.argmax(legal_policy))
            action = int(legal_actions[best_index])

        row, col = divmod(action, BOARD_SIZE)
        return int(row), int(col)

    def reset(self):
        """
        ゲーム間で探索木を持ち越さないようリセットする。
        """
        self.mcts.reset()


def resolve_model_path(level: str) -> Optional[Path]:
    """
    モデルファイルパスを inference server と同じ優先順で解決する。

    優先順:
      1. python/models/{level}/latest.pt
      2. python/models/{level}/final.pt
    """
    python_root = Path(__file__).resolve().parents[1]
    model_dir = python_root / "models" / level

    latest_path = model_dir / "latest.pt"
    if latest_path.exists():
        return latest_path

    final_path = model_dir / "final.pt"
    if final_path.exists():
        return final_path

    return None


def get_level_config(level: str) -> dict:
    """
    レベル名から対応する設定辞書を返す。
    """
    normalized = level.strip().lower()
    if normalized == "weak":
        return dict(WEAK_CONFIG)
    if normalized == "medium":
        return dict(MEDIUM_CONFIG)
    raise ValueError("level は 'weak' または 'medium' を指定してください。")


def load_model(config_name: str, device: torch.device) -> Tuple[GomokuNet, dict]:
    """
    inference server と同じロジックでモデルをロードする。

    仕様:
      1. latest.pt を最優先
      2. なければ final.pt
      3. どちらも無い/読めない場合はランダム初期化 NN を返す
    """
    level = config_name.strip().lower()
    config = get_level_config(level)

    network = GomokuNet(
        num_res_blocks=int(config["num_res_blocks"]),
        num_channels=int(config["num_channels"]),
    ).to(device)
    network.eval()

    model_path = resolve_model_path(level)
    if model_path is None:
        sys.stderr.write(
            f"[evaluate] モデル未検出: level={level}。"
            "ランダム初期化NNで評価を継続します。\n"
        )
        sys.stderr.flush()
        return network, config

    try:
        checkpoint = torch.load(model_path, map_location=device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            raise ValueError("未対応のチェックポイント形式です。")

        network.load_state_dict(state_dict, strict=True)
        network.eval()
        sys.stderr.write(f"[evaluate] モデル読込成功: level={level}, path={model_path}\n")
        sys.stderr.flush()
    except Exception as exc:  # pylint: disable=broad-except
        sys.stderr.write(
            f"[evaluate] モデル読込失敗: level={level}, path={model_path}, error={exc}. "
            "ランダム初期化NNで継続します。\n"
        )
        sys.stderr.flush()

    return network, config


def _play_single_game(black_player, white_player) -> int:
    """
    1ゲームを実行し、結果を返す。

    Returns:
        int: 1=黒勝, 2=白勝, 0=引き分け
    """
    board = GomokuBoard()

    while not board.is_terminal():
        current = black_player if board.current_player == GomokuBoard.BLACK else white_player

        row, col = current.select_move(board)
        played = board.play(row, col)

        if not played:
            # 念のため不正手が返ってきた場合は合法手へフォールバックする。
            legal_moves = [move for move in board.get_legal_moves() if board.is_legal(*move)]
            if not legal_moves:
                break
            fallback_row, fallback_col = legal_moves[0]
            board.play(fallback_row, fallback_col)

    black_player.reset()
    white_player.reset()

    if board.result is None:
        return 0
    return int(board.result)


def _evaluate_match(player_a, player_b, num_games: int) -> Tuple[float, int, int, int]:
    """
    プレイヤーA/Bを複数局対戦させる。

    公平性のため、各ゲームで先手後手を交互に入れ替える。

    Returns:
        tuple:
          (player_a_score_rate, wins, draws, losses)
          - score_rate は draws を 0.5 点として計算
    """
    if num_games <= 0:
        raise ValueError("num_games は正の整数である必要があります。")

    wins = 0
    draws = 0
    losses = 0

    for game_idx in range(num_games):
        if game_idx % 2 == 0:
            # 偶数局: Aが黒
            result = _play_single_game(black_player=player_a, white_player=player_b)
            if result == GomokuBoard.BLACK:
                wins += 1
            elif result == 0:
                draws += 1
            else:
                losses += 1
        else:
            # 奇数局: Aが白
            result = _play_single_game(black_player=player_b, white_player=player_a)
            if result == GomokuBoard.WHITE:
                wins += 1
            elif result == 0:
                draws += 1
            else:
                losses += 1

    score_rate = (wins + 0.5 * draws) / float(num_games)
    return float(score_rate), int(wins), int(draws), int(losses)


def evaluate_vs_random(network: GomokuNet, config: dict, num_games: int = 50) -> float:
    """
    AI vs ランダム の対戦勝率（引き分け0.5点）を返す。

    Args:
        network: 評価対象のネットワーク
        config: 評価対象ネットワークの設定辞書
        num_games: 対戦ゲーム数

    Returns:
        float: AI 側の勝率（0.0〜1.0）
    """
    ai_player = MCTSPlayer(network=network, config=config)
    random_player = RandomPlayer()
    win_rate, _, _, _ = _evaluate_match(ai_player, random_player, num_games=num_games)
    return float(win_rate)


def evaluate_head_to_head(
    net_a: GomokuNet,
    config_a: dict,
    net_b: GomokuNet,
    config_b: dict,
    num_games: int = 50,
) -> float:
    """
    AI同士の直接対戦を行い、net_a の勝率（引き分け0.5点）を返す。

    Args:
        net_a: 比較対象Aのネットワーク
        config_a: 比較対象Aの設定
        net_b: 比較対象Bのネットワーク
        config_b: 比較対象Bの設定
        num_games: 対戦ゲーム数

    Returns:
        float: net_a 側の勝率（0.0〜1.0）
    """
    player_a = MCTSPlayer(network=net_a, config=config_a)
    player_b = MCTSPlayer(network=net_b, config=config_b)
    win_rate, _, _, _ = _evaluate_match(player_a, player_b, num_games=num_games)
    return float(win_rate)


def compute_elo(win_rate: float, opponent_elo: float = 1000) -> float:
    """
    勝率（引き分け0.5換算のスコア率）から Elo を算出する。

    Elo期待勝率式:
        E = 1 / (1 + 10^((R_opp - R_self)/400))

    これを R_self について解く:
        R_self = R_opp - 400 * log10(1/E - 1)

    Args:
        win_rate: 勝率（0.0〜1.0）
        opponent_elo: 対戦相手の Elo

    Returns:
        float: 推定 Elo
    """
    score_rate = float(win_rate)
    # 0 や 1 は log の特異点になるため、極小値でクリップして計算する。
    clipped = min(max(score_rate, 1e-6), 1.0 - 1e-6)

    elo = float(opponent_elo - 400.0 * math.log10((1.0 / clipped) - 1.0))
    return elo


def _format_table(headers: List[str], rows: List[List[str]]) -> str:
    """
    等幅テーブル文字列を生成する。
    """
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def make_line(ch: str = "-") -> str:
        return "+" + "+".join(ch * (w + 2) for w in widths) + "+"

    lines: List[str] = [make_line("-")]

    header_cells = [f" {headers[i].ljust(widths[i])} " for i in range(len(headers))]
    lines.append("|" + "|".join(header_cells) + "|")
    lines.append(make_line("="))

    for row in rows:
        row_cells = [f" {row[i].ljust(widths[i])} " for i in range(len(row))]
        lines.append("|" + "|".join(row_cells) + "|")
        lines.append(make_line("-"))

    return "\n".join(lines)


def main():
    """
    コマンドライン引数なしで、指定された全評価を実行して結果を表示する。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    num_games = 50
    print(f"[evaluate] device={device}, games_per_match={num_games}")

    weak_model_path = resolve_model_path("weak")
    medium_model_path = resolve_model_path("medium")

    weak_network, weak_config = load_model("weak", device)

    medium_network: Optional[GomokuNet] = None
    medium_config: Optional[dict] = None
    if medium_model_path is not None:
        medium_network, medium_config = load_model("medium", device)

    headers = [
        "評価項目",
        "ゲーム数",
        "A勝率(引分0.5)",
        "A推定Elo",
        "備考",
    ]
    rows: List[List[str]] = []

    # 1) ランダム vs ランダム（ベースライン）
    random_a = RandomPlayer()
    random_b = RandomPlayer()
    rr_rate, rr_wins, rr_draws, rr_losses = _evaluate_match(random_a, random_b, num_games=num_games)
    rr_elo = compute_elo(rr_rate, opponent_elo=1000.0)
    rows.append(
        [
            "Random(A) vs Random(B)",
            str(num_games),
            f"{rr_rate:.3f}",
            f"{rr_elo:.1f}",
            f"A視点 W/D/L={rr_wins}/{rr_draws}/{rr_losses}",
        ]
    )

    # 2) 弱AI vs ランダム
    weak_rate, weak_wins, weak_draws, weak_losses = _evaluate_match(
        MCTSPlayer(weak_network, weak_config),
        RandomPlayer(),
        num_games=num_games,
    )
    weak_elo = compute_elo(weak_rate, opponent_elo=1000.0)
    weak_note = (
        "model=latest/final"
        if weak_model_path is not None
        else "model未検出: ランダム初期化NN"
    )
    rows.append(
        [
            "Weak(A) vs Random",
            str(num_games),
            f"{weak_rate:.3f}",
            f"{weak_elo:.1f}",
            f"A視点 W/D/L={weak_wins}/{weak_draws}/{weak_losses}, {weak_note}",
        ]
    )

    # 3) 中AI vs ランダム（モデルがあれば）
    medium_elo: Optional[float] = None
    if medium_network is not None and medium_config is not None:
        medium_rate, medium_wins, medium_draws, medium_losses = _evaluate_match(
            MCTSPlayer(medium_network, medium_config),
            RandomPlayer(),
            num_games=num_games,
        )
        medium_elo = compute_elo(medium_rate, opponent_elo=1000.0)
        rows.append(
            [
                "Medium(A) vs Random",
                str(num_games),
                f"{medium_rate:.3f}",
                f"{medium_elo:.1f}",
                f"A視点 W/D/L={medium_wins}/{medium_draws}/{medium_losses}",
            ]
        )
    else:
        rows.append(
            [
                "Medium(A) vs Random",
                str(num_games),
                "-",
                "-",
                "medium モデル未検出のためスキップ",
            ]
        )

    # 4) 弱AI vs 中AI（両方モデルがあれば）
    if (
        weak_model_path is not None
        and medium_model_path is not None
        and medium_network is not None
        and medium_config is not None
    ):
        weak_vs_medium_rate, wvm_wins, wvm_draws, wvm_losses = _evaluate_match(
            MCTSPlayer(weak_network, weak_config),
            MCTSPlayer(medium_network, medium_config),
            num_games=num_games,
        )

        if medium_elo is None:
            weak_vs_medium_elo = "-"
        else:
            weak_vs_medium_elo = f"{compute_elo(weak_vs_medium_rate, opponent_elo=medium_elo):.1f}"

        rows.append(
            [
                "Weak(A) vs Medium",
                str(num_games),
                f"{weak_vs_medium_rate:.3f}",
                weak_vs_medium_elo,
                f"A視点 W/D/L={wvm_wins}/{wvm_draws}/{wvm_losses}",
            ]
        )
    else:
        rows.append(
            [
                "Weak(A) vs Medium",
                str(num_games),
                "-",
                "-",
                "weak/medium の両モデルが揃っていないためスキップ",
            ]
        )

    print()
    print(_format_table(headers=headers, rows=rows))


if __name__ == "__main__":
    main()
