"""
pipeline.py — 学習パイプライン
自己対戦 → 訓練 → アリーナ評価 → チェックポイント保存の一連の流れを管理する。
"""

from __future__ import annotations

import copy
import os
from typing import Dict

import torch

from gomoku.config import (
    ARENA_WIN_THRESHOLD,
    EPOCHS_PER_GENERATION,
    LEARNING_RATE,
    MEDIUM_CONFIG,
    WEAK_CONFIG,
    WEIGHT_DECAY,
)
from gomoku.network import GomokuNet
from training.arena import Arena
from training.self_play import SelfPlayWorker
from training.trainer import Trainer


def run_training(config_name: str):
    """
    指定設定で強化学習を実行する。

    Args:
        config_name: "weak" または "medium"
    """
    config_name = config_name.lower().strip()
    if config_name == "weak":
        config: Dict[str, float] = WEAK_CONFIG
    elif config_name == "medium":
        config = MEDIUM_CONFIG
    else:
        raise ValueError("config_name must be 'weak' or 'medium'")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pipeline] device={device}, config={config_name}")

    network = GomokuNet(
        num_res_blocks=int(config["num_res_blocks"]),
        num_channels=int(config["num_channels"]),
    ).to(device)

    trainer = Trainer(network=network, device=device)
    arena = Arena(mcts_simulations=int(config["mcts_simulations"]))

    total_generations = int(config["training_generations"])
    games_per_generation = int(config["games_per_generation"])

    for generation in range(1, total_generations + 1):
        print(f"\n[Pipeline] Generation {generation}/{total_generations}")

        # 1) 自己対戦でデータ生成（現時点の採用モデルを使用）
        self_play_worker = SelfPlayWorker(network=network, config=config)
        generation_data = []

        for game_idx in range(1, games_per_generation + 1):
            game_data = self_play_worker.play_game()
            augmented = SelfPlayWorker.augment_data(game_data)
            generation_data.extend(augmented)

            # 進捗が見えないと長時間実行時に不安になるため簡易ログを出す。
            if game_idx % max(1, games_per_generation // 10) == 0:
                print(
                    f"[SelfPlay] {game_idx}/{games_per_generation} games, "
                    f"samples={len(generation_data)}"
                )

        trainer.add_data(generation_data)
        print(f"[ReplayBuffer] size={len(trainer.replay_buffer)}")

        # 2) 訓練前のモデルを保持（評価負け時にロールバックするため）
        old_network = copy.deepcopy(network).to(device)

        # 3) ミニバッチ訓練
        for epoch in range(1, EPOCHS_PER_GENERATION + 1):
            losses = trainer.train_epoch()
            print(
                f"[Train] epoch={epoch}/{EPOCHS_PER_GENERATION} "
                f"total={losses['total_loss']:.4f} "
                f"policy={losses['policy_loss']:.4f} "
                f"value={losses['value_loss']:.4f}"
            )

        # 4) 新旧モデルを対戦評価
        win_rate = arena.evaluate(new_net=network, old_net=old_network)
        print(
            f"[Arena] new_win_rate={win_rate:.3f}, "
            f"threshold={ARENA_WIN_THRESHOLD:.3f}"
        )

        # 5) 一定勝率未満ならロールバック
        if win_rate < ARENA_WIN_THRESHOLD:
            network.load_state_dict(old_network.state_dict())

            # 重みを巻き戻した直後は optimizer の内部状態も初期化して整合を取る。
            trainer.optimizer = torch.optim.Adam(
                network.parameters(),
                lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY,
            )
            print("[Arena] rejected: rollback to previous model")
        else:
            print("[Arena] accepted: keep new model")

        # 6) 世代チェックポイント保存
        save_checkpoint(network, config_name=config_name, generation=generation)

    # 学習完了時点のモデルを最終保存して終了。
    save_checkpoint(network, config_name=config_name, generation=total_generations)
    print("[Pipeline] training finished")


def save_checkpoint(network, config_name: str, generation: int):
    """
    モデル重みを世代番号付きファイルと latest ファイルに保存する。

    Args:
        network: 保存対象モデル
        config_name: "weak" or "medium"
        generation: 世代番号
    """
    python_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_dir = os.path.join(python_root, "models", config_name)
    os.makedirs(model_dir, exist_ok=True)

    checkpoint = {
        "generation": int(generation),
        "model_state_dict": network.state_dict(),
    }

    generation_path = os.path.join(model_dir, f"generation_{generation:04d}.pt")
    latest_path = os.path.join(model_dir, "latest.pt")
    final_path = os.path.join(model_dir, "final.pt")

    torch.save(checkpoint, generation_path)
    torch.save(checkpoint, latest_path)

    # 末尾世代のスナップショットとして final も常に上書きしておく。
    torch.save(checkpoint, final_path)

