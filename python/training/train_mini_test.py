"""
train_mini_test.py — ミニテスト学習
フル学習は時間がかかるため、超小規模設定で動作確認と簡易評価を行う。
"""

import copy
import os
import sys

import torch

# プロジェクトルートをパスに追加
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gomoku.network import GomokuNet
from gomoku.config import LEARNING_RATE, WEIGHT_DECAY, EPOCHS_PER_GENERATION
from training.self_play import SelfPlayWorker
from training.trainer import Trainer
from training.arena import Arena

# テスト用ミニ設定: 極小規模で素早く完了する
MINI_CONFIG = {
    "num_res_blocks": 2,           # 2ブロック（最小限）
    "num_channels": 32,            # 32ch（軽量）
    "mcts_simulations": 8,         # 8回探索（最小限）
    "training_generations": 3,     # 3世代
    "games_per_generation": 5,     # 各世代5ゲーム
    "temperature_threshold_move": 6,
    "inference_temperature": 1.0,
}


def main():
    device = torch.device("cpu")
    print(f"[MiniTest] device={device}")

    network = GomokuNet(
        num_res_blocks=MINI_CONFIG["num_res_blocks"],
        num_channels=MINI_CONFIG["num_channels"],
    ).to(device)

    trainer = Trainer(network=network, device=device)
    arena = Arena(mcts_simulations=MINI_CONFIG["mcts_simulations"])

    for gen in range(1, MINI_CONFIG["training_generations"] + 1):
        print(f"\n--- Generation {gen}/{MINI_CONFIG['training_generations']} ---")

        # 自己対戦
        worker = SelfPlayWorker(network=network, config=MINI_CONFIG)
        gen_data = []
        for g in range(1, MINI_CONFIG["games_per_generation"] + 1):
            game_data = worker.play_game()
            augmented = SelfPlayWorker.augment_data(game_data)
            gen_data.extend(augmented)
            print(f"  self-play {g}/{MINI_CONFIG['games_per_generation']}, samples={len(gen_data)}")

        trainer.add_data(gen_data)

        # 訓練前モデル保持
        old_network = copy.deepcopy(network)

        # 訓練（3エポック）
        for epoch in range(1, 4):
            losses = trainer.train_epoch()
            print(f"  train epoch={epoch} total={losses['total_loss']:.4f} "
                  f"policy={losses['policy_loss']:.4f} value={losses['value_loss']:.4f}")

        # アリーナ
        win_rate = arena.evaluate(new_net=network, old_net=old_network, num_games=6)
        print(f"  arena win_rate={win_rate:.3f}")

        if win_rate < 0.55:
            network.load_state_dict(old_network.state_dict())
            trainer.optimizer = torch.optim.Adam(
                network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
            )
            print("  → rejected, rollback")
        else:
            print("  → accepted")

    # ミニモデル保存（weak として保存して evaluate.py で使えるようにする）
    python_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(python_root, "models", "weak")
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, "latest.pt")
    torch.save({
        "generation": MINI_CONFIG["training_generations"],
        "model_state_dict": network.state_dict(),
        "config": MINI_CONFIG,
    }, save_path)
    print(f"\n[MiniTest] モデル保存: {save_path}")
    print("[MiniTest] 完了")


if __name__ == "__main__":
    main()
