"""
train_small_test.py — 小規模テスト学習
ミニテストより規模を上げ、ランダムに勝てるレベルを目指す。
"""

import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gomoku.network import GomokuNet
from gomoku.config import LEARNING_RATE, WEIGHT_DECAY
from training.self_play import SelfPlayWorker
from training.trainer import Trainer
from training.arena import Arena

SMALL_CONFIG = {
    "num_res_blocks": 3,
    "num_channels": 64,
    "mcts_simulations": 25,
    "training_generations": 10,
    "games_per_generation": 10,
    "temperature_threshold_move": 6,
    "inference_temperature": 1.0,
}


def main():
    device = torch.device("cpu")
    print(f"[SmallTest] device={device}")
    print(f"[SmallTest] config={SMALL_CONFIG}")

    network = GomokuNet(
        num_res_blocks=SMALL_CONFIG["num_res_blocks"],
        num_channels=SMALL_CONFIG["num_channels"],
    ).to(device)

    trainer = Trainer(network=network, device=device)
    arena = Arena(mcts_simulations=SMALL_CONFIG["mcts_simulations"])

    for gen in range(1, SMALL_CONFIG["training_generations"] + 1):
        print(f"\n--- Generation {gen}/{SMALL_CONFIG['training_generations']} ---")

        worker = SelfPlayWorker(network=network, config=SMALL_CONFIG)
        gen_data = []
        for g in range(1, SMALL_CONFIG["games_per_generation"] + 1):
            game_data = worker.play_game()
            augmented = SelfPlayWorker.augment_data(game_data)
            gen_data.extend(augmented)
            if g % 5 == 0:
                print(f"  self-play {g}/{SMALL_CONFIG['games_per_generation']}, samples={len(gen_data)}")

        trainer.add_data(gen_data)
        print(f"  replay_buffer={len(trainer.replay_buffer)}")

        old_network = copy.deepcopy(network)

        for epoch in range(1, 6):
            losses = trainer.train_epoch()
        print(f"  train final: total={losses['total_loss']:.4f} "
              f"policy={losses['policy_loss']:.4f} value={losses['value_loss']:.4f}")

        win_rate = arena.evaluate(new_net=network, old_net=old_network, num_games=6)
        print(f"  arena win_rate={win_rate:.3f}")

        if win_rate < 0.55:
            network.load_state_dict(old_network.state_dict())
            trainer.optimizer = torch.optim.Adam(
                network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
            )
            print("  → rejected")
        else:
            print("  → accepted")

    # 保存
    python_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(python_root, "models", "weak")
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, "latest.pt")
    torch.save({
        "generation": SMALL_CONFIG["training_generations"],
        "model_state_dict": network.state_dict(),
        "config": SMALL_CONFIG,
    }, save_path)
    print(f"\n[SmallTest] モデル保存: {save_path}")
    print("[SmallTest] 完了")


if __name__ == "__main__":
    main()
