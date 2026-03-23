"""
evaluate_mini.py — ミニ評価スクリプト
ミニテスト学習で保存したモデルの強さをランダムプレイヤーとの対戦で計測する。
MCTS探索を軽量にして素早く結果を得る。
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from training.evaluate import (
    MCTSPlayer, RandomPlayer, _evaluate_match, compute_elo, _format_table, load_model
)

def main():
    device = torch.device("cpu")
    torch.set_grad_enabled(False)

    num_games = 20  # 素早く結果を得るため20ゲーム

    # ミニ設定で MCTS 探索回数を軽量化
    mini_eval_config = {
        "num_res_blocks": 2,
        "num_channels": 32,
        "mcts_simulations": 8,    # 評価時も軽量探索
        "inference_temperature": 1.0,
    }

    print(f"[evaluate_mini] device={device}, games={num_games}")
    print()

    # 1) ランダム vs ランダム
    print("1) Random vs Random ...")
    rr_rate, rr_w, rr_d, rr_l = _evaluate_match(RandomPlayer(), RandomPlayer(), num_games)
    rr_elo = compute_elo(rr_rate, 1000)
    print(f"   勝率={rr_rate:.3f} W/D/L={rr_w}/{rr_d}/{rr_l} Elo={rr_elo:.0f}")

    # 2) 弱AI（ミニ学習済み）vs ランダム
    print("2) Weak AI vs Random ...")
    # ミニ学習モデルはミニ設定（2ブロック/32ch）で保存されているため、
    # WEAK_CONFIG（5ブロック/128ch）ではサイズ不一致になる。
    # チェックポイントのconfigを使うか、ミニ設定でネットワークを構築する。
    from gomoku.network import GomokuNet as _Net
    from pathlib import Path
    model_path = Path(__file__).resolve().parents[1] / "models" / "weak" / "latest.pt"
    if model_path.exists():
        ckpt = torch.load(model_path, map_location=device)
        saved_config = ckpt.get("config", mini_eval_config)
        weak_net = _Net(
            num_res_blocks=int(saved_config.get("num_res_blocks", 2)),
            num_channels=int(saved_config.get("num_channels", 32)),
        ).to(device)
        weak_net.load_state_dict(ckpt["model_state_dict"])
        weak_net.eval()
        weak_cfg = dict(saved_config)
        print(f"   モデル読込成功: {model_path}")
    else:
        weak_net = _Net(num_res_blocks=2, num_channels=32).to(device)
        weak_net.eval()
        weak_cfg = dict(mini_eval_config)
        print("   モデル未検出: ランダム初期化NN")
    weak_cfg.update(mini_eval_config)
    weak_player = MCTSPlayer(weak_net, weak_cfg)
    wr_rate, wr_w, wr_d, wr_l = _evaluate_match(weak_player, RandomPlayer(), num_games)
    wr_elo = compute_elo(wr_rate, 1000)
    print(f"   勝率={wr_rate:.3f} W/D/L={wr_w}/{wr_d}/{wr_l} Elo={wr_elo:.0f}")

    # 結果テーブル
    print()
    headers = ["対戦", "ゲーム数", "A勝率", "A Elo", "W/D/L"]
    rows = [
        ["Random(A) vs Random(B)", str(num_games), f"{rr_rate:.3f}", f"{rr_elo:.0f}", f"{rr_w}/{rr_d}/{rr_l}"],
        ["WeakAI(A) vs Random", str(num_games), f"{wr_rate:.3f}", f"{wr_elo:.0f}", f"{wr_w}/{wr_d}/{wr_l}"],
    ]
    print(_format_table(headers, rows))

    print()
    print("結論:")
    if wr_rate > rr_rate + 0.1:
        print(f"  ミニ学習でも弱AIはランダムより明らかに強い（勝率 {wr_rate:.1%} vs {rr_rate:.1%}）")
    elif wr_rate > rr_rate:
        print(f"  弱AIはランダムよりやや強い（勝率 {wr_rate:.1%} vs {rr_rate:.1%}）")
        print("  フル学習（20世代×100ゲーム）でさらに差が開く見込み")
    else:
        print(f"  ミニ学習（3世代×5ゲーム）ではまだランダムと大差なし")
        print("  フル学習が必要")

if __name__ == "__main__":
    main()
