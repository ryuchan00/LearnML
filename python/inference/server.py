"""
server.py — 推論サーバー（stdin/stdout JSON通信）
GomokuCli（C#）から子プロセスとして起動され、1行1JSONプロトコルで通信する。

重要な設計方針:
  - stdout はプロトコル応答専用（JSONのみ）にする
  - ログ・警告・例外情報は必ず stderr に出す
  - モデルが無い場合でもランダム初期化NNで動作を継続し、学習前でも遊べるようにする
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from gomoku.config import MEDIUM_CONFIG, WEAK_CONFIG
from gomoku.network import GomokuNet
from inference.player import AIPlayer


def log_stderr(message: str):
    """
    通信チャネルを汚さないよう、全ログを stderr に出力する。
    """
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def write_json_line(payload: Dict[str, Any]):
    """
    プロトコル応答を stdout へ 1 行 JSON で書き込む。
    print() はバッファリング挙動が環境依存になるため使わない。
    """
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def resolve_model_path(level: str) -> Optional[Path]:
    """
    モデルファイルパスを仕様どおりに解決する。
    優先順: latest.pt → final.pt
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
    レベル名から設定辞書を返す。
    """
    normalized = level.strip().lower()
    if normalized == "weak":
        return dict(WEAK_CONFIG)
    if normalized == "medium":
        return dict(MEDIUM_CONFIG)
    raise ValueError("level は 'weak' または 'medium' を指定してください。")


def load_model(config_name: str, device: torch.device) -> Tuple[GomokuNet, dict]:
    """
    指定レベルのモデルと設定をロードする。

    仕様:
      1. python/models/{level}/latest.pt を最優先で探す
      2. 無ければ final.pt を探す
      3. どちらも無い/読めない場合はランダム初期化NNで続行する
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
        log_stderr(
            f"[server] モデル未検出: level={level}。"
            "ランダム初期化NNで推論を継続します。"
        )
        return network, config

    try:
        checkpoint = torch.load(model_path, map_location=device)

        # 学習パイプラインでは {"model_state_dict": ...} 形式で保存している。
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            generation = checkpoint.get("generation")
        elif isinstance(checkpoint, dict):
            # 将来フォーマット変更が入っても柔軟に読めるよう辞書そのものも許容する。
            state_dict = checkpoint
            generation = None
        else:
            raise ValueError("未対応のチェックポイント形式です。")

        network.load_state_dict(state_dict, strict=True)
        network.eval()

        if generation is None:
            log_stderr(f"[server] モデル読込成功: level={level}, path={model_path}")
        else:
            log_stderr(
                f"[server] モデル読込成功: level={level}, generation={generation}, "
                f"path={model_path}"
            )
    except Exception as exc:
        # 例外時もサーバーは停止せず、ランダムNNで稼働を継続する。
        log_stderr(
            f"[server] モデル読込失敗: level={level}, path={model_path}, error={exc}. "
            "ランダム初期化NNで続行します。"
        )

    return network, config


def parse_last_move(last_move_obj: Any) -> Optional[Tuple[int, int]]:
    """
    JSON入力の last_move を (row, col) 形式へ変換する。
    """
    if last_move_obj is None:
        return None

    if not isinstance(last_move_obj, (list, tuple)) or len(last_move_obj) != 2:
        raise ValueError("last_move は [row, col] 形式か null である必要があります。")

    return int(last_move_obj[0]), int(last_move_obj[1])


def handle_get_move(request: Dict[str, Any], ai_player: AIPlayer) -> Dict[str, Any]:
    """
    get_move コマンドを処理して着手レスポンスを生成する。
    """
    if "board" not in request:
        raise ValueError("get_move には board フィールドが必要です。")
    if "current_player" not in request:
        raise ValueError("get_move には current_player フィールドが必要です。")

    board_grid = np.asarray(request["board"], dtype=np.int8)
    # shape: (15, 15)
    current_player = int(request["current_player"])
    last_move = parse_last_move(request.get("last_move"))

    row, col = ai_player.get_move(
        grid=board_grid,
        current_player=current_player,
        last_move=last_move,
    )
    return {"move": [int(row), int(col)]}


def main():
    """
    メインループ:
      stdin から 1 行 JSON を読み、
      command ごとに処理し、
      stdout へ 1 行 JSON を返す。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    log_stderr(f"[server] 推論サーバー起動: device={device}")

    # 起動直後でも get_move を処理できるよう、弱モデルをデフォルトで準備する。
    current_level = "weak"
    network, config = load_model(current_level, device)
    ai_player = AIPlayer(network=network, config=config, device=device)

    while True:
        raw_line = sys.stdin.readline()
        if raw_line == "":
            # 親プロセス側で stdin が閉じられたケース。自然終了する。
            log_stderr("[server] stdin が閉じられたため終了します。")
            break

        line = raw_line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            log_stderr(f"[server] JSONパース失敗: {exc}")
            write_json_line({"error": "invalid_json", "message": str(exc)})
            continue

        if not isinstance(request, dict):
            write_json_line({"error": "invalid_request", "message": "JSON object が必要です。"})
            continue

        command = str(request.get("command", "")).strip().lower()
        try:
            if command == "get_move":
                response = handle_get_move(request, ai_player)
                write_json_line(response)
                continue

            if command == "set_model":
                level = str(request.get("level", "")).strip().lower()
                if not level:
                    raise ValueError("set_model には level フィールドが必要です。")

                network, config = load_model(level, device)
                ai_player = AIPlayer(network=network, config=config, device=device)
                current_level = level

                log_stderr(f"[server] モデル切替完了: level={current_level}")
                write_json_line({"status": "ok"})
                continue

            if command == "new_game":
                ai_player.reset()
                write_json_line({"status": "ok"})
                continue

            if command == "quit":
                write_json_line({"status": "bye"})
                log_stderr("[server] quit 受信のため終了します。")
                break

            raise ValueError(f"未対応コマンドです: {command}")
        except Exception as exc:
            # 失敗時もサーバーを落とさず、エラーJSONを返して次コマンドを待つ。
            log_stderr(f"[server] コマンド処理失敗: command={command}, error={exc}")
            write_json_line({"error": "command_failed", "message": str(exc)})


if __name__ == "__main__":
    main()
