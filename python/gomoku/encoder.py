"""
encoder.py — 盤面→テンソル変換
盤面の状態を4チャンネルの (4, 15, 15) テンソルにエンコードする。
学習時と推論時の両方で同一の前処理を使うことで、入出力の整合性を保つ。

4チャンネルの意味:
  ch0: 現在の手番プレイヤーの石の位置（1=石あり, 0=なし）
  ch1: 相手プレイヤーの石の位置
  ch2: 最後の着手位置（1箇所のみ1。初手前は全0）
  ch3: 手番色（黒番なら全1、白番なら全0）
"""

import numpy as np

from .board import GomokuBoard
from .config import BOARD_SIZE


def encode_board(board: GomokuBoard) -> np.ndarray:
    """
    GomokuBoard をニューラルネットワーク入力テンソルへ変換する。

    Args:
        board: 現在局面

    Returns:
        np.ndarray: shape=(4, 15, 15), dtype=float32
    """
    encoded = np.zeros((4, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    # shape: (4, 15, 15)

    current = board.current_player
    opponent = board.WHITE if current == board.BLACK else board.BLACK

    # 現在手番の石配置を1チャネル目へ。
    encoded[0] = (board.grid == current).astype(np.float32)
    # shape: (15, 15)

    # 相手石の配置を2チャネル目へ。
    encoded[1] = (board.grid == opponent).astype(np.float32)
    # shape: (15, 15)

    # 直前着手を3チャネル目へ（初手前は全0のまま）。
    if board.last_move is not None:
        row, col = board.last_move
        encoded[2, row, col] = 1.0
    # shape: (15, 15)

    # 手番色を4チャネル目へ。
    # 黒番=1.0, 白番=0.0 の定数面を入れることで先手後手の非対称性を表現する。
    encoded[3].fill(1.0 if current == board.BLACK else 0.0)
    # shape: (15, 15)

    return encoded
