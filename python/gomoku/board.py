"""
board.py — 五目並べの盤面ロジック（Python版）
C# の Board.cs のミラー実装。自己対戦訓練は Python 内で完結させるため、
盤面ロジックを Python 側にも実装する。

重要:
- C# 版と同じルール・同じ手番遷移で動作させる
- ルール不一致は、自己対戦データの品質を直接悪化させる
"""

from typing import List, Optional, Tuple

import numpy as np

from .config import BOARD_SIZE


class GomokuBoard:
    """五目並べの盤面状態と遷移を管理するクラス。"""

    SIZE = BOARD_SIZE
    WIN_COUNT = 5

    EMPTY = 0
    BLACK = 1
    WHITE = 2

    # 勝利判定で走査する4方向（横・縦・斜め2種）
    DIRECTIONS = (
        (0, 1),
        (1, 0),
        (1, 1),
        (1, -1),
    )

    def __init__(self):
        """空盤面を初期化する。先手は黒。"""
        self.grid = np.zeros((self.SIZE, self.SIZE), dtype=np.int8)
        self.current_player = self.BLACK
        self.last_move: Optional[Tuple[int, int]] = None
        self.move_count = 0
        self.result: Optional[int] = None  # None=進行中, 1=黒勝, 2=白勝, 0=引分

    def copy(self) -> "GomokuBoard":
        """盤面のディープコピーを返す（探索で元盤面を壊さないため）。"""
        cloned = GomokuBoard()
        cloned.grid = self.grid.copy()  # shape: (15, 15)
        cloned.current_player = self.current_player
        cloned.last_move = self.last_move
        cloned.move_count = self.move_count
        cloned.result = self.result
        return cloned

    def play(self, row: int, col: int) -> bool:
        """
        現在手番の石を置いて局面を1手進める。

        Returns:
            bool: 合法手なら True、不正手なら False
        """
        if not self.is_legal(row, col):
            return False

        player = self.current_player
        self.grid[row, col] = player
        self.last_move = (row, col)
        self.move_count += 1

        # 最終着手地点だけを起点に勝利判定を行うことで、
        # 毎手の判定コストを一定に保つ（C# 実装と同じ戦略）。
        if self._check_win(row, col, player):
            self.result = player
        elif self.move_count >= self.SIZE * self.SIZE:
            self.result = 0

        # C# 実装と同様、終局後であっても手番は交代させる。
        self.current_player = self.WHITE if self.current_player == self.BLACK else self.BLACK
        return True

    def is_legal(self, row: int, col: int) -> bool:
        """指定座標が合法手（盤内・空点・対局継続中）か判定する。"""
        return (
            0 <= row < self.SIZE
            and 0 <= col < self.SIZE
            and self.grid[row, col] == self.EMPTY
            and self.result is None
        )

    def get_legal_moves(self) -> List[Tuple[int, int]]:
        """
        空マス一覧を返す。

        注意:
            C# の GetLegalMoves と同じく、終局状態でも単純に空マスを列挙する。
            （実際に着手可能かは is_legal 側で result を確認する）
        """
        moves: List[Tuple[int, int]] = []
        for row in range(self.SIZE):
            for col in range(self.SIZE):
                if self.grid[row, col] == self.EMPTY:
                    moves.append((row, col))
        return moves

    def is_terminal(self) -> bool:
        """終局状態かどうかを返す。"""
        return self.result is not None

    def _check_win(self, row: int, col: int, player: int) -> bool:
        """
        最終着手から4方向を走査し、5連以上があるか判定する。

        C# の CheckWinAt と同じく、
        1方向について「正方向 + 逆方向 + 自分自身」の合計で連結数を数える。
        """
        for dr, dc in self.DIRECTIONS:
            count = 1
            count += self._count_direction(row, col, dr, dc, player)
            count += self._count_direction(row, col, -dr, -dc, player)
            if count >= self.WIN_COUNT:
                return True
        return False

    def _count_direction(self, row: int, col: int, dr: int, dc: int, player: int) -> int:
        """1方向に連続する同色石の数を数える（起点自身は含めない）。"""
        count = 0
        r = row + dr
        c = col + dc

        while 0 <= r < self.SIZE and 0 <= c < self.SIZE and self.grid[r, c] == player:
            count += 1
            r += dr
            c += dc

        return count

    @classmethod
    def from_grid(
        cls,
        grid: np.ndarray,
        current_player: int,
        last_move: Optional[Tuple[int, int]] = None,
    ) -> "GomokuBoard":
        """
        外部（C# 推論サーバー通信など）から受け取った盤面情報で Board を復元する。

        Args:
            grid: 盤面配列。shape は (15, 15)、値は 0/1/2 を想定
            current_player: 次に着手するプレイヤー（1=黒, 2=白）
            last_move: 直前の着手座標 (row, col)。不明な場合は None

        Returns:
            GomokuBoard: 復元済みの盤面
        """
        board = cls()

        grid_arr = np.asarray(grid, dtype=np.int8)
        # shape: (15, 15)
        if grid_arr.shape != (cls.SIZE, cls.SIZE):
            raise ValueError(f"grid shape must be ({cls.SIZE}, {cls.SIZE}), got {grid_arr.shape}")

        if current_player not in (cls.BLACK, cls.WHITE):
            raise ValueError("current_player must be 1 (BLACK) or 2 (WHITE)")

        if not np.isin(grid_arr, [cls.EMPTY, cls.BLACK, cls.WHITE]).all():
            raise ValueError("grid must contain only 0 (EMPTY), 1 (BLACK), 2 (WHITE)")

        board.grid = grid_arr.copy()
        # shape: (15, 15)
        board.current_player = current_player
        board.move_count = int(np.count_nonzero(board.grid != cls.EMPTY))

        if last_move is not None:
            lr, lc = int(last_move[0]), int(last_move[1])
            if not (0 <= lr < cls.SIZE and 0 <= lc < cls.SIZE):
                raise ValueError("last_move is out of board range")
            board.last_move = (lr, lc)
        else:
            board.last_move = None

        # まずは進行中として扱い、既に決着が付いている盤面だけ result を上書きする。
        board.result = None

        if board.last_move is not None:
            lr, lc = board.last_move
            stone = int(board.grid[lr, lc])
            if stone in (cls.BLACK, cls.WHITE) and board._check_win(lr, lc, stone):
                board.result = stone

        # last_move が無い復元ケースでも安全のため全探索で勝者を検出する。
        if board.result is None and board.last_move is None:
            winner_found = False
            for r in range(cls.SIZE):
                for c in range(cls.SIZE):
                    stone = int(board.grid[r, c])
                    if stone != cls.EMPTY and board._check_win(r, c, stone):
                        board.result = stone
                        winner_found = True
                        break
                if winner_found:
                    break

        if board.result is None and board.move_count >= cls.SIZE * cls.SIZE:
            board.result = 0

        return board
