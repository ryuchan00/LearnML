// ============================================================================
// Board.cs — 五目並べの盤面ロジック
// ============================================================================
// 15×15 の盤面を管理し、石の配置と勝敗判定を行うコアクラス。
// このクラスはUnityに組み込む前提のため、外部依存は一切使用しない。
//
// 設計方針:
//   - 盤面は int[15,15] の2次元配列で表現
//     0 = 空、1 = 黒（先手）、2 = 白（後手）
//   - 勝利判定は最後に置かれた石の位置から4方向をスキャンするO(1)アルゴリズム
//   - Clone() で盤面のコピーを作成可能（AI探索用）
// ============================================================================

using System;
using System.Collections.Generic;

namespace GomokuCore
{
    /// <summary>
    /// 五目並べの盤面を管理するクラス。
    /// 石の配置、合法手の列挙、勝敗判定を担当する。
    /// </summary>
    public class Board
    {
        // ==============================
        // 定数
        // ==============================

        /// <summary>盤面のサイズ（15×15が五目並べの標準）</summary>
        public const int Size = 15;

        /// <summary>勝利に必要な連続石数</summary>
        public const int WinCount = 5;

        /// <summary>空のマスを表す値</summary>
        public const int Empty = 0;

        /// <summary>黒石（先手）を表す値</summary>
        public const int Black = 1;

        /// <summary>白石（後手）を表す値</summary>
        public const int White = 2;

        // ==============================
        // フィールド
        // ==============================

        /// <summary>
        /// 盤面の状態を格納する2次元配列。
        /// grid[row, col] の値は Empty(0), Black(1), White(2) のいずれか。
        /// row=0 が上端、col=0 が左端。
        /// </summary>
        private readonly int[,] _grid;

        // 勝利判定で使う4方向の差分ベクトル
        // 横(→)、縦(↓)、右下斜め(↘)、右上斜め(↗)
        private static readonly int[][] Directions = new int[][]
        {
            new int[] { 0, 1 },   // 横方向
            new int[] { 1, 0 },   // 縦方向
            new int[] { 1, 1 },   // 右下斜め
            new int[] { 1, -1 },  // 右上斜め（左下から右上）
        };

        // ==============================
        // プロパティ
        // ==============================

        /// <summary>現在の手番プレイヤー（Black=1 または White=2）</summary>
        public int CurrentPlayer { get; private set; }

        /// <summary>これまでに置かれた石の数</summary>
        public int MoveCount { get; private set; }

        /// <summary>最後に石が置かれた位置。まだ一手も打たれていなければ null。</summary>
        public (int row, int col)? LastMove { get; private set; }

        /// <summary>現在のゲーム結果</summary>
        public GameResult Result { get; private set; }

        // ==============================
        // コンストラクタ
        // ==============================

        /// <summary>
        /// 空の盤面を作成する。先手は黒（Black=1）。
        /// </summary>
        public Board()
        {
            _grid = new int[Size, Size];
            CurrentPlayer = Black; // 黒が先手
            MoveCount = 0;
            LastMove = null;
            Result = GameResult.InProgress;
        }

        /// <summary>
        /// 既存の盤面からコピーを作成するプライベートコンストラクタ。
        /// AI の探索で盤面を複製する際に使用。
        /// </summary>
        private Board(int[,] grid, int currentPlayer, int moveCount,
                      (int, int)? lastMove, GameResult result)
        {
            _grid = (int[,])grid.Clone();
            CurrentPlayer = currentPlayer;
            MoveCount = moveCount;
            LastMove = lastMove;
            Result = result;
        }

        // ==============================
        // 公開メソッド
        // ==============================

        /// <summary>
        /// 指定位置のマスの状態を取得する。
        /// </summary>
        /// <param name="row">行（0〜14）</param>
        /// <param name="col">列（0〜14）</param>
        /// <returns>Empty(0), Black(1), White(2) のいずれか</returns>
        public int GetCell(int row, int col)
        {
            return _grid[row, col];
        }

        /// <summary>
        /// 盤面の生データを2次元配列としてコピーして返す。
        /// Python との通信でJSON化する際に使用。
        /// </summary>
        public int[,] GetGridCopy()
        {
            return (int[,])_grid.Clone();
        }

        /// <summary>
        /// 指定位置が盤面内かつ空であるか（合法手か）を判定する。
        /// </summary>
        /// <param name="row">行</param>
        /// <param name="col">列</param>
        /// <returns>合法手なら true</returns>
        public bool IsLegalMove(int row, int col)
        {
            // 盤面の範囲内かつ空マスであること
            return row >= 0 && row < Size
                && col >= 0 && col < Size
                && _grid[row, col] == Empty
                && Result == GameResult.InProgress;
        }

        /// <summary>
        /// 全ての合法手（空マスの座標）をリストで返す。
        /// </summary>
        public List<(int row, int col)> GetLegalMoves()
        {
            var moves = new List<(int, int)>();
            for (int r = 0; r < Size; r++)
            {
                for (int c = 0; c < Size; c++)
                {
                    if (_grid[r, c] == Empty)
                    {
                        moves.Add((r, c));
                    }
                }
            }
            return moves;
        }

        /// <summary>
        /// 現在の手番プレイヤーの石を指定位置に置く。
        /// 石を置いた後、勝敗判定を行い、手番を交代する。
        /// </summary>
        /// <param name="row">行（0〜14）</param>
        /// <param name="col">列（0〜14）</param>
        /// <returns>着手が成功したら true、不正な手なら false</returns>
        public bool PlaceStone(int row, int col)
        {
            // 合法手チェック
            if (!IsLegalMove(row, col))
            {
                return false;
            }

            // 石を配置
            _grid[row, col] = CurrentPlayer;
            LastMove = (row, col);
            MoveCount++;

            // --- 勝敗判定 ---
            // 最後に置いた石の位置から4方向を調べる
            if (CheckWinAt(row, col, CurrentPlayer))
            {
                // 現在のプレイヤーが勝利
                Result = (CurrentPlayer == Black) ? GameResult.BlackWin : GameResult.WhiteWin;
            }
            else if (MoveCount >= Size * Size)
            {
                // 盤面が全て埋まった → 引き分け
                Result = GameResult.Draw;
            }

            // 手番交代: 黒(1) → 白(2)、白(2) → 黒(1)
            CurrentPlayer = (CurrentPlayer == Black) ? White : Black;

            return true;
        }

        /// <summary>
        /// 盤面の完全なコピーを作成する。
        /// AIが先読みで盤面を探索する際、元の盤面を壊さないために使う。
        /// </summary>
        public Board Clone()
        {
            return new Board(_grid, CurrentPlayer, MoveCount, LastMove, Result);
        }

        // ==============================
        // 内部メソッド
        // ==============================

        /// <summary>
        /// 指定位置から4方向をスキャンし、5つ以上連続しているかを判定する。
        ///
        /// アルゴリズム:
        ///   各方向(横・縦・斜め2種)について、
        ///   置いた石の位置から正方向・逆方向にそれぞれ連続する同色の石を数え、
        ///   合計（自分自身を含む）が5以上なら勝利。
        ///
        /// 計算量: O(1) — 最大で 4方向 × 8マス = 32回のチェック
        /// </summary>
        /// <param name="row">判定の起点となる行</param>
        /// <param name="col">判定の起点となる列</param>
        /// <param name="player">判定対象のプレイヤー（Black or White）</param>
        /// <returns>5連以上が成立していれば true</returns>
        private bool CheckWinAt(int row, int col, int player)
        {
            foreach (var dir in Directions)
            {
                int dr = dir[0]; // 行方向の差分
                int dc = dir[1]; // 列方向の差分

                // 自分自身を含めて1からスタート
                int count = 1;

                // 正方向にスキャン（例: 横なら右へ）
                count += CountInDirection(row, col, dr, dc, player);

                // 逆方向にスキャン（例: 横なら左へ）
                count += CountInDirection(row, col, -dr, -dc, player);

                if (count >= WinCount)
                {
                    return true;
                }
            }
            return false;
        }

        /// <summary>
        /// 指定位置から一方向に連続する同色の石を数える。
        /// 起点自身はカウントしない（呼び出し元で+1している）。
        /// </summary>
        /// <param name="row">起点の行</param>
        /// <param name="col">起点の列</param>
        /// <param name="dr">行方向の移動量（-1, 0, +1）</param>
        /// <param name="dc">列方向の移動量（-1, 0, +1）</param>
        /// <param name="player">判定対象のプレイヤー</param>
        /// <returns>連続する同色石の数</returns>
        private int CountInDirection(int row, int col, int dr, int dc, int player)
        {
            int count = 0;
            int r = row + dr;
            int c = col + dc;

            // 盤面内かつ同色の石が続く限りカウント
            while (r >= 0 && r < Size && c >= 0 && c < Size && _grid[r, c] == player)
            {
                count++;
                r += dr;
                c += dc;
            }
            return count;
        }
    }
}
