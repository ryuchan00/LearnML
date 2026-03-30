// ============================================================================
// Board.cs --- マッチ3パズル盤面ロジック
// ============================================================================
// ズーキーパー風マッチ3パズルの盤面状態管理と全ゲームロジックを担当する。
// Unity互換の pure C# ライブラリとして外部依存なしで実装する。
//
// ターン解決パイプライン:
//   スワップ実行 → マッチ検出 → 除去 → 重力 → 補充 → (繰り返し) → 安定
//
// RL訓練のため seed 指定による完全決定的動作をサポートする。
// ============================================================================

using System;
using System.Collections.Generic;

namespace Match3Core
{
    /// <summary>
    /// マッチ3パズルの盤面。ゲームロジックの全てをこのクラスが管理する。
    /// </summary>
    public class Board
    {
        // ====================================================================
        // 定数（Constants）
        // ====================================================================

        /// <summary>盤面の行数。</summary>
        public const int Rows = 8;

        /// <summary>盤面の列数。</summary>
        public const int Cols = 8;

        /// <summary>ピース種類数（None を除く）。</summary>
        public const int PieceCount = 6;

        /// <summary>マッチに必要な最小連続数。</summary>
        public const int MinMatch = 3;

        /// <summary>デフォルトの最大ターン数。</summary>
        public const int DefaultMaxTurns = 30;

        /// <summary>1ピースあたりの基本スコア。</summary>
        public const int BaseScore = 10;

        /// <summary>チェインボーナス（チェイン数に乗算）。</summary>
        public const int ChainBonus = 50;

        // ====================================================================
        // フィールド（Fields）
        // ====================================================================

        private readonly int[,] _grid;
        private readonly Random _random;
        private readonly int _maxTurns;

        // ====================================================================
        // プロパティ（Properties）
        // ====================================================================

        /// <summary>現在のスコア。</summary>
        public int Score { get; private set; }

        /// <summary>消費済みターン数。</summary>
        public int TurnCount { get; private set; }

        /// <summary>最大ターン数。</summary>
        public int MaxTurns => _maxTurns;

        /// <summary>ゲームの進行状態。</summary>
        public GameResult Result { get; private set; }

        // ====================================================================
        // コンストラクタ（Constructors）
        // ====================================================================

        /// <summary>
        /// 新しい盤面を生成する。
        /// </summary>
        /// <param name="seed">乱数シード。null の場合は非決定的。</param>
        /// <param name="maxTurns">最大ターン数。</param>
        public Board(int? seed = null, int maxTurns = DefaultMaxTurns)
        {
            _grid = new int[Rows, Cols];
            _random = seed.HasValue ? new Random(seed.Value) : new Random();
            _maxTurns = maxTurns;
            Score = 0;
            TurnCount = 0;
            Result = GameResult.InProgress;

            InitializeBoard();
        }

        /// <summary>
        /// Clone 用のプライベートコンストラクタ。
        /// </summary>
        private Board(int[,] grid, Random random, int score, int turnCount, int maxTurns, GameResult result)
        {
            _grid = (int[,])grid.Clone();
            _random = random;
            _maxTurns = maxTurns;
            Score = score;
            TurnCount = turnCount;
            Result = result;
        }

        // ====================================================================
        // 公開メソッド — 盤面アクセス（Public Methods — Grid Access）
        // ====================================================================

        /// <summary>
        /// 指定座標のピースを返す。
        /// </summary>
        /// <param name="row">行（0〜Rows-1）</param>
        /// <param name="col">列（0〜Cols-1）</param>
        /// <returns>ピース値（PieceType の整数値）</returns>
        public int GetCell(int row, int col)
        {
            if (row < 0 || row >= Rows || col < 0 || col >= Cols)
            {
                return (int)PieceType.None;
            }

            return _grid[row, col];
        }

        /// <summary>
        /// 盤面全体のコピーを返す。
        /// </summary>
        /// <returns>盤面の複製 int[Rows, Cols]</returns>
        public int[,] GetGridCopy()
        {
            return (int[,])_grid.Clone();
        }

        /// <summary>
        /// 盤面の深いコピーを返す。
        /// </summary>
        /// <remarks>
        /// Random の状態は完全には複製できないため、
        /// Clone 後の盤面は元とは異なる乱数列を生成する。
        /// RL の MCTS 探索では各パスで異なる補充が起きる方が自然。
        /// </remarks>
        public Board Clone()
        {
            int nextSeed = _random.Next();
            return new Board(
                _grid,
                new Random(nextSeed),
                Score,
                TurnCount,
                _maxTurns,
                Result);
        }

        // ====================================================================
        // 公開メソッド — 操作判定（Public Methods — Move Validation）
        // ====================================================================

        /// <summary>
        /// 指定の2マスのスワップが合法かどうかを判定する。
        /// 合法条件: 隣接している、ゲーム進行中、スワップでマッチが発生する。
        /// </summary>
        public bool IsLegalSwap(int r1, int c1, int r2, int c2)
        {
            if (Result != GameResult.InProgress)
            {
                return false;
            }

            if (!IsInBounds(r1, c1) || !IsInBounds(r2, c2))
            {
                return false;
            }

            if (!IsAdjacent(r1, c1, r2, c2))
            {
                return false;
            }

            return WouldMatch(r1, c1, r2, c2);
        }

        /// <summary>
        /// 現在の盤面で合法な全スワップを列挙する。
        /// </summary>
        /// <returns>合法スワップのリスト (r1, c1, r2, c2)</returns>
        public List<(int r1, int c1, int r2, int c2)> GetLegalMoves()
        {
            var moves = new List<(int, int, int, int)>();

            if (Result != GameResult.InProgress)
            {
                return moves;
            }

            // 右方向と下方向のスワップだけ列挙すれば全ペアを網羅できる。
            for (int r = 0; r < Rows; r++)
            {
                for (int c = 0; c < Cols; c++)
                {
                    // 右隣とのスワップ
                    if (c + 1 < Cols && WouldMatch(r, c, r, c + 1))
                    {
                        moves.Add((r, c, r, c + 1));
                    }

                    // 下隣とのスワップ
                    if (r + 1 < Rows && WouldMatch(r, c, r + 1, c))
                    {
                        moves.Add((r, c, r + 1, c));
                    }
                }
            }

            return moves;
        }

        // ====================================================================
        // 公開メソッド — ターン実行（Public Methods — Turn Execution）
        // ====================================================================

        /// <summary>
        /// スワップを実行し、ターン解決パイプラインを走らせる。
        /// </summary>
        /// <param name="r1">ピース1の行</param>
        /// <param name="c1">ピース1の列</param>
        /// <param name="r2">ピース2の行</param>
        /// <param name="c2">ピース2の列</param>
        /// <returns>ターン全体の結果</returns>
        public TurnResult ExecuteSwap(int r1, int c1, int r2, int c2)
        {
            if (Result != GameResult.InProgress)
            {
                return TurnResult.Invalid();
            }

            if (!IsInBounds(r1, c1) || !IsInBounds(r2, c2))
            {
                return TurnResult.Invalid();
            }

            if (!IsAdjacent(r1, c1, r2, c2))
            {
                return TurnResult.Invalid();
            }

            // スワップ実行
            Swap(r1, c1, r2, c2);

            // マッチ検出 — なければスワップ取消
            var initialMatches = FindMatches();
            if (initialMatches.Count == 0)
            {
                Swap(r1, c1, r2, c2);
                return TurnResult.Invalid();
            }

            // ターン解決パイプライン
            var steps = new List<StepResult>();
            int totalScore = 0;
            int chainCount = 0;

            var matches = initialMatches;
            while (matches.Count > 0)
            {
                chainCount++;

                // マッチ座標を重複排除で収集
                var removedSet = new HashSet<(int, int)>();
                foreach (var match in matches)
                {
                    foreach (var pos in match.Positions)
                    {
                        removedSet.Add(pos);
                    }
                }

                var removedList = new List<(int row, int col)>(removedSet);

                // スコア計算
                int stepScore = CalculateStepScore(removedList.Count, chainCount);
                totalScore += stepScore;

                // 除去
                foreach (var (row, col) in removedList)
                {
                    _grid[row, col] = (int)PieceType.None;
                }

                // 重力
                ApplyGravity();

                // 補充
                FillEmpty();

                // ステップ結果を記録
                steps.Add(new StepResult(
                    matches: matches,
                    removedPositions: removedList,
                    scoreGained: stepScore,
                    chainCount: chainCount,
                    gridAfter: GetGridCopy()));

                // 次のマッチを探す（チェイン判定）
                matches = FindMatches();
            }

            // ターン消費・状態更新
            Score += totalScore;
            TurnCount++;

            if (TurnCount >= _maxTurns)
            {
                Result = GameResult.GameOver;
            }
            else if (GetLegalMoves().Count == 0)
            {
                Result = GameResult.GameOver;
            }

            return new TurnResult(
                isValid: true,
                steps: steps,
                totalScore: totalScore,
                chainCount: chainCount);
        }

        // ====================================================================
        // 内部メソッド — 盤面初期化（Private Methods — Initialization）
        // ====================================================================

        /// <summary>
        /// 盤面をランダムなピースで埋める。初期状態でマッチが存在しないことを保証する。
        /// </summary>
        private void InitializeBoard()
        {
            for (int r = 0; r < Rows; r++)
            {
                for (int c = 0; c < Cols; c++)
                {
                    int piece;
                    do
                    {
                        piece = _random.Next(1, PieceCount + 1);
                    }
                    while (WouldCreateInitialMatch(r, c, piece));

                    _grid[r, c] = piece;
                }
            }
        }

        /// <summary>
        /// 初期配置時に (r, c) へ piece を置くとマッチが発生するかを判定する。
        /// 左方向と上方向の既配置ピースのみを確認する。
        /// </summary>
        private bool WouldCreateInitialMatch(int r, int c, int piece)
        {
            // 横方向: 左に2つ同じ色が並んでいるか
            if (c >= 2
                && _grid[r, c - 1] == piece
                && _grid[r, c - 2] == piece)
            {
                return true;
            }

            // 縦方向: 上に2つ同じ色が並んでいるか
            if (r >= 2
                && _grid[r - 1, c] == piece
                && _grid[r - 2, c] == piece)
            {
                return true;
            }

            return false;
        }

        // ====================================================================
        // 内部メソッド — マッチ検出（Private Methods — Match Detection）
        // ====================================================================

        /// <summary>
        /// 盤面全体をスキャンし、3つ以上の連続同色ピースを全て検出する。
        /// </summary>
        private List<MatchInfo> FindMatches()
        {
            var matches = new List<MatchInfo>();

            // 横方向スキャン
            for (int r = 0; r < Rows; r++)
            {
                int c = 0;
                while (c < Cols)
                {
                    int piece = _grid[r, c];
                    if (piece == (int)PieceType.None)
                    {
                        c++;
                        continue;
                    }

                    int start = c;
                    while (c < Cols && _grid[r, c] == piece)
                    {
                        c++;
                    }

                    int length = c - start;
                    if (length >= MinMatch)
                    {
                        var positions = new List<(int, int)>();
                        for (int i = start; i < c; i++)
                        {
                            positions.Add((r, i));
                        }

                        matches.Add(new MatchInfo(positions, (PieceType)piece));
                    }
                }
            }

            // 縦方向スキャン
            for (int c = 0; c < Cols; c++)
            {
                int r = 0;
                while (r < Rows)
                {
                    int piece = _grid[r, c];
                    if (piece == (int)PieceType.None)
                    {
                        r++;
                        continue;
                    }

                    int start = r;
                    while (r < Rows && _grid[r, c] == piece)
                    {
                        r++;
                    }

                    int length = r - start;
                    if (length >= MinMatch)
                    {
                        var positions = new List<(int, int)>();
                        for (int i = start; i < r; i++)
                        {
                            positions.Add((i, c));
                        }

                        matches.Add(new MatchInfo(positions, (PieceType)piece));
                    }
                }
            }

            return matches;
        }

        /// <summary>
        /// 2マスをスワップした場合にマッチが発生するかを判定する。
        /// 一時的にスワップして検出後、元に戻す。
        /// </summary>
        private bool WouldMatch(int r1, int c1, int r2, int c2)
        {
            Swap(r1, c1, r2, c2);
            bool hasMatch = HasAnyMatch();
            Swap(r1, c1, r2, c2);
            return hasMatch;
        }

        /// <summary>
        /// 盤面にマッチが1つでも存在するかを高速判定する。
        /// FindMatches より軽量（最初の1件で即 true を返す）。
        /// </summary>
        private bool HasAnyMatch()
        {
            // 横方向
            for (int r = 0; r < Rows; r++)
            {
                int count = 1;
                for (int c = 1; c < Cols; c++)
                {
                    if (_grid[r, c] != (int)PieceType.None && _grid[r, c] == _grid[r, c - 1])
                    {
                        count++;
                        if (count >= MinMatch)
                        {
                            return true;
                        }
                    }
                    else
                    {
                        count = 1;
                    }
                }
            }

            // 縦方向
            for (int c = 0; c < Cols; c++)
            {
                int count = 1;
                for (int r = 1; r < Rows; r++)
                {
                    if (_grid[r, c] != (int)PieceType.None && _grid[r, c] == _grid[r - 1, c])
                    {
                        count++;
                        if (count >= MinMatch)
                        {
                            return true;
                        }
                    }
                    else
                    {
                        count = 1;
                    }
                }
            }

            return false;
        }

        // ====================================================================
        // 内部メソッド — 盤面操作（Private Methods — Grid Operations）
        // ====================================================================

        /// <summary>
        /// 2マスの値を入れ替える。
        /// </summary>
        private void Swap(int r1, int c1, int r2, int c2)
        {
            int temp = _grid[r1, c1];
            _grid[r1, c1] = _grid[r2, c2];
            _grid[r2, c2] = temp;
        }

        /// <summary>
        /// 重力を適用する。各列で空マスの上にあるピースを下へ落とす。
        /// </summary>
        private void ApplyGravity()
        {
            for (int c = 0; c < Cols; c++)
            {
                int writeRow = Rows - 1;

                for (int r = Rows - 1; r >= 0; r--)
                {
                    if (_grid[r, c] != (int)PieceType.None)
                    {
                        _grid[writeRow, c] = _grid[r, c];
                        if (writeRow != r)
                        {
                            _grid[r, c] = (int)PieceType.None;
                        }

                        writeRow--;
                    }
                }

                // 残りの上部を空にする
                for (int r = writeRow; r >= 0; r--)
                {
                    _grid[r, c] = (int)PieceType.None;
                }
            }
        }

        /// <summary>
        /// 空マスをランダムなピースで補充する。
        /// </summary>
        private void FillEmpty()
        {
            for (int r = 0; r < Rows; r++)
            {
                for (int c = 0; c < Cols; c++)
                {
                    if (_grid[r, c] == (int)PieceType.None)
                    {
                        _grid[r, c] = _random.Next(1, PieceCount + 1);
                    }
                }
            }
        }

        // ====================================================================
        // 内部メソッド — スコア計算（Private Methods — Score Calculation）
        // ====================================================================

        /// <summary>
        /// 1ステップ分のスコアを計算する。
        /// </summary>
        /// <param name="removedCount">除去されたピース数</param>
        /// <param name="chainCount">現在のチェイン数（1始まり）</param>
        /// <returns>獲得スコア</returns>
        private static int CalculateStepScore(int removedCount, int chainCount)
        {
            int basePoints = removedCount * BaseScore;
            int bonus = (chainCount - 1) * ChainBonus;
            return basePoints + bonus;
        }

        // ====================================================================
        // 内部メソッド — ユーティリティ（Private Methods — Utilities）
        // ====================================================================

        /// <summary>
        /// 座標が盤面内かを判定する。
        /// </summary>
        private static bool IsInBounds(int row, int col)
        {
            return row >= 0 && row < Rows && col >= 0 && col < Cols;
        }

        /// <summary>
        /// 2座標が上下左右で隣接しているかを判定する。
        /// </summary>
        private static bool IsAdjacent(int r1, int c1, int r2, int c2)
        {
            int dr = Math.Abs(r1 - r2);
            int dc = Math.Abs(c1 - c2);
            return (dr == 1 && dc == 0) || (dr == 0 && dc == 1);
        }
    }
}
