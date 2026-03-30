// ============================================================================
// StepResult.cs --- パイプライン1ステップの結果
// ============================================================================
// ターン解決パイプラインの1ステップ（マッチ除去→重力→補充）の結果を保持する。
// HTMLテスト画面でのステップ表示やRL観測に使用する。
// ============================================================================

using System.Collections.Generic;

namespace Match3Core
{
    /// <summary>
    /// ターン解決パイプラインの1ステップの結果。
    /// </summary>
    public class StepResult
    {
        /// <summary>このステップで検出されたマッチ一覧。</summary>
        public List<MatchInfo> Matches { get; }

        /// <summary>除去されたピースの座標一覧。</summary>
        public List<(int row, int col)> RemovedPositions { get; }

        /// <summary>このステップで獲得したスコア。</summary>
        public int ScoreGained { get; }

        /// <summary>このステップ時点のチェイン数（1始まり）。</summary>
        public int ChainCount { get; }

        /// <summary>ステップ完了後の盤面コピー。</summary>
        public int[,] GridAfter { get; }

        /// <summary>
        /// StepResult を生成する。
        /// </summary>
        public StepResult(
            List<MatchInfo> matches,
            List<(int row, int col)> removedPositions,
            int scoreGained,
            int chainCount,
            int[,] gridAfter)
        {
            Matches = matches;
            RemovedPositions = removedPositions;
            ScoreGained = scoreGained;
            ChainCount = chainCount;
            GridAfter = gridAfter;
        }
    }
}
