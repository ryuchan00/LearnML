// ============================================================================
// TurnResult.cs --- 1ターンの結果
// ============================================================================
// 1回のスワップ操作によるターン全体の解決結果を保持する。
// スワップ成否、全ステップの記録、合計スコア、チェイン数を含む。
// ============================================================================

using System.Collections.Generic;

namespace Match3Core
{
    /// <summary>
    /// 1ターン（スワップ操作）の完全な解決結果。
    /// </summary>
    public class TurnResult
    {
        /// <summary>スワップが有効だったか（マッチが発生したか）。</summary>
        public bool IsValid { get; }

        /// <summary>解決過程の各ステップ。</summary>
        public List<StepResult> Steps { get; }

        /// <summary>このターンで獲得した合計スコア。</summary>
        public int TotalScore { get; }

        /// <summary>発生したチェイン数。</summary>
        public int ChainCount { get; }

        /// <summary>
        /// TurnResult を生成する。
        /// </summary>
        public TurnResult(bool isValid, List<StepResult> steps, int totalScore, int chainCount)
        {
            IsValid = isValid;
            Steps = steps;
            TotalScore = totalScore;
            ChainCount = chainCount;
        }

        /// <summary>無効なスワップ（マッチなし）の結果を返すファクトリ。</summary>
        public static TurnResult Invalid()
        {
            return new TurnResult(
                isValid: false,
                steps: new List<StepResult>(),
                totalScore: 0,
                chainCount: 0);
        }
    }
}
