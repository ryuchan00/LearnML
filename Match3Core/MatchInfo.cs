// ============================================================================
// MatchInfo.cs --- マッチ情報
// ============================================================================
// 盤面上で検出された3つ以上の連続同色ピースの情報を保持する。
// マッチ除去やスコア計算の入力として使用する。
// ============================================================================

using System.Collections.Generic;

namespace Match3Core
{
    /// <summary>
    /// 検出されたマッチ（3つ以上の連続同色ピース）の情報。
    /// </summary>
    public class MatchInfo
    {
        /// <summary>マッチしたピースの座標リスト。</summary>
        public List<(int row, int col)> Positions { get; }

        /// <summary>マッチしたピースの種類。</summary>
        public PieceType Piece { get; }

        /// <summary>マッチの長さ（3以上）。</summary>
        public int Length => Positions.Count;

        /// <summary>
        /// MatchInfo を生成する。
        /// </summary>
        /// <param name="positions">マッチしたピースの座標リスト</param>
        /// <param name="piece">ピースの種類</param>
        public MatchInfo(List<(int row, int col)> positions, PieceType piece)
        {
            Positions = positions;
            Piece = piece;
        }
    }
}
