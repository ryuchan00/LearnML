// ============================================================================
// Renderer.cs — 盤面のコンソール描画
// ============================================================================
// 五目並べの盤面をターミナル上に表示するクラス。
// Unicode文字で碁盤風の見た目を実現し、最後の着手位置をハイライトする。
//
// 表示例:
//    A B C D E F G H I J K L M N O
//  1 ┌─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┐
//  2 ├─┼─┼─┼─┼─●─┼─┼─┼─┼─┼─┼─┼─┼─┤
//  3 ├─┼─┼─┼─┼─┼─○─┼─┼─┼─┼─┼─┼─┼─┤
//  ...
// ============================================================================

using System;
using GomokuCore;

namespace GomokuCli
{
    /// <summary>
    /// 盤面をコンソールに描画するクラス。
    /// 色付きの石表示と最後の着手のハイライトを行う。
    /// </summary>
    public static class Renderer
    {
        // 石の表示文字
        private const string BlackStone = "●";
        private const string WhiteStone = "○";
        private const string EmptyCell = "·";

        // 最後の着手を囲む括弧（ハイライト用）
        private const string HighlightLeft = "[";
        private const string HighlightRight = "]";

        /// <summary>
        /// 盤面をコンソールに描画する。
        /// </summary>
        /// <param name="board">描画する盤面</param>
        public static void Draw(Board board)
        {
            Console.WriteLine();

            // --- 列ヘッダー（A〜O）を表示 ---
            Console.Write("   ");
            for (int c = 0; c < Board.Size; c++)
            {
                // A=0, B=1, ..., O=14
                char colLabel = (char)('A' + c);
                Console.Write($" {colLabel}");
            }
            Console.WriteLine();

            // --- 各行を描画 ---
            for (int r = 0; r < Board.Size; r++)
            {
                // 行番号を表示（1〜15、右寄せ2桁）
                Console.Write($"{r + 1,3} ");

                for (int c = 0; c < Board.Size; c++)
                {
                    int cell = board.GetCell(r, c);
                    bool isLastMove = board.LastMove.HasValue
                                   && board.LastMove.Value.row == r
                                   && board.LastMove.Value.col == c;

                    // 最後の着手をハイライト表示
                    if (isLastMove)
                    {
                        Console.Write(HighlightLeft);
                    }
                    else
                    {
                        Console.Write(" ");
                    }

                    // マスの内容を表示
                    if (cell == Board.Black)
                    {
                        // 黒石は明るい色で表示
                        Console.ForegroundColor = ConsoleColor.White;
                        Console.Write(BlackStone);
                        Console.ResetColor();
                    }
                    else if (cell == Board.White)
                    {
                        // 白石は灰色で表示
                        Console.ForegroundColor = ConsoleColor.Gray;
                        Console.Write(WhiteStone);
                        Console.ResetColor();
                    }
                    else
                    {
                        // 空マス
                        Console.ForegroundColor = ConsoleColor.DarkGray;
                        Console.Write(EmptyCell);
                        Console.ResetColor();
                    }

                    if (isLastMove)
                    {
                        Console.Write(HighlightRight);
                    }
                    else if (c < Board.Size - 1)
                    {
                        Console.Write(" ");
                    }
                }
                Console.WriteLine();
            }
            Console.WriteLine();
        }

        /// <summary>
        /// ゲーム結果を表示する。
        /// </summary>
        /// <param name="result">ゲーム結果</param>
        /// <param name="blackName">黒プレイヤーの名前</param>
        /// <param name="whiteName">白プレイヤーの名前</param>
        public static void ShowResult(GameResult result, string blackName, string whiteName)
        {
            Console.WriteLine("========================================");
            switch (result)
            {
                case GameResult.BlackWin:
                    Console.WriteLine($"  {blackName}（黒）の勝ちです！");
                    break;
                case GameResult.WhiteWin:
                    Console.WriteLine($"  {whiteName}（白）の勝ちです！");
                    break;
                case GameResult.Draw:
                    Console.WriteLine("  引き分けです！");
                    break;
            }
            Console.WriteLine("========================================");
        }
    }
}
