// ============================================================================
// HumanPlayer.cs — 人間プレイヤーの入力処理
// ============================================================================
// コンソールから着手位置を入力するプレイヤー。
// 入力形式: "H8" のようなチェス風の座標（列文字 + 行番号）
// 不正入力時は再入力を促す。
// ============================================================================

using System;
using GomokuCore;

namespace GomokuCli
{
    /// <summary>
    /// コンソール入力で着手を行う人間プレイヤー。
    /// IPlayer インターフェースを実装する。
    /// </summary>
    public class HumanPlayer : IPlayer
    {
        /// <summary>プレイヤーの表示名</summary>
        public string Name { get; }

        /// <summary>
        /// 人間プレイヤーを作成する。
        /// </summary>
        /// <param name="name">表示名（例: "あなた"）</param>
        public HumanPlayer(string name)
        {
            Name = name;
        }

        /// <summary>
        /// コンソールから着手位置を読み取る。
        /// 入力形式: "H8"（列をA-Oの英字、行を1-15の数字で指定）
        /// 不正な入力や非合法手の場合は再入力を促す。
        /// </summary>
        /// <param name="board">現在の盤面</param>
        /// <returns>着手位置 (row, col)</returns>
        public (int row, int col) GetMove(Board board)
        {
            while (true)
            {
                Console.Write($"{Name} の手番です（例: H8）: ");
                string? input = Console.ReadLine()?.Trim().ToUpper();

                if (string.IsNullOrEmpty(input))
                {
                    Console.WriteLine("  → 入力してください。");
                    continue;
                }

                // --- 入力をパース ---
                // 最初の文字が列（A-O）、残りが行番号（1-15）
                if (!TryParseMove(input, out int row, out int col))
                {
                    Console.WriteLine("  → 入力形式が正しくありません。例: H8, A1, O15");
                    continue;
                }

                // --- 合法手チェック ---
                if (!board.IsLegalMove(row, col))
                {
                    Console.WriteLine("  → そこには置けません（盤面外または既に石があります）。");
                    continue;
                }

                return (row, col);
            }
        }

        /// <summary>
        /// "H8" 形式の文字列を (row, col) にパースする。
        /// </summary>
        /// <param name="input">入力文字列（大文字化済み）</param>
        /// <param name="row">パース結果の行（0-indexed）</param>
        /// <param name="col">パース結果の列（0-indexed）</param>
        /// <returns>パース成功なら true</returns>
        private static bool TryParseMove(string input, out int row, out int col)
        {
            row = -1;
            col = -1;

            if (input.Length < 2 || input.Length > 3)
                return false;

            // 最初の文字: 列 (A=0, B=1, ..., O=14)
            char colChar = input[0];
            if (colChar < 'A' || colChar > 'O')
                return false;
            col = colChar - 'A';

            // 残りの文字: 行番号 (1〜15 → 0〜14 に変換)
            if (!int.TryParse(input.Substring(1), out int rowNum))
                return false;
            if (rowNum < 1 || rowNum > Board.Size)
                return false;
            row = rowNum - 1;

            return true;
        }
    }
}
