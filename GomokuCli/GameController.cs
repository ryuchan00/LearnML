// ============================================================================
// GameController.cs — ゲーム進行管理
// ============================================================================
// 人間プレイヤー・AIプレイヤーの種類に依存せず、IPlayer インターフェース経由で
// 五目並べの1局を進行するコントローラ。
// 盤面描画、手番プレイヤーの呼び出し、着手反映、終局判定を一元管理する。
// ============================================================================

using System;
using GomokuCore;

namespace GomokuCli
{
    /// <summary>
    /// 五目並べの1ゲームを進行するコントローラ。
    /// 黒・白プレイヤーを交互に呼び出し、終局までループを回す責務を持つ。
    /// </summary>
    public class GameController
    {
        // 黒番と白番のプレイヤー実装（人間/AIを問わない）
        private readonly IPlayer _blackPlayer;
        private readonly IPlayer _whitePlayer;

        // このコントローラが管理する1局の盤面
        private readonly Board _board;

        /// <summary>
        /// ゲームコントローラを作成する。
        /// </summary>
        /// <param name="blackPlayer">黒（先手）を担当するプレイヤー</param>
        /// <param name="whitePlayer">白（後手）を担当するプレイヤー</param>
        public GameController(IPlayer blackPlayer, IPlayer whitePlayer)
        {
            _blackPlayer = blackPlayer ?? throw new ArgumentNullException(nameof(blackPlayer));
            _whitePlayer = whitePlayer ?? throw new ArgumentNullException(nameof(whitePlayer));
            _board = new Board();
        }

        /// <summary>
        /// ゲームを開始し、終局まで進行する。
        /// </summary>
        /// <returns>終局時のゲーム結果</returns>
        public GameResult Run()
        {
            // 盤面が終局状態になるまで手番ループを継続する
            while (_board.Result == GameResult.InProgress)
            {
                // 1. 現在盤面を表示
                Renderer.Draw(_board);

                // 2. 手番プレイヤーを決定して着手を取得
                IPlayer currentPlayer = _board.CurrentPlayer == Board.Black
                    ? _blackPlayer
                    : _whitePlayer;

                string colorName = _board.CurrentPlayer == Board.Black ? "黒" : "白";
                Console.WriteLine($"手番: {currentPlayer.Name}（{colorName}）");

                // 3. PlaceStone で合法着手になるまでリトライする
                //    （IPlayer側が不正値を返す可能性に備えた防御実装）
                bool placed = false;
                while (!placed)
                {
                    var (row, col) = currentPlayer.GetMove(_board);
                    placed = _board.PlaceStone(row, col);

                    if (!placed)
                    {
                        Console.WriteLine("  → 非合法手です。別の手を選んでください。");
                    }
                }
            }

            // 4. 終局後の最終盤面と結果を表示
            Renderer.Draw(_board);
            Renderer.ShowResult(_board.Result, _blackPlayer.Name, _whitePlayer.Name);
            return _board.Result;
        }
    }
}
