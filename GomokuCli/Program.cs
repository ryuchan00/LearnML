// ============================================================================
// Program.cs — CLIエントリポイント
// ============================================================================
// 五目並べCLIの起点。
// メニュー表示とゲームモード選択を担当し、必要に応じて人間プレイヤーと
// AIプレイヤー（Python推論サーバー連携）を組み合わせて対局を開始する。
// ============================================================================

using System;
using System.IO;
using System.Text;
using GomokuCore;

namespace GomokuCli
{
    /// <summary>
    /// 五目並べCLIアプリケーションのエントリポイント。
    /// </summary>
    class Program
    {
        // 仕様に合わせたPython起動コマンドと推論サーバーパス（相対パス）
        private const string PythonPath = "python3";
        private const string ServerScriptRelativePath = "../python/inference/server.py";

        /// <summary>
        /// アプリケーションのメインメソッド。
        /// </summary>
        /// <param name="args">コマンドライン引数（未使用）</param>
        static void Main(string[] args)
        {
            // Renderer の石表示（●○）が文字化けしないよう UTF-8 を設定する。
            Console.OutputEncoding = Encoding.UTF8;

            while (true)
            {
                ShowMenu();
                Console.Write("選択してください（1-4）: ");
                string? choice = Console.ReadLine()?.Trim();

                switch (choice)
                {
                    case "1":
                        RunHumanVsHuman();
                        break;

                    case "2":
                        RunHumanVsAi("weak", "弱AI");
                        break;

                    case "3":
                        RunHumanVsAi("medium", "中AI");
                        break;

                    case "4":
                        Console.WriteLine("アプリケーションを終了します。");
                        return;

                    default:
                        Console.WriteLine("無効な入力です。1〜4を入力してください。");
                        break;
                }

                Console.WriteLine();
                Console.WriteLine("Enterキーでメニューに戻ります。");
                Console.ReadLine();
                Console.Clear();
            }
        }

        /// <summary>
        /// メニューを表示する。
        /// </summary>
        private static void ShowMenu()
        {
            Console.WriteLine("========================================");
            Console.WriteLine("        五目並べ CLI メニュー");
            Console.WriteLine("========================================");
            Console.WriteLine("1. 人間 vs 人間");
            Console.WriteLine("2. 人間 vs AI（弱）");
            Console.WriteLine("3. 人間 vs AI（中）");
            Console.WriteLine("4. 終了");
            Console.WriteLine("========================================");
        }

        /// <summary>
        /// 人間同士の対戦を開始する。
        /// </summary>
        private static void RunHumanVsHuman()
        {
            IPlayer blackPlayer = new HumanPlayer("先手プレイヤー");
            IPlayer whitePlayer = new HumanPlayer("後手プレイヤー");

            var controller = new GameController(blackPlayer, whitePlayer);
            controller.Run();
        }

        /// <summary>
        /// 人間（黒）対AI（白）の対戦を開始する。
        /// </summary>
        /// <param name="level">AIモデルレベル（"weak" or "medium"）</param>
        /// <param name="aiName">AI表示名</param>
        private static void RunHumanVsAi(string level, string aiName)
        {
            // 実行ディレクトリに依存しないよう絶対パスへ解決する。
            string serverScriptPath = ResolveServerScriptPath();

            try
            {
                // usingで囲むことで、対局終了時に確実にDispose（quit送信）される。
                using var bridge = new AiBridge(PythonPath, serverScriptPath);
                bridge.SetModel(level);

                IPlayer blackPlayer = new HumanPlayer("あなた");
                IPlayer whitePlayer = new AiPlayer(bridge, aiName);

                var controller = new GameController(blackPlayer, whitePlayer);
                controller.Run();

                // サーバー側の内部状態（探索木など）を明示的にリセットしてからメニューへ戻る。
                bridge.NewGame();
            }
            catch (Exception ex)
            {
                Console.WriteLine("AI対戦の開始または進行中にエラーが発生しました。");
                Console.WriteLine($"詳細: {ex.Message}");
                Console.WriteLine("Python環境、モデルファイル、server.py の配置を確認してください。");
            }
        }

        /// <summary>
        /// 推論サーバースクリプトのパスを解決する。
        /// </summary>
        /// <returns>server.py の解決済みパス文字列</returns>
        private static string ResolveServerScriptPath()
        {
            // 仕様で指定された相対パスを優先して採用する。
            if (File.Exists(ServerScriptRelativePath))
            {
                return ServerScriptRelativePath;
            }

            // 参考: ルート実行時のフォールバック（python/inference/server.py）
            string fallback = Path.Combine("python", "inference", "server.py");
            if (File.Exists(fallback))
            {
                return fallback;
            }

            // どちらにも存在しない場合でも、エラーメッセージを分かりやすくするため
            // 仕様パスを返してAiBridge側のFileNotFoundExceptionに委ねる。
            return ServerScriptRelativePath;
        }
    }
}
