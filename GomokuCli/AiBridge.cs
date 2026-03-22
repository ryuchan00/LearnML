// ============================================================================
// AiBridge.cs — Python推論サーバー連携ブリッジ
// ============================================================================
// C# 側から Python の推論サーバー（inference/server.py）を子プロセスとして起動し、
// stdin/stdout の 1行1JSON プロトコルで通信するためのクラス。
// CLI ゲーム本体はこのクラスを通して AI モデルの切り替えと着手問い合わせを行う。
// ============================================================================

using System;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using GomokuCore;

namespace GomokuCli
{
    /// <summary>
    /// Python推論サーバーとJSON行プロトコルで通信するブリッジ。
    /// サーバープロセスの起動/終了管理もこのクラスが担当する。
    /// </summary>
    public class AiBridge : IDisposable
    {
        // Python推論サーバーの子プロセス
        private readonly Process _process;

        // すでに破棄済みかどうかを表すフラグ
        private bool _disposed;

        // 直近で受信したstderrログ（通信異常時の診断用）
        private string _latestErrorLog = string.Empty;

        /// <summary>
        /// Python推論サーバーを起動する。
        /// </summary>
        /// <param name="pythonPath">python実行ファイルのパス（例: "python3"）</param>
        /// <param name="serverScript">inference/server.py のパス</param>
        public AiBridge(string pythonPath, string serverScript)
        {
            if (string.IsNullOrWhiteSpace(pythonPath))
            {
                throw new ArgumentException("pythonPath が空です。", nameof(pythonPath));
            }

            if (string.IsNullOrWhiteSpace(serverScript))
            {
                throw new ArgumentException("serverScript が空です。", nameof(serverScript));
            }

            string scriptFullPath = Path.GetFullPath(serverScript);
            if (!File.Exists(scriptFullPath))
            {
                throw new FileNotFoundException($"推論サーバースクリプトが見つかりません: {scriptFullPath}");
            }

            // パッケージ import（gomoku.*, inference.*）を安定させるため、
            // server.py の2階層上（pythonディレクトリ）を作業ディレクトリに設定する。
            string? inferenceDir = Path.GetDirectoryName(scriptFullPath);
            string pythonRootDir = inferenceDir is null
                ? Directory.GetCurrentDirectory()
                : Path.GetDirectoryName(inferenceDir) ?? Directory.GetCurrentDirectory();

            var startInfo = new ProcessStartInfo
            {
                FileName = pythonPath,
                UseShellExecute = false,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
                WorkingDirectory = pythonRootDir,
            };

            // 出力バッファリングを無効化し、1行単位で確実に応答を受け取れるようにする。
            startInfo.Environment["PYTHONUNBUFFERED"] = "1";

            // Python側のパッケージ解決を安定させるため PYTHONPATH に python ルートを追加する。
            if (startInfo.Environment.TryGetValue("PYTHONPATH", out string? currentPythonPath)
                && !string.IsNullOrWhiteSpace(currentPythonPath))
            {
                startInfo.Environment["PYTHONPATH"] =
                    $"{pythonRootDir}{Path.PathSeparator}{currentPythonPath}";
            }
            else
            {
                startInfo.Environment["PYTHONPATH"] = pythonRootDir;
            }

            // server.py をスクリプトとして起動する。
            startInfo.ArgumentList.Add(scriptFullPath);

            _process = new Process
            {
                StartInfo = startInfo,
                EnableRaisingEvents = false,
            };

            if (!_process.Start())
            {
                throw new InvalidOperationException("Python推論サーバーの起動に失敗しました。");
            }

            // stderr は別ストリームなので、非同期に読み続けて詰まりを防ぐ。
            _process.ErrorDataReceived += (_, e) =>
            {
                if (!string.IsNullOrWhiteSpace(e.Data))
                {
                    _latestErrorLog = e.Data;
                }
            };
            _process.BeginErrorReadLine();
        }

        /// <summary>
        /// JSONコマンドを送信し、1行のJSON応答を受け取る。
        /// </summary>
        /// <param name="jsonCommand">送信するJSON文字列（1行）</param>
        /// <returns>受信したJSON文字列（1行）</returns>
        public string SendCommand(string jsonCommand)
        {
            ThrowIfDisposed();

            if (string.IsNullOrWhiteSpace(jsonCommand))
            {
                throw new ArgumentException("jsonCommand が空です。", nameof(jsonCommand));
            }

            if (_process.HasExited)
            {
                throw new InvalidOperationException(
                    $"推論サーバーが終了しています。ExitCode={_process.ExitCode}, stderr={_latestErrorLog}");
            }

            // 1. コマンドを1行で送信
            _process.StandardInput.WriteLine(jsonCommand);
            _process.StandardInput.Flush();

            // 2. 応答を1行で受信
            string? response = _process.StandardOutput.ReadLine();
            if (response is null)
            {
                throw new InvalidOperationException(
                    $"推論サーバーから応答がありません。stderr={_latestErrorLog}");
            }

            return response;
        }

        /// <summary>
        /// AIモデルレベルを設定する。
        /// </summary>
        /// <param name="level">モデルレベル（"weak" または "medium"）</param>
        public void SetModel(string level)
        {
            ThrowIfDisposed();

            if (!string.Equals(level, "weak", StringComparison.OrdinalIgnoreCase) &&
                !string.Equals(level, "medium", StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException("level は \"weak\" または \"medium\" を指定してください。", nameof(level));
            }

            string normalizedLevel = level.ToLowerInvariant();
            string command = JsonSerializer.Serialize(new
            {
                command = "set_model",
                level = normalizedLevel
            });

            string response = SendCommand(command);
            EnsureStatus(response, "ok", "set_model");
        }

        /// <summary>
        /// 現在盤面をPython側へ送信し、AIの着手を取得する。
        /// </summary>
        /// <param name="board">着手計算対象の盤面</param>
        /// <returns>AIが選んだ着手座標 (row, col)</returns>
        public (int row, int col) GetMove(Board board)
        {
            ThrowIfDisposed();

            if (board is null)
            {
                throw new ArgumentNullException(nameof(board));
            }

            // C#の int[,] を JSON送信用の jagged array (int[][]) に変換する。
            int[][] jsonBoard = ToJaggedArray(board.GetGridCopy());

            int[]? lastMove = board.LastMove.HasValue
                ? new[] { board.LastMove.Value.row, board.LastMove.Value.col }
                : null;

            string command = JsonSerializer.Serialize(new
            {
                command = "get_move",
                board = jsonBoard,
                current_player = board.CurrentPlayer,
                last_move = lastMove
            });

            string response = SendCommand(command);

            // 応答例: {"move":[7,8]}
            using JsonDocument doc = JsonDocument.Parse(response);
            if (!doc.RootElement.TryGetProperty("move", out JsonElement moveElement) ||
                moveElement.ValueKind != JsonValueKind.Array ||
                moveElement.GetArrayLength() != 2)
            {
                throw new FormatException($"get_move 応答フォーマットが不正です: {response}");
            }

            int row = moveElement[0].GetInt32();
            int col = moveElement[1].GetInt32();

            // 念のため合法手チェックを行い、不正応答を早期検知する。
            if (!board.IsLegalMove(row, col))
            {
                throw new InvalidOperationException(
                    $"AIが不正な手を返しました: ({row}, {col})");
            }

            return (row, col);
        }

        /// <summary>
        /// Python側に新規ゲーム開始を通知し、探索木などの内部状態をリセットする。
        /// </summary>
        public void NewGame()
        {
            ThrowIfDisposed();

            string command = JsonSerializer.Serialize(new { command = "new_game" });
            string response = SendCommand(command);
            EnsureStatus(response, "ok", "new_game");
        }

        /// <summary>
        /// 推論サーバーへ quit を送信して終了させ、プロセス資源を解放する。
        /// </summary>
        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }

            try
            {
                if (!_process.HasExited)
                {
                    // まずはプロトコル上の正常終了を試みる。
                    try
                    {
                        string quitCommand = JsonSerializer.Serialize(new { command = "quit" });
                        string response = SendCommand(quitCommand);
                        EnsureStatus(response, "bye", "quit");
                    }
                    catch
                    {
                        // Dispose中は例外を握りつぶし、強制終了へフォールバックする。
                    }

                    // 応答がない場合はタイムアウト後に強制終了する。
                    if (!_process.WaitForExit(2000))
                    {
                        _process.Kill(entireProcessTree: true);
                        _process.WaitForExit(1000);
                    }
                }
            }
            finally
            {
                _process.Dispose();
                _disposed = true;
            }
        }

        /// <summary>
        /// 応答JSONの status を検証し、期待値と違う場合は例外を投げる。
        /// </summary>
        /// <param name="response">サーバー応答JSON</param>
        /// <param name="expectedStatus">期待するstatus値</param>
        /// <param name="commandName">送信コマンド名（エラーメッセージ用）</param>
        private static void EnsureStatus(string response, string expectedStatus, string commandName)
        {
            using JsonDocument doc = JsonDocument.Parse(response);

            if (!doc.RootElement.TryGetProperty("status", out JsonElement statusElement))
            {
                throw new FormatException($"{commandName} 応答に status フィールドがありません: {response}");
            }

            string? status = statusElement.GetString();
            if (!string.Equals(status, expectedStatus, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"{commandName} の応答statusが不正です。期待={expectedStatus}, 実際={status}");
            }
        }

        /// <summary>
        /// int[,] を JSONで扱いやすい int[][]（ジャグ配列）へ変換する。
        /// </summary>
        /// <param name="grid">変換元の2次元配列</param>
        /// <returns>行単位のジャグ配列</returns>
        private static int[][] ToJaggedArray(int[,] grid)
        {
            int rowCount = grid.GetLength(0);
            int colCount = grid.GetLength(1);

            int[][] result = new int[rowCount][];
            for (int r = 0; r < rowCount; r++)
            {
                result[r] = new int[colCount];
                for (int c = 0; c < colCount; c++)
                {
                    result[r][c] = grid[r, c];
                }
            }

            return result;
        }

        /// <summary>
        /// 破棄後メソッド呼び出しを防止するためのガード。
        /// </summary>
        private void ThrowIfDisposed()
        {
            if (_disposed)
            {
                throw new ObjectDisposedException(nameof(AiBridge));
            }
        }
    }
}
