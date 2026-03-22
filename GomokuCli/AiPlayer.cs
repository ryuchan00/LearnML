// ============================================================================
// AiPlayer.cs — AIプレイヤー実装
// ============================================================================
// IPlayer インターフェースを実装し、着手決定を AiBridge 経由で
// Python推論サーバーに委譲するアダプタクラス。
// ============================================================================

using System;
using GomokuCore;

namespace GomokuCli
{
    /// <summary>
    /// AiBridgeを通して着手を取得するAIプレイヤー。
    /// GameController からは通常の IPlayer として扱える。
    /// </summary>
    public class AiPlayer : IPlayer
    {
        // Python推論サーバーとの通信を担うブリッジ
        private readonly AiBridge _bridge;

        /// <summary>プレイヤー表示名（例: "弱AI", "中AI"）</summary>
        public string Name { get; }

        /// <summary>
        /// AIプレイヤーを作成する。
        /// </summary>
        /// <param name="bridge">Python推論サーバー通信を担当するブリッジ</param>
        /// <param name="name">表示名</param>
        public AiPlayer(AiBridge bridge, string name)
        {
            _bridge = bridge ?? throw new ArgumentNullException(nameof(bridge));
            Name = string.IsNullOrWhiteSpace(name) ? "AI" : name;
        }

        /// <summary>
        /// 現在盤面をもとにAI着手を取得する。
        /// </summary>
        /// <param name="board">現在の盤面</param>
        /// <returns>AIが選択した着手 (row, col)</returns>
        public (int row, int col) GetMove(Board board)
        {
            if (board is null)
            {
                throw new ArgumentNullException(nameof(board));
            }

            return _bridge.GetMove(board);
        }
    }
}
