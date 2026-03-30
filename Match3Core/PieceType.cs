// ============================================================================
// PieceType.cs --- ピース種類の列挙型
// ============================================================================
// マッチ3パズルの各マスに配置されるピース（動物）の種類を定義する。
// Board の grid 配列の値としてこの列挙型の整数値を使用する。
// ============================================================================

namespace Match3Core
{
    /// <summary>
    /// ピースの種類。None=空、1〜6=動物ピース。
    /// </summary>
    public enum PieceType
    {
        /// <summary>空マス</summary>
        None = 0,

        /// <summary>ライオン</summary>
        Lion = 1,

        /// <summary>パンダ</summary>
        Panda = 2,

        /// <summary>うさぎ</summary>
        Rabbit = 3,

        /// <summary>カエル</summary>
        Frog = 4,

        /// <summary>ペンギン</summary>
        Penguin = 5,

        /// <summary>さる</summary>
        Monkey = 6
    }
}
