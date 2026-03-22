# 五目並べ 強化学習プロジェクト — Codex 実装指示書

## 概要

強化学習で「弱いAI」と「中程度のAI」を作成し、人間と対戦できる五目並べを構築する。
ゲームコアはUnityに組み込む前提のためpure C#（外部依存なし・netstandard2.1）で実装。
学習・推論はPython（PyTorch）で行い、C#ゲームとはstdin/stdoutパイプ（JSON）で連携する。

**重要**: 学習目的のプロジェクトなので、全てのファイルに日本語コメントで丁寧な説明を付けること。

## 既存ファイル（変更不要）

以下は既に作成済み。これらに合わせて残りを実装すること。

- `GomokuCore/GomokuCore.csproj` — netstandard2.1 クラスライブラリ
- `GomokuCore/GameResult.cs` — 列挙型（InProgress, BlackWin, WhiteWin, Draw）
- `GomokuCore/Board.cs` — 15×15盤面、石配置、4方向勝利判定
  - `Board.Size = 15`, `Board.Black = 1`, `Board.White = 2`, `Board.Empty = 0`
  - `PlaceStone(row, col)` で石を置き、勝敗判定・手番交代を自動で行う
  - `CurrentPlayer`, `LastMove`, `Result`, `MoveCount` プロパティ
  - `GetCell(row, col)`, `IsLegalMove(row, col)`, `GetLegalMoves()`, `GetGridCopy()`, `Clone()`
- `GomokuCore/IPlayer.cs` — `IPlayer` インターフェース（`Name`, `GetMove(Board) → (int row, int col)`）
- `GomokuCli/GomokuCli.csproj` — net8.0 コンソールアプリ、GomokuCore参照済み
- `GomokuCli/Renderer.cs` — 盤面コンソール描画（`Renderer.Draw(board)`, `Renderer.ShowResult(...)`）
- `GomokuCli/HumanPlayer.cs` — 人間入力（"H8" 形式、IPlayer実装）

## 作成が必要なファイル

### 1. `GomokuCli/GameController.cs`

ゲーム進行を管理するクラス。

```csharp
namespace GomokuCli
{
    // ゲームの進行を管理する。黒プレイヤーと白プレイヤーを交互に呼び出し、
    // 盤面を描画し、勝敗が決まるまでループする。
    public class GameController
    {
        // コンストラクタで黒プレイヤーと白プレイヤーを受け取る
        public GameController(IPlayer blackPlayer, IPlayer whitePlayer) { }

        // ゲームを開始し、終了まで進行する。戻り値はGameResult。
        // ループ内容:
        //   1. Renderer.Draw(board) で盤面表示
        //   2. 現在の手番プレイヤーの GetMove() を呼ぶ
        //   3. board.PlaceStone() で石を置く
        //   4. board.Result が InProgress でなければ終了
        //   5. 最後に結果表示
        public GameResult Run() { }
    }
}
```

### 2. `GomokuCli/AiBridge.cs`

Python推論サーバーとのstdin/stdout通信を管理するクラス。

```csharp
using System.Diagnostics;
using System.Text.Json;

namespace GomokuCli
{
    // Python推論サーバーを子プロセスとして起動し、JSON行でやり取りする。
    // IDisposable を実装し、終了時にプロセスを適切に終了させる。
    public class AiBridge : IDisposable
    {
        private Process _process;

        // pythonPath: pythonの実行パス（例: "python3"）
        // serverScript: inference/server.py のパス
        public AiBridge(string pythonPath, string serverScript) { }

        // JSONコマンドを送信し、JSON応答を受け取る。
        // 1行のJSONを stdin に書き込み、stdout から1行のJSONを読み取る。
        public string SendCommand(string jsonCommand) { }

        // AIのレベルを設定する（"weak" or "medium"）
        public void SetModel(string level) { }

        // 盤面を送って着手を取得する
        // board: Board オブジェクト、boardの情報からJSONを構築
        // 戻り値: (row, col)
        public (int row, int col) GetMove(Board board) { }

        // 新しいゲームを開始する
        public void NewGame() { }

        // Dispose: quit コマンドを送り、プロセスを終了
        public void Dispose() { }
    }
}
```

通信プロトコル（1行1JSON）:
```
→ {"command":"get_move","board":[[0,0,1,...],...],"current_player":1,"last_move":[7,7]}
← {"move":[7,8]}

→ {"command":"set_model","level":"weak"}
← {"status":"ok"}

→ {"command":"new_game"}
← {"status":"ok"}

→ {"command":"quit"}
← {"status":"bye"}
```

board は int[15][15] の2次元配列（0=空, 1=黒, 2=白）としてJSON化すること。
`last_move` はnullの場合もある（初手の場合）。

### 3. `GomokuCli/AiPlayer.cs`

AiBridge を使ってIPlayerを実装するクラス。

```csharp
namespace GomokuCli
{
    // AiBridge経由でPython推論サーバーに着手を問い合わせるプレイヤー。
    public class AiPlayer : IPlayer
    {
        public string Name { get; }

        // bridge: 通信用AiBridge、name: 表示名（例: "弱AI"）
        public AiPlayer(AiBridge bridge, string name) { }

        // AiBridge.GetMove() を呼んで着手を返す
        public (int row, int col) GetMove(Board board) { }
    }
}
```

### 4. `GomokuCli/Program.cs`

エントリポイント。メニューを表示し、ゲームモードを選択する。

```csharp
namespace GomokuCli
{
    class Program
    {
        static void Main(string[] args)
        {
            // メニューループ:
            //   1. 人間 vs 人間
            //   2. 人間 vs AI（弱）
            //   3. 人間 vs AI（中）
            //   4. 終了
            //
            // AI対戦時:
            //   - AiBridge を作成（python3, ../python/inference/server.py）
            //   - SetModel("weak" or "medium")
            //   - AiPlayer と HumanPlayer で GameController を作成
            //   - ゲーム終了後 NewGame() or Dispose()
            //
            // 人間は黒（先手）、AIは白（後手）とする
        }
    }
}
```

### 5. `python/requirements.txt`

```
torch
numpy
```

### 6. `python/gomoku/__init__.py`

空ファイル。

### 7. `python/gomoku/config.py`

ハイパーパラメータの一元管理。

```python
"""
config.py — ハイパーパラメータ設定
全ての設定値をここに集約する。値の意味と変更時の影響をコメントで説明すること。
"""

BOARD_SIZE = 15          # 盤面サイズ
NUM_ACTIONS = 225        # BOARD_SIZE * BOARD_SIZE（全マス数=着手候補数）
INPUT_CHANNELS = 4       # NN入力チャンネル数（自石/相手石/最終手/手番色）

# --- 弱AI設定 ---
WEAK_CONFIG = {
    "num_res_blocks": 5,           # 残差ブロック数（少ない=弱い）
    "num_channels": 128,           # 畳み込みチャンネル数
    "mcts_simulations": 100,       # MCTS探索回数/手（少ない=浅い読み）
    "training_generations": 20,    # 自己対戦→訓練の世代数
    "games_per_generation": 100,   # 各世代の自己対戦ゲーム数
    "temperature_threshold_move": 8,  # この手数以降は温度を下げる
    "inference_temperature": 1.0,  # 推論時の温度（高い=ランダム）
}

# --- 中AI設定 ---
MEDIUM_CONFIG = {
    "num_res_blocks": 10,
    "num_channels": 128,
    "mcts_simulations": 400,
    "training_generations": 80,
    "games_per_generation": 200,
    "temperature_threshold_move": 6,
    "inference_temperature": 0.3,
}

# --- 訓練ハイパーパラメータ ---
LEARNING_RATE = 0.001        # Adam の学習率
WEIGHT_DECAY = 1e-4          # L2正則化の強さ
BATCH_SIZE = 256             # ミニバッチサイズ
EPOCHS_PER_GENERATION = 10   # 各世代の訓練エポック数
REPLAY_BUFFER_SIZE = 100_000 # リプレイバッファの最大サイズ

# --- MCTS ハイパーパラメータ ---
CPUCT = 1.5                  # UCBの探索定数（大きい=探索重視）
DIRICHLET_ALPHA = 0.03       # ルートノードのディリクレノイズα
DIRICHLET_EPSILON = 0.25     # ディリクレノイズの混合比率

# --- アリーナ設定 ---
ARENA_GAMES = 40             # 新旧モデル対戦数
ARENA_WIN_THRESHOLD = 0.55   # この勝率を超えたら新モデルを採用
```

### 8. `python/gomoku/board.py`

C#のBoard.csと同じロジックをPythonで実装（自己対戦訓練用）。

```python
"""
board.py — 五目並べの盤面ロジック（Python版）
C#のBoard.csのミラー実装。自己対戦訓練はPython内で完結させるため、
盤面ロジックをPythonでも持つ必要がある。

重要: C#版と完全に同じルールで動作すること。
ルールが食い違うとAIが不正な手を学習してしまう。
"""
import numpy as np
from typing import List, Tuple, Optional
from .config import BOARD_SIZE

class GomokuBoard:
    SIZE = BOARD_SIZE  # 15
    WIN_COUNT = 5
    EMPTY = 0
    BLACK = 1
    WHITE = 2

    def __init__(self):
        self.grid = np.zeros((self.SIZE, self.SIZE), dtype=np.int8)
        self.current_player = self.BLACK
        self.last_move: Optional[Tuple[int, int]] = None
        self.move_count = 0
        self.result = None  # None=進行中, 1=黒勝, 2=白勝, 0=引分

    def copy(self) -> 'GomokuBoard': ...
    def play(self, row: int, col: int) -> bool: ...
    def is_legal(self, row: int, col: int) -> bool: ...
    def get_legal_moves(self) -> List[Tuple[int, int]]: ...
    def is_terminal(self) -> bool: ...
    def _check_win(self, row: int, col: int, player: int) -> bool: ...
    def _count_direction(self, row, col, dr, dc, player) -> int: ...

    @classmethod
    def from_grid(cls, grid: np.ndarray, current_player: int,
                  last_move: Optional[Tuple[int, int]] = None) -> 'GomokuBoard':
        """外部（C#推論サーバー通信）から受け取った盤面データでBoardを復元する"""
        ...
```

全メソッドを完全に実装すること。`_check_win` はC#の `CheckWinAt` と同じ4方向スキャンアルゴリズム。

### 9. `python/gomoku/encoder.py`

盤面状態をニューラルネットワーク入力テンソルに変換する。

```python
"""
encoder.py — 盤面→テンソル変換
盤面の状態を4チャンネルの(4, 15, 15)テンソルにエンコードする。
NNへの入力として使用。学習時と推論時の両方で呼ばれる。

4チャンネルの意味:
  ch0: 現在の手番プレイヤーの石の位置（1=石あり, 0=なし）
  ch1: 相手プレイヤーの石の位置
  ch2: 最後の着手位置（1箇所だけ1、残り0。初手前は全0）
  ch3: 手番色（黒番なら全1、白番なら全0）— 先手/後手の非対称性を表現
"""
import numpy as np
from .board import GomokuBoard
from .config import BOARD_SIZE

def encode_board(board: GomokuBoard) -> np.ndarray:
    """
    GomokuBoard → (4, 15, 15) float32 テンソル
    """
    ...
```

### 10. `python/gomoku/network.py`

AlphaZeroスタイルの方策・価値デュアルヘッドResNet。

```python
"""
network.py — ニューラルネットワーク定義
AlphaZeroスタイルの残差ネットワーク（ResNet）。
2つのヘッドを持つ:
  - 方策ヘッド（Policy Head）: 各マスに石を置く確率を出力（225次元）
  - 価値ヘッド（Value Head）: 現在の手番から見た勝率を出力（-1〜+1）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import BOARD_SIZE, NUM_ACTIONS, INPUT_CHANNELS

class ResBlock(nn.Module):
    """
    残差ブロック（Residual Block）
    2層の畳み込み + スキップ接続。勾配消失を防ぎ、深いネットワークの学習を可能にする。
    """
    def __init__(self, channels: int): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

class GomokuNet(nn.Module):
    """
    五目並べ用のデュアルヘッドResNet。

    構造:
      入力 (batch, 4, 15, 15)
        → 初期Conv (4→channels) + BN + ReLU
        → N個の ResBlock
        → 方策ヘッド: Conv1x1(channels→2) + BN + ReLU → FC(2*15*15 → 225)
        → 価値ヘッド: Conv1x1(channels→1) + BN + ReLU → FC(15*15 → 128) → ReLU → FC(128 → 1) → tanh
    """
    def __init__(self, num_res_blocks: int = 10, num_channels: int = 128): ...

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Returns:
            policy_logits: (batch, 225) — softmax前の生の値
            value: (batch, 1) — tanh出力（-1〜+1）
        """
        ...
```

### 11. `python/gomoku/mcts.py`

モンテカルロ木探索（MCTS）。AlphaZeroスタイル。

```python
"""
mcts.py — モンテカルロ木探索（Monte Carlo Tree Search）
AlphaZeroスタイルのMCTS。ニューラルネットワークと組み合わせて使う。

アルゴリズム概要:
  各手番で num_simulations 回のシミュレーションを行う。
  1回のシミュレーション:
    1. 選択（Select）: ルートから UCB スコア最大の子ノードを辿り、葉に到達
    2. 展開（Expand）: 葉ノードで NN を実行し、方策(prior)と価値(value)を取得
    3. 逆伝播（Backup）: 価値を経路に沿って伝播。各レベルで符号を反転
       （対戦ゲームなので、自分にとって良い局面は相手にとって悪い）

  シミュレーション完了後、ルートの子ノードの訪問回数の分布を方策として返す。
"""
import numpy as np
import torch
from typing import Optional, Dict
from .board import GomokuBoard
from .encoder import encode_board
from .config import BOARD_SIZE, NUM_ACTIONS, CPUCT, DIRICHLET_ALPHA, DIRICHLET_EPSILON

class MCTSNode:
    """
    探索木のノード。各ノードは盤面の1つの状態に対応する。
    """
    def __init__(self, prior: float, parent: Optional['MCTSNode'] = None):
        self.prior = prior           # NNの方策から得た事前確率
        self.parent = parent
        self.children: Dict[int, 'MCTSNode'] = {}  # action(0-224) → 子ノード
        self.visit_count = 0         # このノードを訪問した回数
        self.total_value = 0.0       # 累積価値（勝率の合計）

    def is_leaf(self) -> bool: ...
    def ucb_score(self, cpuct: float) -> float:
        """
        UCB（Upper Confidence Bound）スコア。
        exploitation（平均価値）+ exploration（探索ボーナス）のバランスで
        最も有望なノードを選択する。
        """
        ...

class MCTS:
    def __init__(self, network: 'GomokuNet', num_simulations: int, cpuct: float = CPUCT):
        ...

    def search(self, board: GomokuBoard, add_noise: bool = False) -> np.ndarray:
        """
        指定盤面からMCTS探索を行い、着手確率ベクトル(225,)を返す。
        add_noise: Trueの場合、ルートにディリクレノイズを加える（訓練時の探索用）
        """
        ...

    def _select(self, node: MCTSNode, board: GomokuBoard) -> tuple:
        """選択フェーズ: UCBスコア最大の子を辿り、葉ノードに到達"""
        ...

    def _expand(self, node: MCTSNode, board: GomokuBoard) -> float:
        """展開フェーズ: NNで方策と価値を予測し、子ノードを作成"""
        ...

    def _backup(self, node: MCTSNode, value: float):
        """逆伝播フェーズ: 価値を経路に沿って伝播（符号反転しながら）"""
        ...

    def reset(self):
        """探索木をリセット（新しいゲーム開始時に呼ぶ）"""
        ...
```

### 12. `python/training/__init__.py`

空ファイル。

### 13. `python/training/self_play.py`

自己対戦でNNの訓練データを生成する。

```python
"""
self_play.py — 自己対戦によるデータ生成
NNとMCTSを使って自分自身と対戦し、訓練データを生成する。

1ゲームから得られるデータ:
  各手番ごとに (盤面エンコード, MCTS方策, 最終結果) の三つ組を記録。
  最終結果は勝者視点で +1/-1/0 に変換。

データ拡張:
  五目並べの盤面は90度回転×4 + 反転×2 = 8通りの対称性を持つ。
  各局面を8方向に変換して訓練データを水増しする。
"""
import numpy as np
import torch
from typing import List, Tuple
from gomoku.board import GomokuBoard
from gomoku.encoder import encode_board
from gomoku.mcts import MCTS
from gomoku.config import BOARD_SIZE, NUM_ACTIONS

class SelfPlayWorker:
    def __init__(self, network, config: dict): ...

    def play_game(self) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """
        1ゲームの自己対戦を実行。
        Returns: [(encoded_board, mcts_policy, outcome), ...]
          - encoded_board: (4, 15, 15) float32
          - mcts_policy: (225,) float32 — MCTSの訪問回数分布
          - outcome: float — その手番のプレイヤーから見た最終結果(+1/-1/0)
        """
        ...

    def _select_action(self, policy: np.ndarray, move_count: int) -> int:
        """
        方策ベクトルからアクションを選択。
        序盤（< temperature_threshold_move）は温度1.0でサンプリング（探索促進）。
        それ以降はargmax（最善手を選択）。
        """
        ...

    @staticmethod
    def augment_data(data: List[Tuple]) -> List[Tuple]:
        """
        データ拡張: 8方向の対称変換（回転0/90/180/270 × 反転あり/なし）。
        盤面テンソルと方策ベクトルの両方を同じ変換にかける。
        """
        ...
```

### 14. `python/training/trainer.py`

訓練ループ。リプレイバッファからサンプリングしてNNを更新する。

```python
"""
trainer.py — 訓練ループ
自己対戦で生成されたデータを使ってNNを訓練する。

損失関数:
  L = MSE(value_pred, outcome) + CrossEntropy(policy_pred, mcts_policy)
  + L2正則化（Adamのweight_decayで実現）

  - 価値損失: NNの勝率予測と実際の勝敗の二乗誤差
  - 方策損失: NNの着手確率とMCTS方策の交差エントロピー
  - L2正則化: 過学習を防ぐ（weight_decayパラメータ）
"""
import torch
import torch.nn.functional as F
import numpy as np
from collections import deque
from typing import List, Tuple
from gomoku.network import GomokuNet
from gomoku.config import LEARNING_RATE, WEIGHT_DECAY, BATCH_SIZE, REPLAY_BUFFER_SIZE

class Trainer:
    def __init__(self, network: GomokuNet, device: torch.device): ...

    def add_data(self, data: List[Tuple[np.ndarray, np.ndarray, float]]): ...

    def train_epoch(self) -> dict:
        """
        リプレイバッファからミニバッチをサンプリングし、1エポック訓練。
        Returns: {"total_loss": ..., "policy_loss": ..., "value_loss": ...}
        """
        ...
```

### 15. `python/training/arena.py`

新旧モデルを対戦させて評価する。

```python
"""
arena.py — モデル評価（新旧対戦）
新しく訓練されたモデルと現在のベストモデルを対戦させ、
新モデルが十分に強ければ採用する。
これにより、訓練が退化（catastrophic forgetting）するのを防ぐ。
"""
from gomoku.board import GomokuBoard
from gomoku.mcts import MCTS
from gomoku.config import ARENA_GAMES, ARENA_WIN_THRESHOLD

class Arena:
    def __init__(self, mcts_simulations: int = 100): ...

    def evaluate(self, new_net, old_net, num_games: int = ARENA_GAMES) -> float:
        """
        new_net vs old_net で num_games 回対戦し、new_netの勝率を返す。
        先手後手を交互に入れ替えて公平に評価。
        """
        ...
```

### 16. `python/training/pipeline.py`

学習パイプライン全体のオーケストレーション。

```python
"""
pipeline.py — 学習パイプライン
自己対戦→訓練→評価→チェックポイントの全体フローを管理する。

フロー:
  1. NNを初期化
  2. 世代ループ:
     a. 自己対戦で訓練データを生成
     b. データ拡張してリプレイバッファに追加
     c. ミニバッチ訓練を数エポック実行
     d. アリーナで新旧モデルを対戦
     e. 勝率 > 55% なら新モデルを採用
     f. チェックポイント保存
  3. 最終モデルを保存
"""
import os
import copy
import torch
from gomoku.network import GomokuNet
from gomoku.config import (WEAK_CONFIG, MEDIUM_CONFIG,
                           EPOCHS_PER_GENERATION, LEARNING_RATE)
from training.self_play import SelfPlayWorker
from training.trainer import Trainer
from training.arena import Arena

def run_training(config_name: str):
    """
    config_name: "weak" or "medium"
    """
    ...

def save_checkpoint(network, config_name: str, generation: int): ...
```

### 17. `python/training/train_weak.py`

```python
"""弱AIの学習を実行するエントリポイント"""
from training.pipeline import run_training

if __name__ == "__main__":
    run_training("weak")
```

### 18. `python/training/train_medium.py`

```python
"""中AIの学習を実行するエントリポイント"""
from training.pipeline import run_training

if __name__ == "__main__":
    run_training("medium")
```

### 19. `python/inference/__init__.py`

空ファイル。

### 20. `python/inference/player.py`

推論時のAIプレイヤー（MCTS + NN）。

```python
"""
player.py — 推論時のAIプレイヤー
学習済みモデルとMCTSを使って着手を決定する。
学習時と異なり、ディリクレノイズは加えない（最善手を目指す）。
"""
import numpy as np
import torch
from gomoku.board import GomokuBoard
from gomoku.mcts import MCTS
from gomoku.config import CPUCT

class AIPlayer:
    def __init__(self, network, config: dict, device: torch.device): ...

    def get_move(self, grid: np.ndarray, current_player: int,
                 last_move=None) -> tuple:
        """
        盤面データから着手を返す。
        1. grid, current_player, last_move からGomokuBoardを復元
        2. MCTSで探索して方策ベクトルを取得
        3. 温度パラメータに基づいてアクションを選択
        Returns: (row, col)
        """
        ...

    def reset(self): ...
```

### 21. `python/inference/server.py`

stdin/stdout JSON通信の推論サーバー。

```python
"""
server.py — 推論サーバー（stdin/stdout JSON通信）
C#のGomokuCliから子プロセスとして起動され、
stdinからJSONコマンドを読み、stdoutにJSON応答を返す。

プロトコル:
  入力（stdin、1行1JSON）:
    {"command": "get_move", "board": [[...], ...], "current_player": 1, "last_move": [7,7]}
    {"command": "set_model", "level": "weak"}
    {"command": "new_game"}
    {"command": "quit"}

  出力（stdout、1行1JSON）:
    {"move": [7, 8]}
    {"status": "ok"}
    {"status": "bye"}

重要: print() ではなく sys.stdout.write() + flush() を使うこと。
NNのログ出力は stderr に送ること（stdout は通信用に予約）。
"""
import sys
import json
import os
import numpy as np
import torch
from gomoku.network import GomokuNet
from gomoku.config import WEAK_CONFIG, MEDIUM_CONFIG
from inference.player import AIPlayer

def load_model(config_name: str, device: torch.device) -> tuple:
    """モデルとconfigをロードして返す"""
    ...

def main():
    """メインループ: stdinからJSON読み→処理→stdoutにJSON書き"""
    ...

if __name__ == "__main__":
    main()
```

### 22. `.gitignore`

```
# Python
__pycache__/
*.pyc
*.pyo
*.egg-info/
dist/
build/
.venv/
venv/

# PyTorch models (大きいので必要に応じて)
python/models/weak/*.pt
python/models/medium/*.pt
python/data/

# .NET
bin/
obj/
*.user
*.suo
.vs/

# IDE
.idea/
.vscode/
*.swp
```

## コメント方針（重要）

学習用プロジェクトなので以下のレベルでコメントを付けること:

### C#
- ファイル先頭: このファイルの役割とプロジェクト内での位置づけ
- クラス: `/// <summary>` で責務と設計理由
- publicメソッド: `/// <summary>` + `/// <param>` で目的・引数・戻り値
- アルゴリズム部分: ステップごとにインラインコメント

### Python
- ファイル先頭: モジュールdocstringで役割を説明
- クラス・関数: docstringで目的・引数・戻り値
- MCTS, NN, 学習ループ: 各ステップに「なぜこうするか」のコメント
- ハイパーパラメータ: 値の意味と変更時の影響
- テンソル形状: `# shape: (batch, 4, 15, 15)` のように変換ごとに注記

## 実装順序

1. GomokuCli の残り（GameController → AiBridge → AiPlayer → Program）
2. python/gomoku/ パッケージ（board → encoder → config → network → mcts）
3. python/training/（self_play → trainer → arena → pipeline → train_weak/medium）
4. python/inference/（player → server）
5. .gitignore
