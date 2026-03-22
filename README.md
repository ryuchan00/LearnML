# 五目並べ AI — 強化学習プロジェクト

AlphaZero スタイルの強化学習で「弱いAI」と「中程度のAI」を作成し、人間と対戦できる五目並べ。

## プロジェクト構成

```
GomokuCore/     C# ゲームコア（Unity互換・外部依存なし）
GomokuCli/      C# コンソールアプリ（開発・テスト用）
python/
  gomoku/       盤面ロジック・NN・MCTS（共通パッケージ）
  training/     学習パイプライン
  inference/    推論サーバー
  models/       学習済みモデル保存先
```

## セットアップ

### 前提条件

- .NET 8.0 SDK
- Python 3.10+
- PyTorch

### インストール

```bash
# Python 依存パッケージ
cd python
pip install -r requirements.txt
```

## 学習の実行方法

### 弱AI の学習

```bash
cd python
python -m training.train_weak
```

設定: 残差ブロック5層、20世代、各世代100ゲームの自己対戦。
CPU で数時間〜1日程度。

### 中AI の学習

```bash
cd python
python -m training.train_medium
```

設定: 残差ブロック10層、80世代、各世代200ゲームの自己対戦。
GPU 推奨。CPU だと数日かかる場合がある。

### 学習の進捗

学習中はコンソールに以下の情報が表示される:

```
[Pipeline] Generation 1/20
[SelfPlay] 10/100 games, samples=1600
[ReplayBuffer] size=1600
[Train] epoch=1/10 total=3.2145 policy=2.8901 value=0.3244
[Arena] new_win_rate=0.600, threshold=0.550
[Arena] accepted: keep new model
```

- `total_loss` が世代ごとに減少していれば学習は順調
- `new_win_rate` が閾値（0.55）を超えると新モデルが採用される

### チェックポイント

モデルは `python/models/{weak,medium}/` に保存される:
- `generation_XXXX.pt` — 各世代のスナップショット
- `latest.pt` — 最新の採用モデル
- `final.pt` — 学習完了時の最終モデル

## 推論（AI と対戦）

### コンソールで対戦

```bash
# C# アプリをビルド
dotnet build GomokuCli/GomokuCli.csproj

# 実行
dotnet run --project GomokuCli
```

メニューが表示される:

```
=== 五目並べ ===
1. 人間 vs 人間
2. 人間 vs AI（弱）
3. 人間 vs AI（中）
4. 終了
```

AI 対戦を選ぶと、Python 推論サーバーが自動起動し、MCTS + NN で着手を計算する。

### 入力形式

着手は `列文字 + 行番号` で入力する（例: `H8` = 8行目H列）:
- 列: A〜O（左から右）
- 行: 1〜15（上から下）

### モデルが未学習の場合

モデルファイルが無くてもランダム初期化 NN で動作する。
非常に弱いが、通信・ゲーム進行の動作確認は可能。

## 推論サーバー単体起動

C# を使わず Python 推論サーバーだけを動かすこともできる:

```bash
cd python
python -m inference.server
```

stdin に JSON を入力すると stdout に JSON が返る:

```json
{"command":"set_model","level":"weak"}
{"command":"get_move","board":[[0,0,...],...],"current_player":1,"last_move":null}
{"command":"quit"}
```

## 技術詳細

### アルゴリズム

- **AlphaZero スタイル**: MCTS + デュアルヘッド ResNet（方策 + 価値）
- **自己対戦**: NN + MCTS で自分と対戦しデータを生成
- **訓練**: 方策の交差エントロピー + 価値の MSE + L2 正則化
- **アリーナ**: 新旧モデルを対戦させ、勝率55%超で採用

### 弱AI vs 中AI の違い

| パラメータ | 弱AI | 中AI |
|---|---|---|
| 残差ブロック数 | 5 | 10 |
| 学習世代数 | 20 | 80 |
| MCTS 探索回数 | 100 | 400 |
| 推論時温度 | 1.0 | 0.3 |
