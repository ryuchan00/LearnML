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

## 深層学習フレームワークについて

本プロジェクトでは **PyTorch** を採用している。
以下にPyTorch・TensorFlowそれぞれの概要と、本プロジェクトで PyTorch を選択した理由を記す。

### PyTorch とは

Facebook（Meta）AI Research が開発したオープンソースの深層学習フレームワーク。

**特徴:**
- **動的計算グラフ（Define-by-Run）**: 普通のPythonコードを書くように、実行しながらニューラルネットワークの計算グラフが構築される。`if` や `for` をそのまま使えるため、MCTSのようにループ・条件分岐が多いコードと相性が良い
- **直感的なAPI**: `torch.Tensor` は NumPy の `ndarray` に近い操作感で、`.backward()` を呼ぶだけで自動微分（勾配計算）が走る
- **デバッグしやすい**: 途中のテンソルを `print()` で確認でき、Python の標準デバッガがそのまま使える。静的グラフ方式と違い「グラフをコンパイルしてから実行」という手順が不要
- **研究・教育分野で主流**: 学術論文の実装の大半が PyTorch。AlphaZero 系の再実装もほぼ全て PyTorch
- **GPU対応**: `.to("cuda")` の一行でGPU計算に切り替え可能
- **ONNX エクスポート**: 学習済みモデルを ONNX 形式に変換し、他の推論エンジン（Unity Sentis 等）で利用可能

**コード例（本プロジェクトより）:**

```python
# ニューラルネットワークの定義（network.py）
class GomokuNet(nn.Module):
    def forward(self, x):
        # 普通のPython関数として書ける
        x = F.relu(self.input_bn(self.input_conv(x)))
        x = self.res_blocks(x)   # 残差ブロックを順番に適用
        policy = ...              # 方策ヘッド
        value = torch.tanh(...)   # 価値ヘッド
        return policy, value

# 訓練ループ（trainer.py）
loss = value_loss + policy_loss   # 損失を計算
loss.backward()                   # 自動微分で勾配を計算
optimizer.step()                  # パラメータを更新
```

### TensorFlow とは

Google が開発したオープンソースの深層学習フレームワーク。
高レベルAPI「Keras」を内蔵し、モデル定義から訓練まで少ないコードで記述できる。

**特徴:**
- **静的計算グラフ（Define-and-Run）が基本**: `@tf.function` でPythonコードをコンパイルし、最適化されたグラフとして実行する。推論速度を最大化しやすい
- **Keras API**: `model.fit()` 一行で訓練が走る高レベルAPI。プロトタイピングが速い
- **デプロイが強力**: TensorFlow Lite（モバイル）、TensorFlow.js（ブラウザ）、TensorFlow Serving（サーバー）など、プロダクション向けのエコシステムが充実
- **TPU サポート**: Google Cloud TPU との連携が最も成熟しており、大規模分散学習に強い
- **TensorBoard**: 訓練の可視化ツールが標準付属（※ PyTorch からも利用可能）

**コード例（同等の処理をTensorFlowで書いた場合）:**

```python
# ニューラルネットワークの定義
class GomokuNet(tf.keras.Model):
    def call(self, x, training=False):
        x = tf.nn.relu(self.input_bn(self.input_conv(x), training=training))
        x = self.res_blocks(x, training=training)  # training フラグの受け渡しが必要
        policy = ...
        value = tf.math.tanh(...)
        return policy, value

# 訓練ループ
with tf.GradientTape() as tape:           # 勾配を記録するコンテキスト
    policy, value = model(states)
    loss = value_loss + policy_loss
gradients = tape.gradient(loss, model.trainable_variables)
optimizer.apply_gradients(zip(gradients, model.trainable_variables))
```

### PyTorch vs TensorFlow 比較表

| 観点 | PyTorch | TensorFlow |
|---|---|---|
| 計算グラフ | 動的（Define-by-Run） | 静的が基本（`@tf.function`） |
| デバッグ | Python標準ツールがそのまま使える | グラフ内部の追跡がやや難しい |
| 学習曲線 | NumPy経験者に自然 | Keras APIなら簡単だが低レベル操作はやや複雑 |
| MCTS等の複雑なループ | そのまま書ける | `@tf.function` 内のPython制御構文に制限あり |
| 推論最適化 | TorchScript / ONNX | XLA / TF Lite / SavedModel |
| モバイルデプロイ | ONNX → 各種ランタイム | TF Lite が非常に強い |
| Webデプロイ | ONNX.js 等 | TensorFlow.js が成熟 |
| 大規模分散学習 | DistributedDataParallel | TPU連携・TF Distribute が強い |
| 研究論文の実装 | 主流（2020年以降） | 減少傾向 |
| Unity連携 | ONNX → Sentis | ONNX → Sentis（同等） |

### 本プロジェクトで PyTorch を選んだ理由

1. **MCTSとの相性**: 本プロジェクトの核心であるMCTSは、探索ループ内で毎回NNの推論を呼ぶ。PyTorchの動的グラフなら自然に書けるが、TensorFlowの `@tf.function` では制御フローの制約を回避する工夫が必要になる

2. **学習目的に最適**: コードの挙動が「見たまま」であり、テンソルの中身を随時確認しながら理解を深められる

3. **AlphaZero系の参考実装がほぼ全てPyTorch**: 学習中に参照できるリソースが豊富

4. **Unity連携に影響なし**: PyTorchで学習したモデルをONNX形式にエクスポートすれば、Unity Sentis でそのまま推論可能。TensorFlowでも同様にONNX経由でUnityに持ち込めるため、フレームワーク選択はUnity統合の障壁にならない

5. **プロダクションデプロイは今回の対象外**: TensorFlowが得意とするモバイル・Web・大規模分散学習は本プロジェクトでは不要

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
