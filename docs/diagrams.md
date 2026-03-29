# 順伝播・逆伝播・学習・推論の図解

> VS Codeで表示する場合: 拡張機能「Markdown Preview Mermaid Support」をインストールし、
> `Ctrl+Shift+V` でプレビュー表示してください。

---

## 1. 順伝播（Forward Propagation）— 入力から予測を出すまで

データが左から右に流れる。「このコードの `network.py` の `forward()` メソッド」がこれ。

```mermaid
graph LR
    A["盤面<br/>(4, 15, 15)"] --> B["Conv + BN + ReLU"]
    B --> C["ResBlock ×N"]
    C --> D{"分岐"}
    D --> E["方策ヘッド<br/>Conv→FC→softmax"]
    D --> F["価値ヘッド<br/>Conv→FC→tanh"]
    E --> G["方策 p<br/>(225マスの確率)"]
    F --> H["価値 v<br/>(-1〜+1の勝率)"]

    style A fill:#e1f5fe
    style G fill:#c8e6c9
    style H fill:#c8e6c9
```

**ポイント**: 各層で行われるのは行列の掛け算と活性化関数の適用だけ。重みは固定のまま使う。

---

## 2. 損失の計算 — 予測と正解のズレを測る

順伝播の出力と「正解」を比較して、1つの数値（損失 L）にまとめる。

```mermaid
graph LR
    subgraph 順伝播の出力
        P["方策 p<br/>(NNの予測)"]
        V["価値 v<br/>(NNの予測)"]
    end

    subgraph 正解データ
        PI["MCTS方策 π<br/>(探索の結果)"]
        Z["勝敗 z<br/>(+1 or -1)"]
    end

    P --> LP["方策損失<br/>-π log(p)"]
    PI --> LP
    V --> LV["価値損失<br/>(z - v)^2"]
    Z --> LV
    LP --> L["合計損失 L<br/>= 方策損失 + 価値損失"]
    LV --> L

    style L fill:#ffcdd2
    style LP fill:#fff9c4
    style LV fill:#fff9c4
```

**損失が大きい** = NNの予測がハズレ → 重みの修正が必要

**損失が小さい** = NNの予測が当たり → このままでOK

---

## 3. 逆伝播（Backpropagation）— どの重みをどう直すか特定する

損失 L から逆方向に、各重みへの「責任」を計算する。

```mermaid
graph RL
    L["損失 L = 1.69"] -->|"∂L/∂出力"| FC2["FC層2<br/>の重み"]
    FC2 -->|"∂L/∂中間"| FC1["FC層1<br/>の重み"]
    FC1 -->|"∂L/∂中間"| RES["ResBlock<br/>の重み"]
    RES -->|"∂L/∂中間"| CONV["初期Conv<br/>の重み"]

    L -.->|"連鎖律で伝播"| CONV

    style L fill:#ffcdd2
```

各層で求まるもの:

| 層 | 勾配の例 | 意味 |
|---|---|---|
| FC層2 | $\frac{\partial L}{\partial W_2} = +0.3$ | W2を減らせば損失が下がる |
| FC層1 | $\frac{\partial L}{\partial W_1} = -0.8$ | W1を増やせば損失が下がる |
| ResBlock | $\frac{\partial L}{\partial W_R} = +0.0$ | WRは今回の損失に無関係 |
| 初期Conv | $\frac{\partial L}{\partial W_C} = +0.1$ | WCを少し減らすべき |

---

## 4. 重み更新 — 勾配を使って重みを動かす

```mermaid
graph LR
    G["勾配 ∂L/∂W"] --> Adam["Adamオプティマイザ<br/>(学習率を自動調整)"]
    W_OLD["現在の重み W"] --> Adam
    Adam --> W_NEW["更新後の重み W'<br/>= W - α × 勾配"]

    style W_OLD fill:#fff9c4
    style W_NEW fill:#c8e6c9
    style Adam fill:#e1f5fe
```

---

## 5. 学習ループの全体 — 順伝播→損失→逆伝播→更新 の繰り返し

```mermaid
graph TD
    START["ランダムな重みで開始"] --> SP

    subgraph LOOP["世代ループ ×20〜80回"]
        SP["自己対戦<br/>self_play.py<br/>NN+MCTSで100〜200局"] --> DATA["訓練データ<br/>(盤面, MCTS方策, 勝敗)"]
        DATA --> AUG["データ拡張<br/>回転・反転で8倍"]
        AUG --> BUF["リプレイバッファ<br/>最大100,000件"]

        BUF --> BATCH["ミニバッチ取得<br/>256件ランダム抽出"]

        subgraph TRAIN["訓練ループ ×10エポック"]
            BATCH --> FWD["順伝播<br/>盤面→NN→予測(p, v)"]
            FWD --> LOSS["損失計算<br/>L = -π log(p) + (z-v)^2"]
            LOSS --> BWD["逆伝播<br/>∂L/∂W を計算"]
            BWD --> UPD["重み更新<br/>W ← W - α×勾配"]
            UPD -.->|"次のバッチ"| BATCH
        end

        UPD --> ARENA["アリーナ評価<br/>新NN vs 旧NN 40局"]
        ARENA -->|"勝率 >= 55%"| KEEP["採用: 新モデルで続行"]
        ARENA -->|"勝率 < 55%"| ROLL["棄却: 旧モデルに戻す"]
        KEEP --> SAVE["チェックポイント保存"]
        ROLL --> SAVE
        SAVE -.->|"次の世代"| SP
    end

    SAVE --> FINAL["latest.pt<br/>学習済みモデル完成"]

    style START fill:#e1f5fe
    style FINAL fill:#c8e6c9
    style LOSS fill:#ffcdd2
    style BWD fill:#ffcdd2
```

---

## 6. 推論 — 学習済みモデルで着手を返す

```mermaid
graph TD
    LOAD["latest.pt をロード<br/>学習済みの重みを復元"] --> EVAL["network.eval()<br/>推論モードに切替"]

    EVAL --> WAIT["C#からのリクエスト待ち"]

    WAIT --> ENCODE["盤面を受信<br/>→ (4, 15, 15) にエンコード"]
    ENCODE --> FWD["順伝播のみ<br/>torch.no_grad()"]
    FWD --> P["方策 p"]
    FWD --> V["価値 v"]
    P --> MCTS["MCTS探索<br/>NNの出力をガイドに<br/>100〜400回シミュレーション"]
    V --> MCTS
    MCTS --> MOVE["最善手を選択<br/>(row, col)"]
    MOVE --> RESP["C#に返す<br/>{'move':[7,8]}"]
    RESP -.->|"次の手番"| WAIT

    style LOAD fill:#e1f5fe
    style FWD fill:#c8e6c9
    style MOVE fill:#c8e6c9
```

**学習との決定的な違い:**

- 逆伝播しない（`torch.no_grad()`）
- 重みは変わらない（読み取り専用）
- 損失を計算しない（正解データがない — 実戦なので）

---

## 7. 学習 vs 推論 — 並べて比較

```mermaid
graph TD
    subgraph TRAINING["学習 (Training)"]
        direction TB
        T1["盤面"] --> T2["順伝播 → 予測"]
        T2 --> T3["損失計算"]
        T3 --> T4["逆伝播 → 勾配"]
        T4 --> T5["重み更新"]
        T5 -.->|"繰り返し"| T1
    end

    subgraph INFERENCE["推論 (Inference)"]
        direction TB
        I1["盤面"] --> I2["順伝播 → 予測"]
        I2 --> I3["MCTS探索"]
        I3 --> I4["最善手を返す"]
        I4 -.->|"次の手番"| I1
    end

    style T3 fill:#ffcdd2
    style T4 fill:#ffcdd2
    style T5 fill:#ffcdd2
    style I2 fill:#c8e6c9
    style I3 fill:#c8e6c9
```

| | 学習 | 推論 |
|---|---|---|
| 赤い部分 | **ある**（損失→逆伝播→更新） | **ない** |
| 重み | 毎バッチ変わる | 固定 |
| 目的 | NNを賢くする | 賢いNNで予測する |
