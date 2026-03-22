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
