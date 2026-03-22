"""中AIの学習を実行するエントリポイント。"""

from training.pipeline import run_training


if __name__ == "__main__":
    run_training("medium")

