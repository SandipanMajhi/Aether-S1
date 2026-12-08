#!/usr/bin/env python3
"""Plot loss and grad norm from the latest Aether-S1 checkpoint."""

import argparse
import glob
import json
import os
import re

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def latest_checkpoint(run_dir):
    checkpoints = [
        path
        for path in glob.glob(os.path.join(run_dir, "checkpoint-*"))
        if os.path.isdir(path)
    ]
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoints found under {run_dir}")

    def step_of(path):
        match = re.search(r"checkpoint-(\d+)$", path)
        return int(match.group(1)) if match else -1

    return max(checkpoints, key=step_of)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        default=(
            "/home/soumyodeep/Sandipan/NAS/DataStore/Trained_small/"
            "Aether-S1-350M-v2"
        ),
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default="training_stats.png")
    parser.add_argument("--smooth", type=int, default=10)
    args = parser.parse_args()

    checkpoint = args.checkpoint or latest_checkpoint(args.run_dir)
    state_path = os.path.join(checkpoint, "trainer_state.json")
    state = json.load(open(state_path))

    logs = [entry for entry in state["log_history"] if "loss" in entry]
    df = pd.DataFrame(logs)
    for column in ("loss", "grad_norm", "learning_rate", "epoch"):
        df[column] = df[column].astype(float)
    df["step"] = df["step"].astype(int)

    loss_smooth = df["loss"].rolling(args.smooth, min_periods=1).mean()
    grad_smooth = df["grad_norm"].rolling(args.smooth, min_periods=1).mean()

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    axes[0].plot(df["epoch"], df["loss"], color="C0", alpha=0.25, linewidth=1, label="raw")
    axes[0].plot(df["epoch"], loss_smooth, color="C0", linewidth=2, label=f"smoothed ({args.smooth})")
    axes[0].set_ylabel("Loss")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)
    axes[0].set_title(
        f"Aether-S1 21L (480M) | checkpoint {state['global_step']} | "
        f"step {df['step'].iloc[-1]:,} | "
        f"{df['num_input_tokens_seen'].iloc[-1] / 1e9:.3f}B tokens"
    )

    axes[1].plot(df["epoch"], df["grad_norm"], color="C1", alpha=0.25, linewidth=1, label="raw")
    axes[1].plot(df["epoch"], grad_smooth, color="C1", linewidth=2, label=f"smoothed ({args.smooth})")
    axes[1].set_ylabel("Grad norm")
    axes[1].set_xlabel("Epoch (fraction of planned 100B run)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"saved: {os.path.abspath(args.output)}")
    print(
        f"checkpoint={state['global_step']} step={df['step'].iloc[-1]} "
        f"epoch={df['epoch'].iloc[-1]:.6f} "
        f"tokens={df['num_input_tokens_seen'].iloc[-1] / 1e9:.3f}B"
    )
    print(
        f"loss start={df['loss'].iloc[0]:.4f} last={df['loss'].iloc[-1]:.4f} "
        f"min={df['loss'].min():.4f} smoothed_last={loss_smooth.iloc[-1]:.4f}"
    )
    print(
        f"grad start={df['grad_norm'].iloc[0]:.4f} last={df['grad_norm'].iloc[-1]:.4f} "
        f"min={df['grad_norm'].min():.4f} max={df['grad_norm'].max():.4f} "
        f"smoothed_last={grad_smooth.iloc[-1]:.4f}"
    )
    print(f"lr last={df['learning_rate'].iloc[-1]:.6e}")


if __name__ == "__main__":
    main()
