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
    parser.add_argument("--window-output", default=None)
    parser.add_argument("--window-steps", type=int, default=5000)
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

    if args.window_output:
        last_step = int(df["step"].max())
        window = df[df["step"] >= last_step - args.window_steps].copy()
        if window.empty:
            print("window empty; skipping window plot")
            return

        window_loss = window["loss"].rolling(args.smooth, min_periods=1).mean()
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(
            window["epoch"],
            window["loss"],
            color="C0",
            alpha=0.25,
            linewidth=1,
            label="raw",
        )
        ax.plot(
            window["epoch"],
            window_loss,
            color="C0",
            linewidth=2,
            label=f"smoothed ({args.smooth})",
        )
        ax.set_ylabel("Loss")
        ax.set_xlabel("Epoch (fraction of planned 100B run)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
        ax.set_title(
            f"Loss, last {args.window_steps:,} steps | "
            f"checkpoint {state['global_step']} | "
            f"step {int(window['step'].iloc[0]):,}-{int(window['step'].iloc[-1]):,} | "
            f"{window['loss'].iloc[0]:.3f} -> {window['loss'].iloc[-1]:.3f}"
        )
        fig.tight_layout()
        fig.savefig(args.window_output, dpi=150)
        print(f"window saved: {os.path.abspath(args.window_output)}")
        print(
            f"window steps {int(window['step'].iloc[0])}..{int(window['step'].iloc[-1])} "
            f"loss_start={window['loss'].iloc[0]:.4f} "
            f"loss_last={window['loss'].iloc[-1]:.4f} "
            f"delta={window['loss'].iloc[-1] - window['loss'].iloc[0]:.4f} "
            f"min={window['loss'].min():.4f} "
            f"smoothed_last={window_loss.iloc[-1]:.4f}"
        )
        print("step epoch loss smoothed")
        sample = window.iloc[::100].copy()
        if sample.index[-1] != window.index[-1]:
            sample = pd.concat([sample, window.iloc[[-1]]])
        for index, row in sample.iterrows():
            print(
                f"{int(row['step'])} {row['epoch']:.6f} "
                f"{row['loss']:.4f} {window_loss.loc[index]:.4f}"
            )


if __name__ == "__main__":
    main()
