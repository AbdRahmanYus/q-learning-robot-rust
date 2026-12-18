"""
Q-Learning Robot — Python/NumPy reference implementation + benchmark.

Run this after `cargo run --release` has produced training_simple.csv.
It trains the same 10x10 simple map for 10,000 episodes and compares
wall-clock time against Rust.

Usage:
    python scripts/benchmark.py

Requirements:
    pip install numpy matplotlib
"""

import time
import csv
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 10, 10
NUM_STATES = WIDTH * HEIGHT
NUM_ACTIONS = 4  # 0=Up 1=Down 2=Left 3=Right

EMPTY, WALL, OBSTACLE, GOAL = 0, 1, 2, 3

# Same layout as map_simple() in environment.rs
GRID = [
    EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY,
    EMPTY, WALL,  WALL,  WALL,  EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY,
    EMPTY, EMPTY, EMPTY, WALL,  EMPTY, EMPTY, OBSTACLE, EMPTY, EMPTY, EMPTY,
    EMPTY, EMPTY, EMPTY, WALL,  EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY,
    EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, WALL,  WALL,  WALL,  EMPTY, EMPTY,
    EMPTY, OBSTACLE, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, WALL, EMPTY, EMPTY,
    EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY,
    EMPTY, EMPTY, WALL,  WALL,  WALL,  EMPTY, EMPTY, EMPTY, EMPTY, EMPTY,
    EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, OBSTACLE, EMPTY, EMPTY, EMPTY,
    EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, EMPTY, GOAL,
]

START = 0
GOAL_STATE = 99

DELTAS = [(-WIDTH, "Up"), (WIDTH, "Down"), (-1, "Left"), (1, "Right")]


def step(state: int, action: int):
    x, y = state % WIDTH, state // WIDTH
    if action == 0:   # Up
        ny = max(y - 1, 0); nx = x
    elif action == 1: # Down
        ny = min(y + 1, HEIGHT - 1); nx = x
    elif action == 2: # Left
        nx = max(x - 1, 0); ny = y
    else:             # Right
        nx = min(x + 1, WIDTH - 1); ny = y

    ns = ny * WIDTH + nx
    if GRID[ns] == WALL:
        ns = state  # blocked

    cell = GRID[ns]
    if cell == GOAL:
        return ns, 100.0, True
    elif cell == OBSTACLE:
        return ns, -50.0, True
    else:
        return ns, -1.0, False


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

def train(num_episodes: int = 10_000, max_steps: int = 200,
          alpha: float = 0.1, gamma: float = 0.95,
          eps_start: float = 1.0, eps_min: float = 0.05,
          eps_decay: float = 0.9995, seed: int = 42):

    rng = random.Random(seed)
    q = np.zeros((NUM_STATES, NUM_ACTIONS), dtype=np.float64)
    eps = eps_start
    history = []

    for ep in range(num_episodes):
        s = START
        total_r = 0.0

        for step_n in range(max_steps):
            if rng.random() < eps:
                a = rng.randint(0, NUM_ACTIONS - 1)
            else:
                a = int(np.argmax(q[s]))

            ns, r, done = step(s, a)
            future = 0.0 if done else float(np.max(q[ns]))
            q[s, a] += alpha * (r + gamma * future - q[s, a])
            total_r += r
            s = ns

            if done:
                break

        eps = max(eps * eps_decay, eps_min)
        history.append((ep, total_r, step_n + 1, eps))

    return q, history


# ---------------------------------------------------------------------------
# Greedy evaluation
# ---------------------------------------------------------------------------

def run_greedy(q: np.ndarray, max_steps: int = 200):
    s = START
    path = [s]
    total_r = 0.0
    for _ in range(max_steps):
        a = int(np.argmax(q[s]))
        ns, r, done = step(s, a)
        total_r += r
        s = ns
        path.append(s)
        if done:
            break
    return path, total_r


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Training Python Q-learning agent (10,000 episodes) ...")
    t0 = time.perf_counter()
    q, history = train()
    py_time = time.perf_counter() - t0
    print(f"  Done in {py_time:.3f}s")

    path, total_r = run_greedy(q)
    reached = GRID[path[-1]] == GOAL
    print(f"  Greedy path: {len(path)-1} steps, reward={total_r:.1f}, reached={reached}")

    # -----------------------------------------------------------------------
    # Compare against Rust timing from training_simple.csv
    # -----------------------------------------------------------------------
    rust_csv = Path("training_simple.csv")
    if rust_csv.exists():
        with open(rust_csv) as f:
            rows = list(csv.DictReader(f))
        rust_episodes = len(rows)
        print(f"\n  Rust trained {rust_episodes} episodes.")
        print("  (Check terminal output or README for Rust wall-clock time)")
    else:
        print("\n  Run `cargo run --release` first to generate training_simple.csv")

    print(f"\n  Python time : {py_time:.3f}s  for 10,000 episodes")
    print(f"  Fill in Rust time from the terminal output and update README.")

    # -----------------------------------------------------------------------
    # Plot learning curves
    # -----------------------------------------------------------------------
    episodes = [r[0] for r in history]
    rewards  = [r[1] for r in history]

    window = 200
    ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
    ma_x = episodes[window - 1:]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Python curve
    axes[0].plot(ma_x, ma, linewidth=1.5)
    axes[0].set_title("Python — Simple Map (200-ep MA)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total reward")
    axes[0].axhline(y=0, color="gray", linestyle="--", linewidth=0.8)

    # Rust curve (if available)
    if rust_csv.exists():
        rust_rewards = [float(r["total_reward"]) for r in rows]
        rust_ma = np.convolve(rust_rewards, np.ones(window) / window, mode="valid")
        rust_x  = list(range(window - 1, len(rust_rewards)))
        axes[1].plot(rust_x, rust_ma, linewidth=1.5, color="orange")
        axes[1].set_title("Rust — Simple Map (200-ep MA)")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Total reward")
        axes[1].axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    else:
        axes[1].text(0.5, 0.5, "Run cargo run --release first",
                     ha="center", va="center", transform=axes[1].transAxes)

    plt.tight_layout()
    out = Path("learning_curve.png")
    plt.savefig(out, dpi=150)
    print(f"\n  Learning curve saved to {out}")
    # plt.show()  # commented out for non-interactive/CI use
