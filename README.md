# Q-Learning Robot (Rust)

A robot that learns to navigate a 2D grid world using Q-learning, written from scratch in Rust. No RL libraries — just the update rule, a Q-table, and `rand`.

The agent starts knowing nothing about the environment. After thousands of training episodes it converges on a near-optimal path from the start position to the goal, avoiding obstacles along the way.

---

## What it does

- Trains an epsilon-greedy Q-learning agent on a 10×10 grid
- Logs per-episode reward, steps, and epsilon to a CSV file
- After training, runs the greedy policy and prints the robot's path
- Renders the grid in the terminal showing the path taken
- Includes two maps: `simple` and `hard`

---

## Project structure

```
src/
  main.rs          # entry point: runs training, then the greedy demo
  environment.rs   # grid world, step function, rewards, rendering
  agent.rs         # Q-table, epsilon-greedy selection, update rule
  training.rs      # episode loop, CSV logging, greedy evaluation
```

---

## Reinforcement learning recap

**State**: robot's (x, y) position, encoded as a flat index `y * width + x`.

**Actions**: Up, Down, Left, Right.

**Rewards**:
| Transition | Reward |
|---|---|
| Step on empty cell | −1 |
| Bump a wall or edge | −1 (stays in place) |
| Step on obstacle | −50 |
| Reach goal | +100 |

**Q-table**: `Vec<f64>` of size `states × 4`. Entry for state `s`, action `a` lives at `s * 4 + a.index()`.

**Update rule** (Bellman equation, one-step bootstrap):

```
Q(s, a) ← Q(s, a) + α · (r + γ · max_a' Q(s', a') − Q(s, a))
```

| Symbol | Meaning |
|---|---|
| α (alpha) | Learning rate — how much each new experience overwrites the old estimate |
| γ (gamma) | Discount factor — how much future rewards are worth relative to immediate ones |
| ε (epsilon) | Exploration probability — decays from 1.0 toward 0.05 over training |

---

## Hyperparameters

| Parameter | Simple map | Hard map |
|---|---|---|
| alpha | 0.1 | 0.1 |
| gamma | 0.95 | 0.95 |
| epsilon start | 1.0 | 1.0 |
| epsilon min | 0.05 | 0.05 |
| epsilon decay | 0.9995 | 0.9995 |
| episodes | 10,000 | 15,000 |
| max steps/episode | 200 | 300 |

---

## Learning curve

Training logs are written to `training_simple.csv` and `training_hard.csv`. Plot them in Python:

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("training_simple.csv")
df["reward_ma"] = df["total_reward"].rolling(200).mean()
plt.plot(df["episode"], df["reward_ma"])
plt.xlabel("Episode")
plt.ylabel("Reward (200-ep moving average)")
plt.title("Q-Learning Robot — Simple Map")
plt.tight_layout()
plt.savefig("learning_curve_simple.png")
plt.show()
```

---

## Usage

```bash
cargo run --release
```

Tests:

```bash
cargo test
cargo clippy
cargo fmt
```

---

## Rust vs Python timing

Same map, same hyperparameters, same 10,000 episodes, seeded RNG.

| Version | Episodes | Time | Speedup |
|---|---|---|---|
| Rust (`--release`) | 10,000 | 208ms | 19.5× |
| Python / NumPy | 10,000 | 4,052ms | 1× |

Benchmarked on the simple 10×10 map. The Python version uses NumPy for the Q-table but pure Python for the episode loop. The Rust version is single-threaded with no SIMD or special optimisation beyond `--release`.

---

## Hyperparameter experiment results

All experiments run on the simple map for 10,000 episodes. Final avg reward is over the last 1,000 episodes.

| Experiment | Final Avg Reward | Steps | Reached Goal? | Notes |
|---|---|---|---|---|
| baseline | 81.88 | 18 | YES | Solid convergence |
| gamma = 0 | -199.74 | 200 (timeout) | NO | Myopic — ignores all future reward, loops forever |
| no exploration (ε=0) | 83.00 | 18 | YES | Reaches goal by tie-break accident, not learning |
| fast decay (ε×0.98) | 80.52 | 18 | YES | Slightly lower reward — locks in suboptimal policy early |
| high alpha (0.9) | 81.67 | 18 | YES | Noisier convergence, same final quality |
| low gamma (0.5) | 82.08 | 18 | YES | Short-sighted but grid is small enough to compensate |

**Key findings:**
- `gamma=0` is the clearest failure — the agent can't plan ahead at all
- `no_exploration` succeeding is misleading: it only works because action index 0 (Up) wins every tie-break and that path happens to reach the goal. Try it on the hard map and it fails
- `fast_decay` converges but plateaus ~1.5 reward points lower — exploration was cut short before the agent mapped the full grid

---

## Milestones

- [x] Environment with `step()`, rewards, and rendering
- [x] Unit tests for walls, edges, obstacles, and goal
- [x] Random agent baseline
- [x] Q-learning agent with epsilon-greedy policy
- [x] Training loop with CSV logging
- [x] Greedy evaluation with terminal path render
- [x] Hyperparameter experiments (gamma=0, no exploration, fast decay, high alpha, low gamma)
- [x] Python/NumPy reference implementation + timing comparison
- [x] Learning curve plot (`learning_curve.png`)
- [ ] Optional: macroquad visualisation
- [ ] Optional: larger maps / continuous state experiments

---

## License

MIT — see [LICENSE](LICENSE).
