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

| Version | Episodes | Time |
|---|---|---|
| Rust (--release) | 10,000 | _TBD_ |
| Python / NumPy | 10,000 | _TBD_ |

> Will be filled in once the Python version is benchmarked side-by-side.

---

## Milestones

- [x] Environment with `step()`, rewards, and rendering
- [x] Unit tests for walls, edges, obstacles, and goal
- [x] Random agent baseline
- [x] Q-learning agent with epsilon-greedy policy
- [x] Training loop with CSV logging
- [x] Greedy evaluation with terminal path render
- [ ] Optional: macroquad visualisation
- [ ] Python timing comparison
- [ ] Harder maps and hyperparameter experiments

---

## License

MIT — see [LICENSE](LICENSE).
