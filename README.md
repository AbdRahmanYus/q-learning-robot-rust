# Q-Learning Robot (Rust)

A robot that learns to navigate a 2D grid world using Q-learning, written from scratch in Rust. No RL libraries — just the update rule, a Q-table, and `rand`.

The agent starts knowing nothing about the environment. After thousands of training episodes it converges on a near-optimal path from the start position to the goal, avoiding obstacles along the way.

---

## Learning curve

![Learning curve — Rust vs Python](learning_curve.png)

Both the Rust and Python agents converge to a stable reward of ~+82 on the simple map. The curve rises steeply from episode ~500 (once epsilon drops enough for exploitation to dominate) and plateaus by episode ~6,000.

---

## What it does

- Trains an epsilon-greedy Q-learning agent on a 10×10 grid
- Logs per-episode reward, steps, and epsilon to a CSV file
- After training, runs the greedy policy and prints the robot's path
- Renders the grid in the terminal showing the path taken
- Includes two maps: `simple` and `hard`
- Runs a suite of hyperparameter experiments with printed predictions and confirmed results

---

## Project structure

```
src/
  main.rs          # entry point: training, greedy demo, experiments, timing
  environment.rs   # grid world, step function, rewards, rendering, preset maps
  agent.rs         # Q-table, epsilon-greedy selection, Bellman update rule
  training.rs      # episode loop, CSV logging, greedy evaluation
  experiments.rs   # hyperparameter variants and confirmation experiments
scripts/
  benchmark.py     # Python/NumPy reference implementation + side-by-side plot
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

## Results on two maps

Both maps are solved reliably. The greedy policy finds an 18-step path to the goal on each.

**Simple map** — greedy path after 10,000 episodes:
```
........  
 ###   ...
   #  X  .
   #     .
     ### .
 X     # .
         .
  ###    .
      X  .
         R
```

**Hard map** — greedy path after 15,000 episodes:
```
....#     
 ##.# ##  
 # ...#   
 # ##.# X 
   # .....
#  # ### .
  X      .
 ### X # .
       # .
         R
```

(`R` = robot at goal, `.` = path taken, `#` = wall, `X` = obstacle, `G` = goal)

---

## Hyperparameter experiment results

All experiments on the simple map, 10,000 episodes. Final avg reward is over the last 1,000 episodes.

| Experiment | Final Avg Reward | Steps | Reached Goal? | Notes |
|---|---|---|---|---|
| baseline | 81.88 | 18 | YES | Solid convergence |
| gamma = 0 | −199.74 | 200 (timeout) | **NO** | Cannot plan ahead — goal signal never propagates back |
| no exploration (ε=0) | 83.00 | 18 | YES* | Reaches goal by fixed tie-break, not by learning |
| fast decay (ε×0.98) | 80.52 | 18 | YES | Exploration stops at ~200 episodes, slightly suboptimal |
| high alpha (0.9) | 81.67 | 18 | YES | Faster early convergence, slightly noisier plateau |
| low gamma (0.5) | 82.08 | 18 | YES | Short-sighted but 10×10 grid is small enough to compensate |

**Confirmed by experiment:**

- **`gamma=0`**: agent times out every episode (200 steps, reward −199.74). Without discounting, the Q-values at every state converge toward the immediate reward only. The goal signal at state 99 never propagates back to state 0, so the agent has no gradient to follow.

- **`no_exploration` (ε=0 from start)**: reaches the goal on both maps, but *not* because it learned anything. With a zero-initialised Q-table, `argmax` always returns action index 0 (Up) on every tie. That fixed path happens to be unobstructed on both preset maps. Every episode is identical — the Q-table never diversifies. If you add one wall on that path it fails immediately.

---

## Rust vs Python timing

Same map, same hyperparameters, same 10,000 episodes, seeded RNG.

| Version | Episodes | Time | Speedup |
|---|---|---|---|
| Rust (`--release`) | 10,000 | ~70ms | ~32× |
| Python / NumPy | 10,000 | ~2.3s | 1× |

Benchmarked on the simple 10×10 map. The Python version uses NumPy for the Q-table but pure Python for the episode loop. The Rust version is single-threaded with no SIMD or special optimisation beyond `--release`.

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

Generate learning curve plot (requires `numpy` and `matplotlib`):

```bash
python scripts/benchmark.py
```

**Optional macroquad visualisation** (animated window showing the robot moving):

```bash
cargo run --release --features visualise
```

> Requires the MSVC linker (`link.exe`) or a full MinGW-w64 toolchain with Windows import libraries. See setup notes below.

### Visualiser setup

The visualiser is gated behind the `visualise` feature flag and uses [macroquad 0.4](https://github.com/not-fl3/macroquad). It needs a linker that can resolve Windows system libraries (`imm32`, `opengl32`, etc.).

**Option A — MSVC (recommended on Windows):**
1. Open **Visual Studio Installer**, select "Visual Studio Build Tools", click **Modify**, check **"Desktop development with C++"**, and install.
2. Switch Rust to the MSVC toolchain: `rustup default stable-x86_64-pc-windows-msvc`
3. `cargo run --release --features visualise`

**Option B — MSYS2/MinGW:**
1. Install [MSYS2](https://www.msys2.org/)
2. In the MSYS2 terminal: `pacman -S mingw-w64-x86_64-gcc`
3. Add `C:\msys64\mingw64\bin` to your PATH
4. `cargo run --release --features visualise`

**Controls:**
- `Space` — replay the path after the robot reaches the goal
- `Esc` / `Q` — close the window

---

## Milestones

- [x] Environment with `step()`, rewards, and rendering
- [x] Unit tests for walls, edges, obstacles, and goal
- [x] Random agent baseline — episodes end correctly
- [x] Q-learning agent with epsilon-greedy policy and Bellman update
- [x] Training loop with CSV logging
- [x] Greedy evaluation with terminal path render
- [x] Agent reliably learns on two different maps (simple + hard)
- [x] Hyperparameter experiments with predictions and confirmed results
- [x] `gamma=0` confirmed: agent loops forever, never reaches goal
- [x] `epsilon=0` confirmed: reaches goal by tie-break accident, not learning
- [x] Python/NumPy reference implementation + timing comparison (~32× speedup)
- [x] Learning curve plot embedded in README
- [x] Zero `cargo clippy` warnings, `cargo fmt` applied
- [x] Optional: macroquad visualisation written (`src/visualise.rs`, `--features visualise`)

---

## License

MIT — see [LICENSE](LICENSE).
