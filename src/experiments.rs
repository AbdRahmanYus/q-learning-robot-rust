/// Hyperparameter experiment runner.
///
/// Each experiment trains an agent with one varied parameter while holding
/// the rest at the baseline, then reports the greedy outcome.  Results are
/// printed to stdout and written to individual CSV files so they can be
/// plotted alongside the baseline.
use crate::agent::Agent;
use crate::environment::Environment;
use crate::training::{run_greedy, train};

pub struct ExperimentConfig {
    pub label: &'static str,
    pub alpha: f64,
    pub gamma: f64,
    pub epsilon_start: f64,
    pub epsilon_min: f64,
    pub epsilon_decay: f64,
    pub episodes: usize,
    pub max_steps: usize,
}

impl ExperimentConfig {
    /// Baseline that reliably learns on the simple map.
    pub fn baseline() -> Self {
        ExperimentConfig {
            label: "baseline",
            alpha: 0.1,
            gamma: 0.95,
            epsilon_start: 1.0,
            epsilon_min: 0.05,
            epsilon_decay: 0.9995,
            episodes: 10_000,
            max_steps: 200,
        }
    }

    /// gamma = 0  →  agent ignores all future rewards, only the immediate
    /// reward matters.  It should still reach the goal eventually but will
    /// not learn a *short* path because it cannot see past one step.
    pub fn gamma_zero() -> Self {
        ExperimentConfig {
            label: "gamma_zero",
            gamma: 0.0,
            ..Self::baseline()
        }
    }

    /// epsilon = 0 from the start  →  pure exploitation with zero
    /// exploration.  The Q-table starts at all zeros so every action looks
    /// equally good; the robot follows whatever the first random tie-break
    /// picks and never updates those values meaningfully.  Expect failure.
    pub fn no_exploration() -> Self {
        ExperimentConfig {
            label: "no_exploration",
            epsilon_start: 0.0,
            epsilon_min: 0.0,
            epsilon_decay: 1.0, // decay doesn't matter — already at zero
            ..Self::baseline()
        }
    }

    /// epsilon decays too fast  →  the agent stops exploring after ~400
    /// episodes (epsilon hits 0.05 at e^(-6) ≈ 0.0025 decay per step,
    /// so 0.98^400 ≈ 0.0003).  It locks in a suboptimal policy early.
    pub fn fast_decay() -> Self {
        ExperimentConfig {
            label: "fast_decay",
            epsilon_decay: 0.98, // reaches floor in ~200 episodes
            ..Self::baseline()
        }
    }

    /// High learning rate  →  each update overwrites more of the old
    /// estimate.  Can learn faster but oscillates and may not converge.
    pub fn high_alpha() -> Self {
        ExperimentConfig {
            label: "high_alpha",
            alpha: 0.9,
            ..Self::baseline()
        }
    }

    /// Low discount  →  agent is short-sighted; discounts rewards beyond
    /// two or three steps heavily.  Should still reach the goal on a small
    /// grid but may not find the shortest path.
    pub fn low_gamma() -> Self {
        ExperimentConfig {
            label: "low_gamma",
            gamma: 0.5,
            ..Self::baseline()
        }
    }
}

/// Run all configured experiments on `env` and print a comparison table.
pub fn run_all(env: &Environment) {
    let configs = vec![
        ExperimentConfig::baseline(),
        ExperimentConfig::gamma_zero(),
        ExperimentConfig::no_exploration(),
        ExperimentConfig::fast_decay(),
        ExperimentConfig::high_alpha(),
        ExperimentConfig::low_gamma(),
    ];

    println!(
        "\n{:<20} {:<12} {:<12} {:<10} {:<10}",
        "Experiment", "Final Avg R", "Steps", "Reached?", "CSV"
    );
    println!("{}", "-".repeat(66));

    for cfg in &configs {
        let result = run_experiment(env, cfg);
        println!(
            "{:<20} {:<12.2} {:<12} {:<10} {}",
            cfg.label,
            result.final_avg_reward,
            result.greedy_steps,
            if result.reached_goal { "YES" } else { "NO" },
            result.csv_path,
        );
    }
}

struct ExperimentResult {
    final_avg_reward: f64,
    greedy_steps: usize,
    reached_goal: bool,
    csv_path: String,
}

fn run_experiment(env: &Environment, cfg: &ExperimentConfig) -> ExperimentResult {
    let mut agent = Agent::new(
        env.num_states(),
        cfg.alpha,
        cfg.gamma,
        cfg.epsilon_start,
        cfg.epsilon_min,
        cfg.epsilon_decay,
    );

    let csv_path = format!("experiment_{}.csv", cfg.label);

    let stats = train(env, &mut agent, cfg.episodes, cfg.max_steps, &csv_path)
        .expect("failed to write experiment CSV");

    // Average reward over the last 10 % of episodes.
    let tail = &stats[stats.len() * 9 / 10..];
    let final_avg_reward =
        tail.iter().map(|s| s.total_reward).sum::<f64>() / tail.len() as f64;

    let (path, _) = run_greedy(env, &agent, cfg.max_steps);
    let reached_goal = path
        .last()
        .map(|&s| env.cell(s) == &crate::environment::Cell::Goal)
        .unwrap_or(false);

    ExperimentResult {
        final_avg_reward,
        greedy_steps: path.len() - 1,
        reached_goal,
        csv_path,
    }
}
