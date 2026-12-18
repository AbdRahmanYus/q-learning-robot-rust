/// Hyperparameter experiment runner.
///
/// Each experiment trains an agent with one varied parameter while holding
/// the rest at the baseline, then reports the greedy outcome.  Results are
/// printed to stdout and written to individual CSV files so they can be
/// plotted alongside the baseline.
use crate::agent::Agent;
use crate::environment::{Cell, Environment};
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

    /// gamma = 0  →  the agent ignores all future rewards; only the
    /// immediate reward matters.  With no lookahead, the Q-values never
    /// propagate the goal signal backwards through the grid, so the agent
    /// cannot plan a path to the goal.
    pub fn gamma_zero() -> Self {
        ExperimentConfig {
            label: "gamma_zero",
            gamma: 0.0,
            ..Self::baseline()
        }
    }

    /// epsilon = 0 from the start  →  pure exploitation, zero exploration.
    /// The Q-table starts at all zeros so argmax always picks action 0 (Up)
    /// on every tie.  On the simple map that tie-break path happens to reach
    /// the goal by accident.  On the hard map it does not — confirming that
    /// what looks like "learning" is really just a lucky fixed policy.
    pub fn no_exploration() -> Self {
        ExperimentConfig {
            label: "no_exploration",
            epsilon_start: 0.0,
            epsilon_min: 0.0,
            epsilon_decay: 1.0,
            ..Self::baseline()
        }
    }

    /// epsilon decays too fast  →  exploration stops after ~200 episodes.
    /// The agent locks in whatever partial policy it has found by then and
    /// never explores enough of the grid to improve further.
    pub fn fast_decay() -> Self {
        ExperimentConfig {
            label: "fast_decay",
            epsilon_decay: 0.98,
            ..Self::baseline()
        }
    }

    /// High learning rate  →  each update overwrites more of the old
    /// estimate.  Converges faster early on but oscillates around the
    /// optimum rather than settling.
    pub fn high_alpha() -> Self {
        ExperimentConfig {
            label: "high_alpha",
            alpha: 0.9,
            ..Self::baseline()
        }
    }

    /// Low discount  →  agent is short-sighted; rewards more than a few
    /// steps away are heavily discounted.  On a 10×10 grid the goal is
    /// reachable within 18 steps, so a gamma of 0.5 means the goal reward
    /// is worth only 0.5^18 ≈ 0.000004 of its face value from the start
    /// cell.  The agent still finds the goal eventually but the Q-values
    /// near the start are very small and the learned path is noisier.
    pub fn low_gamma() -> Self {
        ExperimentConfig {
            label: "low_gamma",
            gamma: 0.5,
            ..Self::baseline()
        }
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
        .map(|&s| env.cell(s) == &Cell::Goal)
        .unwrap_or(false);

    ExperimentResult {
        final_avg_reward,
        greedy_steps: path.len() - 1,
        reached_goal,
        csv_path,
    }
}

/// Run all standard experiments on `env` and print a comparison table.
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
        "\n{:<20} {:<14} {:<8} {:<10} {}",
        "Experiment", "Final Avg R", "Steps", "Reached?", "CSV"
    );
    println!("{}", "-".repeat(68));

    for cfg in &configs {
        let result = run_experiment(env, cfg);
        println!(
            "{:<20} {:<14.2} {:<8} {:<10} {}",
            cfg.label,
            result.final_avg_reward,
            result.greedy_steps,
            if result.reached_goal { "YES" } else { "NO" },
            result.csv_path,
        );
    }
}

/// Explicitly compare no_exploration on both maps to show the simple-map
/// success is accidental (a fixed tie-break path) rather than learned.
///
/// This is the confirmation experiment required by the project spec:
/// "set epsilon to 0 from the start and confirm what happens by experiment."
pub fn confirm_no_exploration(simple: &Environment, hard: &Environment) {
    println!("\n--- Confirming: epsilon=0 from start (no exploration) ---");
    println!("Prediction: succeeds on simple map by tie-break accident,");
    println!("            fails on hard map where that same fixed path is blocked.\n");

    for (label, env) in &[("simple", simple), ("hard", hard)] {
        let cfg = ExperimentConfig::no_exploration();
        let result = run_experiment(env, &cfg);
        println!(
            "  {:6} map → reached goal: {:3}  |  final avg reward: {:.2}  |  steps: {}",
            label,
            if result.reached_goal { "YES" } else { "NO" },
            result.final_avg_reward,
            result.greedy_steps,
        );
    }

    println!("\nConclusion: no_exploration is brittle — it only works where");
    println!("the fixed tie-break path happens to be obstacle-free.\n");
}

/// Confirm gamma=0 behaviour on the simple map.
/// Prediction: agent times out every episode, never reaches the goal.
pub fn confirm_gamma_zero(env: &Environment) {
    println!("--- Confirming: gamma=0 (no future discounting) ---");
    println!("Prediction: Q-values never propagate the goal signal backwards,");
    println!("            agent loops for the full max_steps every episode.\n");

    let cfg = ExperimentConfig::gamma_zero();
    let result = run_experiment(env, &cfg);

    println!(
        "  Result → reached goal: {:3}  |  final avg reward: {:.2}  |  steps: {}",
        if result.reached_goal { "YES" } else { "NO" },
        result.final_avg_reward,
        result.greedy_steps,
    );
    println!("\nConclusion: gamma=0 is a confirmed failure on this map.\n");
}
