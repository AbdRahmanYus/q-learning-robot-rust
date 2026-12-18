mod agent;
mod environment;
mod experiments;
mod training;

use std::time::Instant;

use agent::Agent;
use environment::{map_hard, map_simple};
use training::{print_learning_curve, run_greedy, train};

fn main() {
    println!("=== Q-Learning Robot ===\n");

    // -----------------------------------------------------------------------
    // Map: Simple  (Milestone 3 — trained agent)
    // -----------------------------------------------------------------------
    println!("--- Map: Simple ---");
    let t0 = Instant::now();
    run_experiment(
        &map_simple(),
        "simple",
        10_000,
        200,
        500,
        "training_simple.csv",
    );
    let simple_elapsed = t0.elapsed();
    println!("  Training time: {:.2?}", simple_elapsed);

    // -----------------------------------------------------------------------
    // Map: Hard  (Milestone 3 — harder layout)
    // -----------------------------------------------------------------------
    println!("\n\n--- Map: Hard ---");
    let t1 = Instant::now();
    run_experiment(
        &map_hard(),
        "hard",
        15_000,
        300,
        1000,
        "training_hard.csv",
    );
    let hard_elapsed = t1.elapsed();
    println!("  Training time: {:.2?}", hard_elapsed);

    // -----------------------------------------------------------------------
    // Milestone 5 — Hyperparameter experiments
    // -----------------------------------------------------------------------
    println!("\n\n=== Hyperparameter Experiments (simple map) ===");
    println!("Predicted outcomes:");
    println!("  gamma=0        → agent is myopic, may reach goal but not via shortest path");
    println!("  no_exploration → Q-table all zeros, tie-break locks in first path, likely fails");
    println!("  fast_decay     → stops exploring too early, suboptimal or no policy");
    println!("  high_alpha     → fast but noisy convergence");
    println!("  low_gamma      → short-sighted, finds goal but not efficient path");
    experiments::run_all(&map_simple());

    // -----------------------------------------------------------------------
    // Milestone 6 — Rust timing summary (Python comparison filled in README)
    // -----------------------------------------------------------------------
    println!("\n\n=== Timing Summary ===");
    println!(
        "  Simple map  10,000 episodes: {:.2?}",
        simple_elapsed
    );
    println!(
        "  Hard   map  15,000 episodes: {:.2?}",
        hard_elapsed
    );
    println!("  (See README for Python/NumPy comparison)");
}

fn run_experiment(
    env: &environment::Environment,
    name: &str,
    episodes: usize,
    max_steps: usize,
    curve_window: usize,
    csv_path: &str,
) {
    let mut agent = Agent::new(
        env.num_states(),
        0.1,    // alpha
        0.95,   // gamma
        1.0,    // epsilon start
        0.05,   // epsilon min
        0.9995, // epsilon decay
    );

    println!(
        "Training {} episodes on the {} map … (logging to {})",
        episodes, name, csv_path
    );

    let stats = train(env, &mut agent, episodes, max_steps, csv_path)
        .expect("failed to write CSV");

    print_learning_curve(&stats, curve_window);

    let (path, total_reward) = run_greedy(env, &agent, max_steps);

    println!(
        "\nGreedy demo: {} steps, total reward = {:.1}",
        path.len() - 1,
        total_reward
    );

    if path.last().map(|&s| env.cell(s)) == Some(&environment::Cell::Goal) {
        println!("✓ Robot reached the goal!\n");
    } else {
        println!("✗ Robot did not reach the goal (may need more training).\n");
    }

    println!("Path (state indices): {:?}\n", path);
    println!("Final grid (R = robot at goal, . = path taken):");
    env.render(*path.last().unwrap_or(&env.start), &path);
}
