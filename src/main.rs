mod agent;
mod environment;
mod training;

use agent::Agent;
use environment::{map_hard, map_simple};
use training::{print_learning_curve, run_greedy, train};

fn main() {
    println!("=== Q-Learning Robot ===\n");

    // -----------------------------------------------------------------------
    // Map 1: simple
    // -----------------------------------------------------------------------
    println!("--- Map: Simple ---");
    run_experiment(
        &map_simple(),
        "simple",
        10_000,  // episodes
        200,     // max steps per episode
        500,     // print curve every N episodes
        "training_simple.csv",
    );

    println!("\n\n--- Map: Hard ---");
    run_experiment(
        &map_hard(),
        "hard",
        15_000,
        300,
        1000,
        "training_hard.csv",
    );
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
        0.1,    // alpha  – learning rate
        0.95,   // gamma  – discount factor
        1.0,    // epsilon start
        0.05,   // epsilon floor
        0.9995, // multiplicative decay per episode
    );

    println!(
        "Training {} episodes on the {} map … (logging to {})",
        episodes, name, csv_path
    );

    let stats = train(env, &mut agent, episodes, max_steps, csv_path)
        .expect("failed to write CSV");

    print_learning_curve(&stats, curve_window);

    // -----------------------------------------------------------------------
    // Greedy demo run
    // -----------------------------------------------------------------------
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
