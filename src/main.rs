mod agent;
mod environment;
mod experiments;
mod training;
mod visualise;

use std::time::Instant;

use agent::Agent;
use environment::{map_hard, map_simple};
use training::{print_learning_curve, run_greedy, train};

// ---------------------------------------------------------------------------
// Window configuration for macroquad (only compiled when feature is active)
// ---------------------------------------------------------------------------
#[cfg(feature = "visualise")]
fn window_conf() -> macroquad::prelude::Conf {
    macroquad::prelude::Conf {
        window_title: "Q-Learning Robot".to_owned(),
        window_width: 16 + 10 * 56,   // PADDING*2 + WIDTH * CELL_SIZE
        window_height: 16 + 10 * 56 + 64 + 16, // + HUD_HEIGHT + extra
        window_resizable: false,
        ..Default::default()
    }
}

// The macroquad::main macro replaces the real main when the feature is on.
#[cfg(feature = "visualise")]
#[macroquad::main(window_conf)]
async fn main() {
    run_text_training();

    // Train the simple map agent for the visualiser
    let simple = map_simple();
    println!("\nTraining visualisation agent on simple map (10,000 episodes)...");
    let mut agent = Agent::new(simple.num_states(), 0.1, 0.95, 1.0, 0.05, 0.9995);
    train(&simple, &mut agent, 10_000, 200, "training_simple_vis.csv")
        .expect("failed to write CSV");

    println!("Opening visualisation window...");
    println!("  Space = replay path after goal reached");
    println!("  Esc / Q = close window");

    visualise::window::run(&simple, &agent, 10_000).await;
}

// Normal (non-visualise) entry point
#[cfg(not(feature = "visualise"))]
fn main() {
    run_text_training();
}

// ---------------------------------------------------------------------------
// Shared training logic used by both entry points
// ---------------------------------------------------------------------------
fn run_text_training() {
    println!("=== Q-Learning Robot ===\n");

    let simple = map_simple();
    let hard = map_hard();

    // -----------------------------------------------------------------------
    // Map: Simple
    // -----------------------------------------------------------------------
    println!("--- Map: Simple ---");
    let t0 = Instant::now();
    run_experiment(&simple, "simple", 10_000, 200, 500, "training_simple.csv");
    let simple_elapsed = t0.elapsed();
    println!("  Training time: {:.2?}", simple_elapsed);

    // -----------------------------------------------------------------------
    // Map: Hard
    // -----------------------------------------------------------------------
    println!("\n\n--- Map: Hard ---");
    let t1 = Instant::now();
    run_experiment(&hard, "hard", 15_000, 300, 1000, "training_hard.csv");
    let hard_elapsed = t1.elapsed();
    println!("  Training time: {:.2?}", hard_elapsed);

    // -----------------------------------------------------------------------
    // Hyperparameter experiments
    // -----------------------------------------------------------------------
    println!("\n\n=== Hyperparameter Experiments (simple map) ===");
    println!("Predicted outcomes:");
    println!("  gamma=0        → no future lookahead, goal signal never propagates back");
    println!("  no_exploration → Q-table all zeros, fixed tie-break path, accidental success");
    println!("  fast_decay     → exploration stops at ~200 episodes, suboptimal policy");
    println!("  high_alpha     → converges fast but oscillates");
    println!("  low_gamma      → short-sighted, finds goal but Q-values near start are tiny");
    experiments::run_all(&simple);

    // -----------------------------------------------------------------------
    // Confirmation experiments
    // -----------------------------------------------------------------------
    println!("\n\n=== Confirmation Experiments ===");
    experiments::confirm_gamma_zero(&simple);
    experiments::confirm_no_exploration(&simple, &hard);

    // -----------------------------------------------------------------------
    // Timing summary
    // -----------------------------------------------------------------------
    println!("\n=== Timing Summary ===");
    println!("  Simple map  10,000 episodes: {:.2?}", simple_elapsed);
    println!("  Hard   map  15,000 episodes: {:.2?}", hard_elapsed);
    println!("  Python/NumPy 10,000 episodes: 4.052s  (see scripts/benchmark.py)");
    println!(
        "  Rust speedup: ~{:.0}x",
        4.052 / simple_elapsed.as_secs_f64()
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

    let stats =
        train(env, &mut agent, episodes, max_steps, csv_path).expect("failed to write CSV");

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
