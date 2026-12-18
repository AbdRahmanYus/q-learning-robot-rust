use std::fs::File;
use std::io::{BufWriter, Write};

use rand::rngs::StdRng;
use rand::SeedableRng; // deterministic RNG so runs are reproducible

use crate::agent::Agent;
use crate::environment::Environment;

/// Per-episode statistics written to the CSV.
pub struct EpisodeStats {
    pub episode: usize,
    pub total_reward: f64,
    pub steps: usize,
    pub epsilon: f64,
}

/// Run `num_episodes` training episodes, writing stats to `csv_path`.
///
/// Returns the final trained agent.
pub fn train(
    env: &Environment,
    agent: &mut Agent,
    num_episodes: usize,
    max_steps: usize,
    csv_path: &str,
) -> std::io::Result<Vec<EpisodeStats>> {
    // Use a seeded, deterministic RNG so results are reproducible.
    // Change the seed to get different runs.
    let mut rng = StdRng::seed_from_u64(42);

    let file = File::create(csv_path)?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "episode,total_reward,steps,epsilon")?;

    let mut all_stats: Vec<EpisodeStats> = Vec::with_capacity(num_episodes);

    for episode in 0..num_episodes {
        let mut state = env.start;
        let mut total_reward = 0.0;
        let mut steps = 0;

        loop {
            let action = agent.select_action(state, &mut rng);
            let result = env.step(state, action);

            agent.update(state, action, result.reward, result.next_state, result.done);

            total_reward += result.reward;
            steps += 1;
            state = result.next_state;

            if result.done || steps >= max_steps {
                break;
            }
        }

        agent.decay_epsilon();

        writeln!(
            writer,
            "{},{:.2},{},{:.4}",
            episode, total_reward, steps, agent.epsilon
        )?;

        all_stats.push(EpisodeStats {
            episode,
            total_reward,
            steps,
            epsilon: agent.epsilon,
        });
    }

    writer.flush()?;
    Ok(all_stats)
}

/// Run one greedy episode (epsilon = 0) and return the path of states visited.
/// Stops when the goal is reached, an obstacle is hit, or `max_steps` is reached.
pub fn run_greedy(env: &Environment, agent: &Agent, max_steps: usize) -> (Vec<usize>, f64) {
    let mut state = env.start;
    let mut path = vec![state];
    let mut total_reward = 0.0;

    for _ in 0..max_steps {
        let action = agent.greedy_action(state);
        let result = env.step(state, action);
        total_reward += result.reward;
        state = result.next_state;
        path.push(state);
        if result.done {
            break;
        }
    }

    (path, total_reward)
}

/// Print a rolling average of `total_reward` over `window` episodes.
pub fn print_learning_curve(stats: &[EpisodeStats], window: usize) {
    println!(
        "\n{:<10} {:<14} {:<8} {:<8}",
        "Episode", "Avg Reward", "Steps", "Epsilon"
    );
    println!("{}", "-".repeat(42));
    for chunk in stats.chunks(window) {
        let last = chunk.last().unwrap();
        let avg_reward: f64 =
            chunk.iter().map(|s| s.total_reward).sum::<f64>() / chunk.len() as f64;
        println!(
            "{:<10} {:<14.2} {:<8} {:<8.4}",
            last.episode, avg_reward, last.steps, last.epsilon
        );
    }
}
