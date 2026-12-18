//! Optional macroquad visualisation.
//!
//! Compile and run with:
//!   cargo run --release --features visualise
//!
//! The window shows:
//!   - The full grid with walls, obstacles, and the goal
//!   - The robot moving along its greedy path one step at a time
//!   - The visited path drawn in blue
//!   - A HUD with the current step, total reward, and episode count

#[cfg(feature = "visualise")]
pub mod window {
    use macroquad::prelude::*;

    use crate::agent::Agent;
    use crate::environment::{Cell, Environment};
    use crate::training::run_greedy;

    // -----------------------------------------------------------------------
    // Layout constants
    // -----------------------------------------------------------------------

    const CELL_SIZE: f32 = 56.0;
    const PADDING: f32 = 16.0;
    const HUD_HEIGHT: f32 = 64.0;

    // Colour palette
    const COL_BG: Color = Color::new(0.13, 0.13, 0.15, 1.0);
    const COL_EMPTY: Color = Color::new(0.22, 0.22, 0.26, 1.0);
    const COL_WALL: Color = Color::new(0.35, 0.35, 0.40, 1.0);
    const COL_OBSTACLE: Color = Color::new(0.80, 0.25, 0.25, 1.0);
    const COL_GOAL: Color = Color::new(0.20, 0.75, 0.40, 1.0);
    const COL_PATH: Color = Color::new(0.25, 0.50, 0.85, 1.0);
    const COL_ROBOT: Color = Color::new(1.00, 0.80, 0.10, 1.0);
    const COL_HUD_BG: Color = Color::new(0.10, 0.10, 0.12, 1.0);
    const COL_TEXT: Color = WHITE;

    // Animation: seconds to pause between steps
    const STEP_DELAY: f64 = 0.18;

    // -----------------------------------------------------------------------
    // Entry point
    // -----------------------------------------------------------------------

    /// Train `episodes` episodes, then open a window and animate the greedy
    /// path.  When the robot reaches the goal the path replays automatically.
    pub async fn run(env: &Environment, agent: &Agent, episodes_trained: usize) {
        let (path, total_reward) = run_greedy(env, agent, 500);

        let win_w = PADDING * 2.0 + env.width as f32 * CELL_SIZE;
        let win_h = PADDING * 2.0 + env.height as f32 * CELL_SIZE + HUD_HEIGHT;

        // macroquad reads window config from a global before the first frame.
        // We set it via the conf() function registered in main.rs; here we
        // just trust the caller set it up correctly.
        let _ = (win_w, win_h); // sizes informational — window is fixed by conf

        let mut step_index: usize = 0;
        let mut last_tick = get_time();
        let mut done = false;

        loop {
            // Advance animation
            let now = get_time();
            if !done && now - last_tick >= STEP_DELAY {
                last_tick = now;
                if step_index + 1 < path.len() {
                    step_index += 1;
                } else {
                    done = true;
                }
            }

            // Replay when animation finishes
            if done && is_key_pressed(KeyCode::Space) {
                step_index = 0;
                done = false;
                last_tick = get_time();
            }

            if is_key_pressed(KeyCode::Escape) || is_key_pressed(KeyCode::Q) {
                break;
            }

            // ---------------------------------------------------------------
            // Draw
            // ---------------------------------------------------------------
            clear_background(COL_BG);

            draw_grid(env, &path[..=step_index], path[step_index]);
            draw_hud(
                env,
                step_index,
                path.len() - 1,
                total_reward,
                episodes_trained,
                done,
            );

            next_frame().await;
        }
    }

    // -----------------------------------------------------------------------
    // Drawing helpers
    // -----------------------------------------------------------------------

    fn cell_rect(env: &Environment, state: usize) -> (f32, f32, f32, f32) {
        let (x, y) = env.to_xy(state);
        let px = PADDING + x as f32 * CELL_SIZE;
        let py = PADDING + y as f32 * CELL_SIZE;
        (px, py, CELL_SIZE - 2.0, CELL_SIZE - 2.0)
    }

    fn draw_grid(env: &Environment, visited: &[usize], robot: usize) {
        for state in 0..env.num_states() {
            let (px, py, w, h) = cell_rect(env, state);

            let base_col = match env.cell(state) {
                Cell::Empty => COL_EMPTY,
                Cell::Wall => COL_WALL,
                Cell::Obstacle => COL_OBSTACLE,
                Cell::Goal => COL_GOAL,
            };

            // Tint visited path cells
            let col = if visited.contains(&state) && *env.cell(state) == Cell::Empty {
                COL_PATH
            } else {
                base_col
            };

            draw_rectangle(px, py, w, h, col);

            // Cell label
            let label = match env.cell(state) {
                Cell::Wall => "#",
                Cell::Obstacle => "X",
                Cell::Goal => "G",
                Cell::Empty => "",
            };
            if !label.is_empty() {
                draw_text(label, px + w * 0.35, py + h * 0.65, 22.0, COL_TEXT);
            }
        }

        // Draw robot on top
        let (px, py, w, h) = cell_rect(env, robot);
        let cx = px + w / 2.0;
        let cy = py + h / 2.0;
        draw_circle(cx, cy, w * 0.32, COL_ROBOT);
        draw_text("R", cx - 6.0, cy + 7.0, 20.0, BLACK);
    }

    fn draw_hud(
        env: &Environment,
        step: usize,
        total_steps: usize,
        total_reward: f64,
        episodes: usize,
        done: bool,
    ) {
        let hud_y = PADDING + env.height as f32 * CELL_SIZE + 4.0;
        let win_w = PADDING * 2.0 + env.width as f32 * CELL_SIZE;

        draw_rectangle(0.0, hud_y, win_w, HUD_HEIGHT + PADDING, COL_HUD_BG);

        let txt = format!(
            "Step {}/{}   Reward: {:.0}   Trained: {} episodes",
            step, total_steps, total_reward, episodes
        );
        draw_text(&txt, PADDING, hud_y + 24.0, 20.0, COL_TEXT);

        if done {
            draw_text(
                "Goal reached!  [Space] replay   [Esc] quit",
                PADDING,
                hud_y + 48.0,
                18.0,
                COL_GOAL,
            );
        } else {
            draw_text(
                "[Esc] quit",
                PADDING,
                hud_y + 48.0,
                18.0,
                Color::new(0.6, 0.6, 0.6, 1.0),
            );
        }
    }
}
