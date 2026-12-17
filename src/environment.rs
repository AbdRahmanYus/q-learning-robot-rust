/// Cell types that make up the grid.
#[derive(Debug, Clone, PartialEq)]
pub enum Cell {
    Empty,
    Wall,
    Obstacle,
    Goal,
}

/// Four actions the robot can take.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Action {
    Up,
    Down,
    Left,
    Right,
}

impl Action {
    /// All actions in a fixed order. The index here matches the Q-table column.
    pub const ALL: [Action; 4] = [Action::Up, Action::Down, Action::Left, Action::Right];

    pub fn index(self) -> usize {
        match self {
            Action::Up => 0,
            Action::Down => 1,
            Action::Left => 2,
            Action::Right => 3,
        }
    }
}

/// Result of one step in the environment.
pub struct StepResult {
    pub next_state: usize,
    pub reward: f64,
    pub done: bool,
}

/// The 2-D grid world.
pub struct Environment {
    pub width: usize,
    pub height: usize,
    cells: Vec<Cell>,
    pub start: usize,
}

impl Environment {
    /// Build an environment from a grid of cells.
    /// The start position is required explicitly so the caller decides where
    /// episodes begin.
    pub fn new(width: usize, height: usize, cells: Vec<Cell>, start: usize) -> Self {
        assert_eq!(
            cells.len(),
            width * height,
            "cells length must equal width * height"
        );
        Environment {
            width,
            height,
            cells,
            start,
        }
    }

    pub fn num_states(&self) -> usize {
        self.width * self.height
    }

    pub fn cell(&self, state: usize) -> &Cell {
        &self.cells[state]
    }

    /// Convert a flat state index to (col, row).
    pub fn to_xy(&self, state: usize) -> (usize, usize) {
        (state % self.width, state / self.width)
    }

    /// Convert (col, row) to a flat state index.
    pub fn to_state(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    /// Apply an action to a state.
    /// - Moving into a wall or the edge of the grid leaves the robot in place.
    /// - Reward: -1 per step, -50 for hitting an obstacle, +100 for the goal.
    /// - The episode ends when the robot reaches the goal or hits an obstacle.
    pub fn step(&self, state: usize, action: Action) -> StepResult {
        let (x, y) = self.to_xy(state);

        // Compute the candidate next position (clamp to grid boundaries).
        let (nx, ny) = match action {
            Action::Up => (x, y.saturating_sub(1)),
            Action::Down => (x, (y + 1).min(self.height - 1)),
            Action::Left => (x.saturating_sub(1), y),
            Action::Right => ((x + 1).min(self.width - 1), y),
        };

        let next_state_candidate = self.to_state(nx, ny);

        // Walls block movement; the robot stays put.
        let next_state = if self.cells[next_state_candidate] == Cell::Wall {
            state
        } else {
            next_state_candidate
        };

        let (reward, done) = match &self.cells[next_state] {
            Cell::Goal => (100.0, true),
            Cell::Obstacle => (-50.0, true),
            Cell::Wall => (-1.0, false), // stayed in place, small step penalty
            Cell::Empty => (-1.0, false),
        };

        StepResult {
            next_state,
            reward,
            done,
        }
    }

    /// Render the grid to stdout. The robot's position is shown as 'R'.
    /// Current path cells are shown as '.'.
    pub fn render(&self, robot: usize, path: &[usize]) {
        for y in 0..self.height {
            for x in 0..self.width {
                let state = self.to_state(x, y);
                let ch = if state == robot {
                    'R'
                } else if path.contains(&state) {
                    '.'
                } else {
                    match self.cells[state] {
                        Cell::Empty => ' ',
                        Cell::Wall => '#',
                        Cell::Obstacle => 'X',
                        Cell::Goal => 'G',
                    }
                };
                print!("{}", ch);
            }
            println!();
        }
    }
}

// ---------------------------------------------------------------------------
// Preset maps
// ---------------------------------------------------------------------------

/// A simple 10×10 map with a few obstacles.
pub fn map_simple() -> Environment {
    use Cell::*;
    #[rustfmt::skip]
    let cells = vec![
        Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, // row 0
        Empty, Wall,  Wall,  Wall,  Empty, Empty, Empty, Empty, Empty, Empty, // row 1
        Empty, Empty, Empty, Wall,  Empty, Empty, Obstacle, Empty, Empty, Empty, // row 2
        Empty, Empty, Empty, Wall,  Empty, Empty, Empty, Empty, Empty, Empty, // row 3
        Empty, Empty, Empty, Empty, Empty, Wall,  Wall,  Wall,  Empty, Empty, // row 4
        Empty, Obstacle, Empty, Empty, Empty, Empty, Empty, Wall,  Empty, Empty, // row 5
        Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, // row 6
        Empty, Empty, Wall,  Wall,  Wall,  Empty, Empty, Empty, Empty, Empty, // row 7
        Empty, Empty, Empty, Empty, Empty, Empty, Obstacle, Empty, Empty, Empty, // row 8
        Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, Goal,  // row 9
    ];
    Environment::new(10, 10, cells, 0) // robot starts top-left
}

/// A harder 10×10 map with more obstacles and a tighter corridor.
pub fn map_hard() -> Environment {
    use Cell::*;
    #[rustfmt::skip]
    let cells = vec![
        Empty, Empty, Empty, Empty, Wall,  Empty, Empty, Empty, Empty, Empty, // row 0
        Empty, Wall,  Wall,  Empty, Wall,  Empty, Wall,  Wall,  Empty, Empty, // row 1
        Empty, Wall,  Empty, Empty, Empty, Empty, Wall,  Empty, Empty, Empty, // row 2
        Empty, Wall,  Empty, Wall,  Wall,  Empty, Wall,  Empty, Obstacle, Empty, // row 3
        Empty, Empty, Empty, Wall,  Empty, Empty, Empty, Empty, Empty, Empty, // row 4
        Wall,  Empty, Empty, Wall,  Empty, Wall,  Wall,  Wall,  Empty, Empty, // row 5
        Empty, Empty, Obstacle, Empty, Empty, Empty, Empty, Empty, Empty, Empty, // row 6
        Empty, Wall,  Wall,  Wall,  Empty, Obstacle, Empty, Wall,  Empty, Empty, // row 7
        Empty, Empty, Empty, Empty, Empty, Empty, Empty, Wall,  Empty, Empty, // row 8
        Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, Empty, Goal,  // row 9
    ];
    Environment::new(10, 10, cells, 0)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_env() -> Environment {
        // 3×3 grid:
        //  S . .
        //  . X .
        //  . . G
        use Cell::*;
        let cells = vec![
            Empty, Empty, Empty,
            Empty, Obstacle, Empty,
            Empty, Empty, Goal,
        ];
        Environment::new(3, 3, cells, 0)
    }

    fn walled_env() -> Environment {
        // 3×3 grid with a wall blocking the right side of the top row:
        //  S # .
        //  . . .
        //  . . G
        use Cell::*;
        let cells = vec![
            Empty, Wall, Empty,
            Empty, Empty, Empty,
            Empty, Empty, Goal,
        ];
        Environment::new(3, 3, cells, 0)
    }

    #[test]
    fn step_reaches_goal() {
        let env = tiny_env();
        // State 8 is the goal cell; stepping onto it from state 7 (bottom-mid)
        // must return reward +100 and done = true.
        let result = env.step(7, Action::Right);
        assert_eq!(result.next_state, 8);
        assert!((result.reward - 100.0).abs() < f64::EPSILON);
        assert!(result.done);
    }

    #[test]
    fn step_hits_obstacle() {
        let env = tiny_env();
        // Obstacle is at state 4.  Approach from state 3 (middle-left).
        let result = env.step(3, Action::Right);
        assert_eq!(result.next_state, 4);
        assert!((result.reward - (-50.0)).abs() < f64::EPSILON);
        assert!(result.done);
    }

    #[test]
    fn step_blocked_by_top_edge() {
        let env = tiny_env();
        // Moving up from row 0 must keep the robot in place.
        let result = env.step(0, Action::Up);
        assert_eq!(result.next_state, 0);
        assert!(!result.done);
    }

    #[test]
    fn step_blocked_by_left_edge() {
        let env = tiny_env();
        let result = env.step(0, Action::Left);
        assert_eq!(result.next_state, 0);
        assert!(!result.done);
    }

    #[test]
    fn step_blocked_by_right_edge() {
        let env = tiny_env();
        // State 2 is the top-right corner.
        let result = env.step(2, Action::Right);
        assert_eq!(result.next_state, 2);
        assert!(!result.done);
    }

    #[test]
    fn step_blocked_by_bottom_edge() {
        let env = tiny_env();
        // State 6 is bottom-left.  Down from there stays put, but state 8
        // is Goal so we approach from state 6 going down: next would be
        // out of bounds (row 3).  Use state 6 going down.
        // Actually row 2 is the last row, so going Down from row 2 stays.
        let result = env.step(6, Action::Down);
        assert_eq!(result.next_state, 6);
    }

    #[test]
    fn step_blocked_by_wall() {
        let env = walled_env();
        // State 0 is top-left; wall is at state 1 (top-middle).
        // Moving right must keep the robot at state 0.
        let result = env.step(0, Action::Right);
        assert_eq!(result.next_state, 0);
        // Small step penalty because the robot didn't actually move.
        assert!((result.reward - (-1.0)).abs() < f64::EPSILON);
        assert!(!result.done);
    }

    #[test]
    fn step_normal_move() {
        let env = tiny_env();
        // State 0 → move right → state 1.
        let result = env.step(0, Action::Right);
        assert_eq!(result.next_state, 1);
        assert!((result.reward - (-1.0)).abs() < f64::EPSILON);
        assert!(!result.done);
    }

    #[test]
    fn to_xy_and_back() {
        let env = tiny_env();
        for s in 0..9 {
            let (x, y) = env.to_xy(s);
            assert_eq!(env.to_state(x, y), s);
        }
    }
}
