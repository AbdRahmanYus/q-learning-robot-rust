use crate::environment::Action;
use rand::Rng;

/// Q-learning agent.
///
/// The Q-table is a flat `Vec<f64>` with `num_states * 4` entries.
/// Entry for state `s` and action `a` lives at index `s * 4 + a.index()`.
pub struct Agent {
    q_table: Vec<f64>,
    #[allow(dead_code)]
    num_states: usize,

    // Hyperparameters
    pub alpha: f64,   // learning rate
    pub gamma: f64,   // discount factor
    pub epsilon: f64, // current exploration probability
    pub epsilon_min: f64,
    pub epsilon_decay: f64, // multiplicative decay applied each episode
}

impl Agent {
    pub fn new(
        num_states: usize,
        alpha: f64,
        gamma: f64,
        epsilon: f64,
        epsilon_min: f64,
        epsilon_decay: f64,
    ) -> Self {
        Agent {
            q_table: vec![0.0; num_states * 4],
            num_states,
            alpha,
            gamma,
            epsilon,
            epsilon_min,
            epsilon_decay,
        }
    }

    // --- Q-table access ---------------------------------------------------

    fn q_index(&self, state: usize, action: Action) -> usize {
        state * 4 + action.index()
    }

    pub fn q_value(&self, state: usize, action: Action) -> f64 {
        self.q_table[self.q_index(state, action)]
    }

    fn q_value_mut(&mut self, state: usize, action: Action) -> &mut f64 {
        let idx = self.q_index(state, action);
        &mut self.q_table[idx]
    }

    /// Maximum Q-value across all actions for a given state.
    pub fn max_q(&self, state: usize) -> f64 {
        Action::ALL
            .iter()
            .map(|&a| self.q_value(state, a))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Action with the highest Q-value for a given state.
    /// Ties are broken by the natural ordering of `Action::ALL`.
    pub fn greedy_action(&self, state: usize) -> Action {
        Action::ALL
            .iter()
            .copied()
            .max_by(|&a, &b| {
                self.q_value(state, a)
                    .partial_cmp(&self.q_value(state, b))
                    .expect("Q-values must not be NaN")
            })
            .expect("Action::ALL is never empty")
    }

    // --- Policy -----------------------------------------------------------

    /// Epsilon-greedy action selection.
    /// With probability `epsilon` a random action is chosen;
    /// otherwise the greedy action is chosen.
    pub fn select_action<R: Rng>(&self, state: usize, rng: &mut R) -> Action {
        if rng.gen::<f64>() < self.epsilon {
            Action::ALL[rng.gen_range(0..4)]
        } else {
            self.greedy_action(state)
        }
    }

    // --- Learning ---------------------------------------------------------

    /// Apply the Q-learning update rule for one transition.
    ///
    /// Q(s, a) ← Q(s, a) + α · (r + γ · max_a' Q(s', a') − Q(s, a))
    ///
    /// When the episode is done there is no next state to bootstrap from,
    /// so the target is just `r` (i.e. max Q(s', ·) = 0).
    pub fn update(
        &mut self,
        state: usize,
        action: Action,
        reward: f64,
        next_state: usize,
        done: bool,
    ) {
        let future = if done { 0.0 } else { self.max_q(next_state) };
        let target = reward + self.gamma * future;
        let current = self.q_value(state, action);
        let delta = self.alpha * (target - current);
        *self.q_value_mut(state, action) += delta;
    }

    /// Decay epsilon at the end of each episode.
    pub fn decay_epsilon(&mut self) {
        self.epsilon = (self.epsilon * self.epsilon_decay).max(self.epsilon_min);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q_index_is_correct() {
        let agent = Agent::new(4, 0.1, 0.9, 1.0, 0.05, 0.995);
        // State 2, action Down (index 1) → 2*4 + 1 = 9
        assert_eq!(agent.q_index(2, Action::Down), 9);
    }

    #[test]
    fn update_increases_q_for_positive_reward() {
        let mut agent = Agent::new(10, 0.5, 0.9, 0.0, 0.0, 1.0);
        let before = agent.q_value(0, Action::Right);
        agent.update(0, Action::Right, 100.0, 1, true);
        let after = agent.q_value(0, Action::Right);
        assert!(
            after > before,
            "Q-value should increase after positive reward"
        );
    }

    #[test]
    fn update_decreases_q_for_negative_reward() {
        let mut agent = Agent::new(10, 0.5, 0.9, 0.0, 0.0, 1.0);
        let before = agent.q_value(0, Action::Left);
        agent.update(0, Action::Left, -50.0, 0, true);
        let after = agent.q_value(0, Action::Left);
        assert!(
            after < before,
            "Q-value should decrease after negative reward"
        );
    }

    #[test]
    fn greedy_action_picks_highest_q() {
        let mut agent = Agent::new(10, 0.1, 0.9, 0.0, 0.0, 1.0);
        // Manually set Q(state=0, Down) to be highest.
        *agent.q_value_mut(0, Action::Down) = 5.0;
        assert_eq!(agent.greedy_action(0), Action::Down);
    }

    #[test]
    fn epsilon_decays_toward_min() {
        let mut agent = Agent::new(10, 0.1, 0.9, 1.0, 0.05, 0.9);
        for _ in 0..1000 {
            agent.decay_epsilon();
        }
        assert!((agent.epsilon - 0.05).abs() < 1e-9);
    }

    #[test]
    fn done_step_ignores_next_state() {
        // When done=true the update must use target = reward only.
        // With alpha=1.0 the new Q-value should equal the reward exactly
        // (starting from 0.0).
        let mut agent = Agent::new(10, 1.0, 0.9, 0.0, 0.0, 1.0);
        agent.update(0, Action::Up, 42.0, 999, true);
        let q = agent.q_value(0, Action::Up);
        assert!((q - 42.0).abs() < f64::EPSILON);
    }
}
