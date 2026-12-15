//! SGD com momento (heavy ball, Polyak 1964) — usado como **ablação** do Adam.
//!
//! ```text
//! v ← μ·v + g
//! w ← w − lr·v − lr·λ·w        (weight decay desacoplado, igual ao do Adam)
//! ```
//!
//! Diferente do Adam, o passo não é normalizado por parâmetro: todos os pesos usam a
//! mesma taxa de aprendizado, então o `lr` precisa ser bem maior (tipicamente 1e-2..1e-1).

/// Hiperparâmetros do SGD com momento.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdConfig {
    pub learning_rate: f32,
    pub momentum: f32,
    pub weight_decay: f32,
}

impl Default for SgdConfig {
    fn default() -> Self {
        SgdConfig {
            learning_rate: 0.01,
            momentum: 0.9,
            weight_decay: 0.0,
        }
    }
}

/// Estado (velocidade) do SGD para um vetor de parâmetros.
#[derive(Debug, Clone)]
pub struct SgdState {
    velocity: Vec<f32>,
}

impl SgdState {
    pub fn new(size: usize) -> Self {
        SgdState {
            velocity: vec![0.0; size],
        }
    }

    /// Um passo. `apply_decay = false` para os biases.
    pub fn step(&mut self, params: &mut [f32], grads: &[f32], cfg: &SgdConfig, apply_decay: bool) {
        assert_eq!(params.len(), self.velocity.len());
        assert_eq!(grads.len(), self.velocity.len());
        let decay = if apply_decay {
            cfg.learning_rate * cfg.weight_decay
        } else {
            0.0
        };
        for ((w, v), &g) in params.iter_mut().zip(self.velocity.iter_mut()).zip(grads) {
            *v = cfg.momentum * *v + g;
            *w -= cfg.learning_rate * *v + decay * *w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_matches_hand_computation() {
        let cfg = SgdConfig {
            learning_rate: 0.1,
            momentum: 0.9,
            weight_decay: 0.5,
        };
        let mut st = SgdState::new(2);
        let mut w = [1.0f32, -2.0];
        // passo 1: v = g; w ← w − 0.1·g − 0.05·w
        st.step(&mut w, &[2.0, 1.0], &cfg, true);
        assert!((w[0] - (1.0 - 0.2 - 0.05)).abs() < 1e-6);
        assert!((w[1] - (-2.0 - 0.1 + 0.1)).abs() < 1e-6);
        // passo 2 (sem decay): v = 0.9·2 + 1 = 2.8 ⇒ w0 ← 0.75 − 0.28
        st.step(&mut w, &[1.0, 0.0], &cfg, false);
        assert!((w[0] - (0.75 - 0.28)).abs() < 1e-6, "{}", w[0]);
        assert!((w[1] - (-2.0 - 0.09)).abs() < 1e-6, "{}", w[1]);
    }

    #[test]
    fn converges_on_quadratic() {
        let cfg = SgdConfig::default();
        let mut w = [0.0f32];
        let mut st = SgdState::new(1);
        for _ in 0..500 {
            let g = [2.0 * (w[0] - 3.0)];
            st.step(&mut w, &g, &cfg, true);
        }
        assert!((w[0] - 3.0).abs() < 1e-3, "w = {}", w[0]);
    }
}
