//! Otimizador Adam (com weight decay desacoplado, estilo AdamW).

/// Hiperparâmetros do Adam.
#[derive(Debug, Clone, Copy)]
pub struct AdamConfig {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    /// Weight decay (L2 desacoplado): `w ← w − lr·λ·w` a cada passo. 0 desliga.
    pub weight_decay: f32,
}

impl Default for AdamConfig {
    fn default() -> Self {
        AdamConfig {
            learning_rate: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
        }
    }
}

/// Estado do Adam para **um** vetor de parâmetros: médias móveis do gradiente (`m`,
/// 1º momento) e do gradiente ao quadrado (`v`, 2º momento).
#[derive(Debug, Clone)]
pub struct AdamState {
    m: Vec<f32>,
    v: Vec<f32>,
    t: u32,
}

impl AdamState {
    pub fn new(size: usize) -> Self {
        AdamState {
            m: vec![0.0; size],
            v: vec![0.0; size],
            t: 0,
        }
    }

    /// Um passo de atualização:
    ///
    /// ```text
    /// m ← β1·m + (1−β1)·g          v ← β2·v + (1−β2)·g²
    /// m̂ = m / (1−β1^t)             v̂ = v / (1−β2^t)        (correção de viés)
    /// w ← w − lr · m̂ / (√v̂ + ε) − lr·λ·w
    /// ```
    ///
    /// `apply_decay` permite não aplicar weight decay nos biases (prática comum).
    pub fn step(&mut self, params: &mut [f32], grads: &[f32], cfg: &AdamConfig, apply_decay: bool) {
        assert_eq!(params.len(), self.m.len());
        assert_eq!(grads.len(), self.m.len());
        self.t += 1;
        let bc1 = 1.0 - cfg.beta1.powi(self.t as i32);
        let bc2 = 1.0 - cfg.beta2.powi(self.t as i32);
        let decay = if apply_decay {
            cfg.learning_rate * cfg.weight_decay
        } else {
            0.0
        };
        for i in 0..params.len() {
            let g = grads[i];
            self.m[i] = cfg.beta1 * self.m[i] + (1.0 - cfg.beta1) * g;
            self.v[i] = cfg.beta2 * self.v[i] + (1.0 - cfg.beta2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -= cfg.learning_rate * m_hat / (v_hat.sqrt() + cfg.epsilon) + decay * params[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimiza f(w) = (w − 3)², gradiente 2(w − 3).
    #[test]
    fn converges_on_quadratic() {
        let cfg = AdamConfig {
            learning_rate: 0.1,
            ..AdamConfig::default()
        };
        let mut w = [0.0f32];
        let mut st = AdamState::new(1);
        for _ in 0..500 {
            let g = [2.0 * (w[0] - 3.0)];
            st.step(&mut w, &g, &cfg, true);
        }
        assert!((w[0] - 3.0).abs() < 1e-2, "w = {}", w[0]);
    }

    #[test]
    fn first_step_magnitude_is_lr_and_decay_shrinks() {
        let cfg = AdamConfig {
            learning_rate: 0.01,
            weight_decay: 0.5,
            ..AdamConfig::default()
        };
        let mut w = [1.0f32];
        AdamState::new(1).step(&mut w, &[123.0], &cfg, false);
        assert!((w[0] - 0.99).abs() < 1e-5);
        let mut w2 = [1.0f32];
        AdamState::new(1).step(&mut w2, &[0.0], &cfg, true);
        assert!((w2[0] - (1.0 - 0.005)).abs() < 1e-5);
    }
}
