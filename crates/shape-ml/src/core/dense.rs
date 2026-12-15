//! Camada densa (totalmente conectada): `Y = X·W + b`.

use super::init::Init;
use super::matrix::Matrix;
use crate::utils::rng::Rng;

/// Camada densa com pesos `W` de forma `[input, output]` e bias `b` de tamanho `output`.
#[derive(Debug, Clone)]
pub struct Dense {
    pub input: usize,
    pub output: usize,
    /// Pesos, row-major `[input, output]`: `weights[i * output + o]`.
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
    /// Gradientes acumulados pelo backward (mesma forma dos parâmetros).
    pub grad_weights: Vec<f32>,
    pub grad_biases: Vec<f32>,
    /// Entrada guardada no forward — o backward precisa dela para calcular ∂L/∂W.
    cached_input: Option<Matrix>,
}

impl Dense {
    /// Nova camada com inicialização He e bias zero.
    pub fn new(input: usize, output: usize, rng: &mut Rng) -> Self {
        Dense::with_init(input, output, rng, Init::He)
    }

    /// Nova camada com o esquema de inicialização escolhido e bias zero.
    pub fn with_init(input: usize, output: usize, rng: &mut Rng, init: Init) -> Self {
        let weights = init.weights(rng, input, output);
        Dense::from_params(input, output, weights, vec![0.0; output])
    }

    /// Constrói a partir de parâmetros existentes (ex.: carregados de JSON).
    pub fn from_params(input: usize, output: usize, weights: Vec<f32>, biases: Vec<f32>) -> Self {
        assert_eq!(weights.len(), input * output);
        assert_eq!(biases.len(), output);
        Dense {
            input,
            output,
            weights,
            biases,
            grad_weights: vec![0.0; input * output],
            grad_biases: vec![0.0; output],
            cached_input: None,
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.weights.len() + self.biases.len()
    }

    /// Forward sem guardar cache (inferência).
    ///
    /// `Y[b, o] = Σ_i X[b, i] · W[i, o] + bias[o]`.
    /// Os laços estão na ordem b → i → o para percorrer `W` de forma contígua
    /// (amigável ao cache e à vetorização automática); entradas zero são puladas,
    /// o que acelera bastante porque a imagem 28×28 é quase toda branca (0).
    pub fn forward(&self, x: &Matrix) -> Matrix {
        assert_eq!(x.cols, self.input, "entrada com número de colunas errado");
        let mut y = Matrix::zeros(x.rows, self.output);
        for b in 0..x.rows {
            let out = &mut y.data[b * self.output..(b + 1) * self.output];
            out.copy_from_slice(&self.biases);
            for (i, &xi) in x.row(b).iter().enumerate() {
                if xi == 0.0 {
                    continue;
                }
                let w_row = &self.weights[i * self.output..(i + 1) * self.output];
                for (o, w) in out.iter_mut().zip(w_row) {
                    *o += xi * w;
                }
            }
        }
        y
    }

    /// Forward de treino: igual ao anterior, mas guarda a entrada para o backward.
    pub fn forward_train(&mut self, x: &Matrix) -> Matrix {
        let y = self.forward(x);
        self.cached_input = Some(x.clone());
        y
    }

    /// Zera os gradientes acumulados.
    pub fn zero_grad(&mut self) {
        self.grad_weights.iter_mut().for_each(|g| *g = 0.0);
        self.grad_biases.iter_mut().for_each(|g| *g = 0.0);
    }

    /// Backward (regra da cadeia), dado `dY = ∂L/∂Y` de forma `[batch, output]`:
    ///
    /// - `∂L/∂W[i,o] += Σ_b X[b,i] · dY[b,o]`   (Xᵀ·dY)
    /// - `∂L/∂bias[o] += Σ_b dY[b,o]`
    /// - `∂L/∂X[b,i]  = Σ_o dY[b,o] · W[i,o]`   (dY·Wᵀ)
    ///
    /// Se `need_input_grad` for `false` (primeira camada), pulamos `∂L/∂X` e
    /// devolvemos `None` — economiza tempo, ninguém usaria esse gradiente.
    pub fn backward(&mut self, dy: &Matrix, need_input_grad: bool) -> Option<Matrix> {
        let x = self
            .cached_input
            .as_ref()
            .expect("backward chamado antes de forward_train");
        assert_eq!(dy.rows, x.rows);
        assert_eq!(dy.cols, self.output);
        for b in 0..x.rows {
            let dy_row = dy.row(b);
            for (gb, &d) in self.grad_biases.iter_mut().zip(dy_row) {
                *gb += d;
            }
            for (i, &xi) in x.row(b).iter().enumerate() {
                if xi == 0.0 {
                    continue;
                }
                let g_row = &mut self.grad_weights[i * self.output..(i + 1) * self.output];
                for (g, &d) in g_row.iter_mut().zip(dy_row) {
                    *g += xi * d;
                }
            }
        }
        if !need_input_grad {
            return None;
        }
        let mut dx = Matrix::zeros(x.rows, self.input);
        for b in 0..x.rows {
            let dy_row = dy.row(b);
            for i in 0..self.input {
                let w_row = &self.weights[i * self.output..(i + 1) * self.output];
                dx.data[b * self.input + i] = w_row.iter().zip(dy_row).map(|(w, d)| w * d).sum();
            }
        }
        Some(dx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradcheck::numeric_grad;

    fn sample_input() -> Matrix {
        Matrix::from_vec(2, 3, vec![0.5, -1.0, 0.0, 2.0, 0.3, -0.7])
    }

    #[test]
    fn forward_known_values() {
        let d = Dense::from_params(2, 2, vec![1.0, 2.0, 3.0, 4.0], vec![0.5, -0.5]);
        let y = d.forward(&Matrix::from_vec(1, 2, vec![1.0, 1.0]));
        assert_eq!(y.data, vec![4.5, 5.5]);
        assert_eq!(d.parameter_count(), 6);
    }

    /// Checagem numérica do gradiente: L = Σ Y ⊙ R (R fixo aleatório) ⇒ dY = R.
    #[test]
    fn gradient_check() {
        let mut rng = Rng::new(11);
        let mut layer = Dense::new(3, 4, &mut rng);
        layer.biases = vec![0.1, -0.2, 0.3, 0.0];
        let x = sample_input();
        let r: Vec<f32> = (0..8).map(|_| rng.normal()).collect();
        let loss = |l: &Dense, x: &Matrix| -> f32 { l.forward(x).data.iter().zip(&r).map(|(y, r)| y * r).sum() };
        layer.zero_grad();
        layer.forward_train(&x);
        let dx = layer.backward(&Matrix::from_vec(2, 4, r.clone()), true).unwrap();

        // ∂L/∂W
        let num_w = numeric_grad(&layer.weights.clone(), |w| {
            let mut l = layer.clone();
            l.weights = w.to_vec();
            loss(&l, &x)
        });
        for (a, n) in layer.grad_weights.iter().zip(&num_w) {
            assert!((a - n).abs() < 1e-2, "dW {a} vs {n}");
        }
        // ∂L/∂b
        let num_b = numeric_grad(&layer.biases.clone(), |b| {
            let mut l = layer.clone();
            l.biases = b.to_vec();
            loss(&l, &x)
        });
        for (a, n) in layer.grad_biases.iter().zip(&num_b) {
            assert!((a - n).abs() < 1e-2, "db {a} vs {n}");
        }
        // ∂L/∂X
        let num_x = numeric_grad(&x.data, |xd| loss(&layer, &Matrix::from_vec(2, 3, xd.to_vec())));
        for (a, n) in dx.data.iter().zip(&num_x) {
            assert!((a - n).abs() < 1e-2, "dX {a} vs {n}");
        }

        // Sem gradiente de entrada.
        assert!(layer.backward(&Matrix::from_vec(2, 4, r.clone()), false).is_none());
        layer.zero_grad();
        assert!(layer.grad_weights.iter().all(|&g| g == 0.0));
    }

    #[test]
    #[should_panic(expected = "backward chamado antes")]
    fn backward_requires_forward() {
        let mut d = Dense::from_params(1, 1, vec![1.0], vec![0.0]);
        d.backward(&Matrix::zeros(1, 1), true);
    }
}
