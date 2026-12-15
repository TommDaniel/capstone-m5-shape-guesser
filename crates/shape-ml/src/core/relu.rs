//! Ativação ReLU: `relu(x) = max(0, x)`.

use super::matrix::Matrix;

/// ReLU com cache da máscara de ativação para o backward.
#[derive(Debug, Clone, Default)]
pub struct Relu {
    /// `true` onde a entrada foi > 0 (derivada 1); `false` caso contrário (derivada 0).
    mask: Vec<bool>,
}

impl Relu {
    pub fn new() -> Self {
        Relu::default()
    }

    /// Forward de inferência (sem cache).
    pub fn forward(x: &Matrix) -> Matrix {
        let mut y = x.clone();
        y.data.iter_mut().for_each(|v| *v = v.max(0.0));
        y
    }

    /// Forward de treino: guarda onde a entrada era positiva.
    pub fn forward_train(&mut self, x: &Matrix) -> Matrix {
        self.mask = x.data.iter().map(|&v| v > 0.0).collect();
        Relu::forward(x)
    }

    /// Backward: `dX = dY ⊙ 1[x > 0]` — o gradiente só passa por onde o neurônio estava ativo.
    pub fn backward(&self, dy: &Matrix) -> Matrix {
        assert_eq!(dy.data.len(), self.mask.len(), "backward sem forward");
        let mut dx = dy.clone();
        for (d, &m) in dx.data.iter_mut().zip(&self.mask) {
            if !m {
                *d = 0.0;
            }
        }
        dx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradcheck::numeric_grad;

    #[test]
    fn forward_and_gradient_check() {
        // Valores longe de 0 (onde a ReLU não é diferenciável).
        let x = Matrix::from_vec(2, 3, vec![-1.0, 0.5, 2.0, 0.3, -0.4, -2.0]);
        assert_eq!(Relu::forward(&x).data, vec![0.0, 0.5, 2.0, 0.3, 0.0, 0.0]);
        let r = [0.3, -1.2, 0.7, 2.0, 0.1, -0.5];
        let mut relu = Relu::new();
        relu.forward_train(&x);
        let dx = relu.backward(&Matrix::from_vec(2, 3, r.to_vec()));
        let num = numeric_grad(&x.data, |xd| {
            Relu::forward(&Matrix::from_vec(2, 3, xd.to_vec()))
                .data
                .iter()
                .zip(&r)
                .map(|(a, b)| a * b)
                .sum()
        });
        for (a, n) in dx.data.iter().zip(&num) {
            assert!((a - n).abs() < 1e-3, "{a} vs {n}");
        }
    }

    #[test]
    #[should_panic(expected = "backward sem forward")]
    fn backward_needs_forward() {
        Relu::new().backward(&Matrix::zeros(1, 2));
    }
}
