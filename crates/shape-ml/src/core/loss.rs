//! Entropia cruzada com softmax (combinadas).

use super::matrix::Matrix;
use super::softmax::softmax;

/// Calcula a perda média de entropia cruzada do batch e o gradiente em relação aos **logits**.
///
/// `L = −(1/B) Σ_b ln p[b, y_b]`, com `p = softmax(logits)`.
///
/// Combinar softmax + entropia cruzada dá um gradiente lindo e estável:
/// `∂L/∂z[b,k] = (p[b,k] − 1[k = y_b]) / B`. Não precisamos derivar o softmax isolado
/// (que teria uma Jacobiana inteira) — e evitamos dividir por probabilidades minúsculas.
/// O `ln` usa `ln(max(p, 1e-12))` para nunca virar `−inf`.
pub fn softmax_cross_entropy(logits: &Matrix, targets: &[usize]) -> (f32, Matrix) {
    assert_eq!(logits.rows, targets.len(), "um alvo por linha");
    let batch = logits.rows as f32;
    let mut grad = Matrix::zeros(logits.rows, logits.cols);
    let mut loss = 0.0f64;
    for (b, &t) in targets.iter().enumerate() {
        assert!(t < logits.cols, "classe alvo fora do intervalo");
        let p = softmax(logits.row(b));
        loss -= (p[t].max(1e-12) as f64).ln();
        for (k, &pk) in p.iter().enumerate() {
            let indicator = if k == t { 1.0 } else { 0.0 };
            grad.set(b, k, (pk - indicator) / batch);
        }
    }
    ((loss / batch as f64) as f32, grad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradcheck::numeric_grad;

    #[test]
    fn uniform_logits_give_ln3() {
        let (l, _) = softmax_cross_entropy(&Matrix::zeros(4, 3), &[0, 1, 2, 0]);
        assert!((l - 3f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn gradient_check() {
        let logits = Matrix::from_vec(2, 3, vec![0.2, -1.0, 1.5, 3.0, 0.1, -0.3]);
        let targets = [2, 1];
        let (_, g) = softmax_cross_entropy(&logits, &targets);
        let num = numeric_grad(&logits.data, |d| {
            softmax_cross_entropy(&Matrix::from_vec(2, 3, d.to_vec()), &targets).0
        });
        for (a, n) in g.data.iter().zip(&num) {
            assert!((a - n).abs() < 1e-3, "{a} vs {n}");
        }
    }

    #[test]
    fn extreme_logits_stay_finite() {
        let (l, g) = softmax_cross_entropy(&Matrix::from_vec(1, 2, vec![1e4, -1e4]), &[1]);
        assert!(l.is_finite() && l > 20.0);
        assert!(g.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[should_panic(expected = "fora do intervalo")]
    fn bad_target() {
        softmax_cross_entropy(&Matrix::zeros(1, 3), &[3]);
    }
}
