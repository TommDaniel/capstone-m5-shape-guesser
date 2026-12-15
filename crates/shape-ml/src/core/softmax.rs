//! Softmax numericamente estável.

/// `softmax(z)_k = exp(z_k − max z) / Σ_j exp(z_j − max z)`.
///
/// Subtrair o máximo não muda o resultado (o fator `exp(−max)` cancela no numerador e
/// denominador), mas evita `exp` de números grandes → overflow para `inf`.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&z| (z - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_to_one_and_is_stable() {
        let p = softmax(&[1.0, 2.0, 3.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[2] > p[1] && p[1] > p[0]);
        let big = softmax(&[1000.0, 1000.0, -1000.0]);
        assert!((big[0] - 0.5).abs() < 1e-6 && big[2] == 0.0);
        assert!(big.iter().all(|v| v.is_finite()));
    }
}
