//! Diferenças finitas centrais para verificar gradientes escritos à mão (só em testes).

/// `∂f/∂p_k ≈ (f(p + h·e_k) − f(p − h·e_k)) / 2h`, calculado em f64 para reduzir ruído.
pub fn numeric_grad(params: &[f32], f: impl Fn(&[f32]) -> f32) -> Vec<f32> {
    let h = 1e-2f32;
    (0..params.len())
        .map(|k| {
            let mut p = params.to_vec();
            p[k] = params[k] + h;
            let plus = f(&p) as f64;
            p[k] = params[k] - h;
            let minus = f(&p) as f64;
            ((plus - minus) / (2.0 * h as f64)) as f32
        })
        .collect()
}
