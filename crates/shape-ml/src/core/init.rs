//! Inicialização de pesos.

use crate::utils::rng::Rng;

/// Inicialização **He** (Kaiming): `w ~ N(0, 2 / fan_in)`.
///
/// Com ReLU, metade dos neurônios "desliga" em média; multiplicar a variância por 2
/// mantém a escala das ativações estável camada após camada (nem explode, nem some).
pub fn he_normal(rng: &mut Rng, fan_in: usize, count: usize) -> Vec<f32> {
    let std = (2.0 / fan_in as f32).sqrt();
    (0..count).map(|_| rng.normal() * std).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn he_variance() {
        let mut rng = Rng::new(5);
        let w = he_normal(&mut rng, 50, 20_000);
        let var = w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32;
        assert!((var - 2.0 / 50.0).abs() < 0.004, "var {var}");
    }
}
