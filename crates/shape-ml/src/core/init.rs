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

/// Inicialização **Xavier/Glorot** normal: `w ~ N(0, 2 / (fan_in + fan_out))`.
///
/// Pensada para ativações simétricas (tanh); com ReLU ela encolhe as ativações a cada
/// camada. Existe aqui só para a **ablação** (mostrar por que usamos He).
pub fn xavier_normal(rng: &mut Rng, fan_in: usize, fan_out: usize, count: usize) -> Vec<f32> {
    let std = (2.0 / (fan_in + fan_out) as f32).sqrt();
    (0..count).map(|_| rng.normal() * std).collect()
}

/// Esquema de inicialização dos pesos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Init {
    #[default]
    He,
    Xavier,
}

impl Init {
    pub fn as_str(self) -> &'static str {
        match self {
            Init::He => "he_normal",
            Init::Xavier => "xavier_normal",
        }
    }

    /// Pesos de uma camada `[fan_in, fan_out]`.
    pub fn weights(self, rng: &mut Rng, fan_in: usize, fan_out: usize) -> Vec<f32> {
        match self {
            Init::He => he_normal(rng, fan_in, fan_in * fan_out),
            Init::Xavier => xavier_normal(rng, fan_in, fan_out, fan_in * fan_out),
        }
    }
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

    #[test]
    fn xavier_variance_and_names() {
        let mut rng = Rng::new(5);
        let w = Init::Xavier.weights(&mut rng, 30, 70);
        assert_eq!(w.len(), 2100);
        let var = w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32;
        assert!((var - 0.02).abs() < 0.003, "var {var}");
        assert_eq!(Init::default(), Init::He);
        assert_eq!(Init::He.as_str(), "he_normal");
        assert_eq!(Init::Xavier.as_str(), "xavier_normal");
        // He via enum == função direta.
        assert_eq!(
            Init::He.weights(&mut Rng::new(1), 4, 3),
            he_normal(&mut Rng::new(1), 4, 12)
        );
    }
}
