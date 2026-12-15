//! Dropout invertido (Srivastava et al., 2014).
//!
//! No **treino**, cada unidade é zerada com probabilidade `p` e as que sobram são
//! multiplicadas por `1/(1−p)`. Assim o valor esperado de cada ativação não muda
//! (`E[m·x/(1−p)] = x`) e, na **inferência**, a camada é simplesmente a identidade —
//! por isso o dropout não precisa ser gravado no `model.json`.
//!
//! Efeito: impede que neurônios "co-adaptem" (dependam sempre dos mesmos vizinhos);
//! é como treinar um ensemble de sub-redes que compartilham pesos.
//!
//! A máscara vem do PRNG com seed ⇒ o treino continua determinístico.

use super::matrix::Matrix;
use crate::utils::rng::Rng;

/// Camada de dropout com a máscara (já escalada) guardada para o backward.
#[derive(Debug, Clone, Default)]
pub struct Dropout {
    /// `0` (unidade descartada) ou `1/(1−p)` (mantida). Vazia = identidade.
    mask: Vec<f32>,
}

impl Dropout {
    pub fn new() -> Self {
        Dropout::default()
    }

    /// Inferência: identidade (o escalonamento já foi feito no treino).
    pub fn forward(x: &Matrix) -> Matrix {
        x.clone()
    }

    /// Treino: sorteia uma máscara nova com o `rng` e aplica.
    /// Com `p == 0` não consome o PRNG (o treino sem dropout fica idêntico ao antigo).
    pub fn forward_train(&mut self, x: &Matrix, p: f32, rng: &mut Rng) -> Matrix {
        assert!((0.0..1.0).contains(&p), "dropout p deve estar em [0, 1)");
        if p == 0.0 {
            self.mask.clear();
            return x.clone();
        }
        let keep = 1.0 / (1.0 - p);
        self.mask = (0..x.data.len())
            .map(|_| if rng.chance(p) { 0.0 } else { keep })
            .collect();
        self.forward_with_mask(x)
    }

    /// Aplica a máscara atual (usado pelo `forward_train` e pelos testes com máscara fixa).
    pub fn forward_with_mask(&self, x: &Matrix) -> Matrix {
        if self.mask.is_empty() {
            return x.clone();
        }
        assert_eq!(x.data.len(), self.mask.len(), "máscara com tamanho errado");
        let mut y = x.clone();
        y.data.iter_mut().zip(&self.mask).for_each(|(v, m)| *v *= m);
        y
    }

    /// Fixa uma máscara (testes / checagem de gradiente).
    pub fn set_mask(&mut self, mask: Vec<f32>) {
        self.mask = mask;
    }

    pub fn mask(&self) -> &[f32] {
        &self.mask
    }

    /// Backward: `dX = dY ⊙ máscara` — o gradiente só passa pelas unidades mantidas
    /// (com o mesmo fator `1/(1−p)`).
    pub fn backward(&self, dy: &Matrix) -> Matrix {
        self.forward_with_mask(dy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gradcheck::numeric_grad;

    #[test]
    fn inference_is_identity() {
        let x = Matrix::from_vec(2, 3, vec![1.0, -2.0, 3.0, 0.5, 0.0, 7.0]);
        assert_eq!(Dropout::forward(&x).data, x.data);
        // p = 0 no treino também é identidade e não consome o PRNG.
        let mut rng = Rng::new(1);
        let mut d = Dropout::new();
        assert_eq!(d.forward_train(&x, 0.0, &mut rng).data, x.data);
        assert!(d.mask().is_empty());
        assert_eq!(rng.next_u32(), Rng::new(1).next_u32());
        assert_eq!(d.backward(&x).data, x.data);
    }

    #[test]
    fn mask_drops_about_p_and_scales() {
        let p = 0.3;
        let x = Matrix::from_vec(100, 200, vec![1.0; 20_000]);
        let mut d = Dropout::new();
        let y = d.forward_train(&x, p, &mut Rng::new(7));
        let zeros = y.data.iter().filter(|&&v| v == 0.0).count() as f32 / 20_000.0;
        assert!((zeros - p).abs() < 0.015, "fração zerada {zeros}");
        let keep = 1.0 / (1.0 - p);
        assert!(y.data.iter().all(|&v| v == 0.0 || (v - keep).abs() < 1e-6));
        // Valor esperado preservado: média ≈ 1.
        let mean = y.data.iter().sum::<f32>() / 20_000.0;
        assert!((mean - 1.0).abs() < 0.03, "média {mean}");
        // Determinismo: mesma seed ⇒ mesma máscara.
        let mut d2 = Dropout::new();
        d2.forward_train(&x, p, &mut Rng::new(7));
        assert_eq!(d.mask(), d2.mask());
    }

    /// L = Σ dropout(x) ⊙ R com máscara fixa ⇒ gradiente só nas unidades mantidas.
    #[test]
    fn gradient_flows_only_through_kept_units() {
        let x = Matrix::from_vec(2, 3, vec![0.4, -1.0, 2.0, 0.3, 1.5, -0.7]);
        let r = [0.3, -1.2, 0.7, 2.0, 0.1, -0.5];
        let mut d = Dropout::new();
        d.set_mask(vec![2.0, 0.0, 2.0, 0.0, 2.0, 2.0]); // p = 0.5
        let dx = d.backward(&Matrix::from_vec(2, 3, r.to_vec()));
        let num = numeric_grad(&x.data, |xd| {
            d.forward_with_mask(&Matrix::from_vec(2, 3, xd.to_vec()))
                .data
                .iter()
                .zip(&r)
                .map(|(a, b)| a * b)
                .sum()
        });
        for ((a, n), m) in dx.data.iter().zip(&num).zip(d.mask()) {
            assert!((a - n).abs() < 1e-3, "{a} vs {n}");
            if *m == 0.0 {
                assert_eq!(*a, 0.0);
            }
        }
    }

    #[test]
    #[should_panic(expected = "dropout p")]
    fn rejects_p_one() {
        Dropout::new().forward_train(&Matrix::zeros(1, 1), 1.0, &mut Rng::new(0));
    }

    #[test]
    #[should_panic(expected = "máscara com tamanho errado")]
    fn rejects_wrong_mask() {
        let mut d = Dropout::new();
        d.set_mask(vec![1.0]);
        d.forward_with_mask(&Matrix::zeros(1, 2));
    }
}
