//! Aumento de dados *on-the-fly* (a cada época, no treino).
//!
//! Em vez de mostrar sempre a mesma imagem de cada amostra, a cada época aplicamos nos
//! **traços** (antes de rasterizar, com o mesmo `preprocess::rasterize`):
//! - uma transformação afim pequena (rotação ±`rotate_deg`, escala x/y independente,
//!   cisalhamento) — simula variações de traço/câmera;
//! - com probabilidade `truncate_prob`, um **novo truncamento** do desenho (mantém uma
//!   fração `f` do traço, sem deixar a completion efetiva cair abaixo de `min_completion`).
//!
//! O efeito é parecido com ter um dataset várias vezes maior, sem custo de disco.

use super::geometry::generator::Sample;
use super::geometry::truncate_strokes;
use crate::utils::rng::Rng;
use crate::{Point, Stroke};

/// Parâmetros do aumento de dados.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AugmentConfig {
    /// Probabilidade de aumentar uma amostra numa época (senão usa a original).
    pub prob: f32,
    pub rotate_deg: f32,
    pub scale_jitter: f32,
    pub shear: f32,
    pub truncate_prob: f32,
    pub min_completion: f32,
}

impl Default for AugmentConfig {
    fn default() -> Self {
        AugmentConfig {
            prob: 0.8,
            rotate_deg: 10.0,
            scale_jitter: 0.12,
            shear: 0.12,
            truncate_prob: 0.35,
            min_completion: 0.2,
        }
    }
}

/// Devolve uma versão aumentada dos traços da amostra.
pub fn augment(sample: &Sample, rng: &mut Rng, cfg: &AugmentConfig) -> Vec<Stroke> {
    let mut strokes = sample.strokes.clone();
    if rng.chance(cfg.truncate_prob) {
        // f mínimo tal que completion · f ≥ min_completion.
        let lo = (cfg.min_completion / sample.completion.max(1e-3)).clamp(0.0, 1.0);
        let f = rng.range(lo, 1.0);
        let cut = truncate_strokes(&strokes, f);
        if crate::preprocess::point_count(&cut) >= crate::preprocess::MIN_POINTS {
            strokes = cut;
        }
    }
    let angle = rng.range(-cfg.rotate_deg, cfg.rotate_deg).to_radians();
    let (sin, cos) = angle.sin_cos();
    let sx = 1.0 + rng.range(-cfg.scale_jitter, cfg.scale_jitter);
    let sy = 1.0 + rng.range(-cfg.scale_jitter, cfg.scale_jitter);
    let sh = rng.range(-cfg.shear, cfg.shear);
    // A rasterização é invariante a translação/escala global, então giramos em torno da origem.
    for p in strokes.iter_mut().flatten() {
        let (x, y) = (p.x * sx + sh * p.y, p.y * sy);
        *p = Point {
            x: x * cos - y * sin,
            y: x * sin + y * cos,
        };
    }
    strokes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;
    use crate::data::geometry::generator::{GeneratorParams, generate_sample};
    use crate::preprocess::point_count;

    #[test]
    fn augment_is_deterministic_and_reasonable() {
        let s = generate_sample(Shape::Square, &mut Rng::new(2), &GeneratorParams::default(), Some(1.0));
        let cfg = AugmentConfig {
            truncate_prob: 1.0,
            ..AugmentConfig::default()
        };
        let a = augment(&s, &mut Rng::new(1), &cfg);
        let b = augment(&s, &mut Rng::new(1), &cfg);
        assert_eq!(a, b);
        assert_ne!(a, s.strokes);
        assert!(point_count(&a) >= crate::preprocess::MIN_POINTS);
        assert!(point_count(&a) <= point_count(&s.strokes));
        // Sem truncamento e sem transformação ⇒ idêntico.
        let id = AugmentConfig {
            prob: 1.0,
            rotate_deg: 0.0,
            scale_jitter: 0.0,
            shear: 0.0,
            truncate_prob: 0.0,
            min_completion: 0.2,
        };
        assert_eq!(augment(&s, &mut Rng::new(3), &id), s.strokes);
    }
}
