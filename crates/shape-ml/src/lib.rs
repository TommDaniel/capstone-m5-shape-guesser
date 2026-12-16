//! # shape-ml
//!
//! Classificador de formas desenhadas à mão (círculo / quadrado / triângulo)
//! implementado **do zero**, sem nenhum framework de ML: álgebra, camadas, backprop,
//! otimizador, gerador de dados, treino e avaliação estão todos aqui, em Rust puro
//! (dependências: apenas `serde`/`serde_json` para ler/gravar JSON).
//!
//! ## Organização (espelha o projeto de referência do curso)
//!
//! | Módulo | Conteúdo |
//! |---|---|
//! | [`core`] | `Matrix`, `Dense`, `Relu`, `softmax`, entropia cruzada, `Adam`, init He |
//! | [`utils`] | PRNG PCG32 + Box-Muller, checksum, data ISO-8601 |
//! | [`preprocess`] | traços → imagem 28×28 (mesmo código no treino e na API) |
//! | [`data`] | gerador sintético de traços (com desenhos parciais) e dataset |
//! | [`model`] | o MLP e o formato `model.json` |
//! | [`segment`] | lousa com várias formas: agrupa traços, descarta ruído, classifica cada forma |
//! | [`training`] | laço de treino, métricas, gráficos SVG |
//! | [`cli`] | `shape-ml generate | train | evaluate | robustness` |
//!
//! ## Contrato público (consumido pela app web em `src/`)
//! - [`Shape`], [`Point`], [`Stroke`], [`Prediction`]
//! - [`preprocess::GRID`], [`preprocess::INPUT_SIZE`], [`preprocess::MIN_POINTS`], [`preprocess::rasterize`]
//! - [`Model::from_json`], [`Model::load`], [`Model::predict`], [`ModelError`]
//! - [`classify`]
//! - [`segment::group_strokes`], [`segment::classify_board`], [`segment::BBox`], [`segment::ShapeGroup`], [`segment::BoardGuess`]

use serde::{Deserialize, Serialize};

pub mod cli;
pub mod core;
pub mod data;
pub mod model;
pub mod preprocess;
pub mod segment;
pub mod training;
pub mod utils;

pub use model::{Model, ModelError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Shape {
    Circle,
    Square,
    Triangle,
}

impl Shape {
    /// Ordem canônica das classes = ordem das saídas do modelo.
    pub const ALL: [Shape; 3] = [Shape::Circle, Shape::Square, Shape::Triangle];

    pub fn as_str(self) -> &'static str {
        match self {
            Shape::Circle => "circle",
            Shape::Square => "square",
            Shape::Triangle => "triangle",
        }
    }

    /// Posição da classe em `Shape::ALL` (= índice da saída da rede).
    pub fn index(self) -> usize {
        match self {
            Shape::Circle => 0,
            Shape::Square => 1,
            Shape::Triangle => 2,
        }
    }
}

/// Ponto em qualquer sistema de coordenadas (ex.: pixels do canvas). O pré-processamento normaliza.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

/// Um traço contínuo (da pinça fechada até a pinça abrir).
pub type Stroke = Vec<Point>;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Prediction {
    pub label: Shape,
    /// Probabilidades na ordem de `Shape::ALL`; somam 1.
    pub probabilities: [f32; 3],
}

impl Prediction {
    pub fn confidence(&self) -> f32 {
        self.probabilities.iter().copied().fold(0.0, f32::max)
    }
}

/// Pipeline completo de inferência: traços → pré-processamento → forward → palpite.
/// Retorna `None` quando há menos de `MIN_POINTS` pontos no total.
pub fn classify(model: &Model, strokes: &[Stroke]) -> Option<Prediction> {
    if preprocess::point_count(strokes) < preprocess::MIN_POINTS {
        return None;
    }
    let probabilities = model.predict(&preprocess::rasterize(strokes));
    let best = core::matrix::argmax(&probabilities);
    Some(Prediction {
        label: Shape::ALL[best],
        probabilities,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_helpers() {
        for (i, s) in Shape::ALL.iter().enumerate() {
            assert_eq!(s.index(), i);
            let json = serde_json::to_string(s).unwrap();
            assert_eq!(json, format!("\"{}\"", s.as_str()));
        }
    }

    #[test]
    fn classify_needs_min_points() {
        let m = Model::new(&[4], 0);
        let p = |x: f32, y: f32| Point { x, y };
        assert!(classify(&m, &[]).is_none());
        assert!(classify(&m, &[vec![p(0.0, 0.0)], vec![p(1.0, 1.0)]]).is_none());
        let pred = classify(&m, &[vec![p(0.0, 0.0), p(1.0, 1.0), p(2.0, 0.0)]]).unwrap();
        assert!((pred.probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert_eq!(pred.confidence(), pred.probabilities[pred.label.index()]);
    }
}
