//! shape-ml — classificador de formas desenhadas à mão (círculo / quadrado / triângulo)
//! implementado do zero, sem nenhum framework de ML.
//!
//! CONTRATO PÚBLICO (consumido pela app Laravel for Rust em `src/`):
//! - `Shape`, `Point`, `Stroke`
//! - `preprocess::{GRID, INPUT_SIZE, MIN_POINTS, rasterize}`
//! - `Model::{from_json, load, predict}`
//! - `classify(&Model, &[Stroke]) -> Option<Prediction>`
//!
//! STUB TEMPORÁRIO: a implementação real substitui estes corpos mantendo as assinaturas.

use serde::{Deserialize, Serialize};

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

pub mod preprocess {
    use super::Stroke;

    pub const GRID: usize = 28;
    pub const INPUT_SIZE: usize = GRID * GRID;
    /// Abaixo disso não há "tinta" suficiente para palpitar.
    pub const MIN_POINTS: usize = 3;

    /// Rasteriza os traços numa grade GRID×GRID em [0,1] (bbox → centraliza → escala preservando aspecto).
    pub fn rasterize(_strokes: &[Stroke]) -> Vec<f32> {
        vec![0.0; INPUT_SIZE]
    }
}

#[derive(Debug)]
pub enum ModelError {
    Io(std::io::Error),
    Parse(String),
    Shape(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Io(e) => write!(f, "io: {e}"),
            ModelError::Parse(e) => write!(f, "parse: {e}"),
            ModelError::Shape(e) => write!(f, "shape: {e}"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Modelo treinado (pesos carregados de JSON).
#[derive(Debug, Clone)]
pub struct Model;

impl Model {
    pub fn from_json(_json: &str) -> Result<Model, ModelError> {
        Ok(Model)
    }

    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Model, ModelError> {
        let json = std::fs::read_to_string(path).map_err(ModelError::Io)?;
        Model::from_json(&json)
    }

    /// Forward pass: entrada de tamanho `INPUT_SIZE` → probabilidades (softmax) na ordem de `Shape::ALL`.
    pub fn predict(&self, _input: &[f32]) -> [f32; 3] {
        [1.0 / 3.0; 3]
    }
}

/// Pipeline completo de inferência: traços → pré-processamento → forward → palpite.
/// Retorna `None` quando há menos de `MIN_POINTS` pontos no total.
pub fn classify(model: &Model, strokes: &[Stroke]) -> Option<Prediction> {
    let points: usize = strokes.iter().map(Vec::len).sum();
    if points < preprocess::MIN_POINTS {
        return None;
    }
    let probabilities = model.predict(&preprocess::rasterize(strokes));
    let best = (0..3)
        .max_by(|&a, &b| probabilities[a].total_cmp(&probabilities[b]))
        .unwrap_or(0);
    Some(Prediction {
        label: Shape::ALL[best],
        probabilities,
    })
}
