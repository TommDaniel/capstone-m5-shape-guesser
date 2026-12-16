use std::collections::BTreeMap;
use std::time::Instant;

use laravel::prelude::*;
use laravel::validation::{Field, RuleError, ValidationRule};
use serde::Serialize;
use shape_ml::segment::{BBox, BoardGuess};
use shape_ml::{Point, Prediction, Shape, Stroke};

use crate::services::classifier::{Classifier, ModelUnavailable};

pub const MAX_POINTS: usize = 4096;

#[laravel::input]
#[validate(anyone)]
pub struct NewPrediction {
    #[validate(required, max_items(64), TotalPoints)]
    pub strokes: Vec<Vec<PointInput>>,
}

#[laravel::input]
pub struct PointInput {
    #[validate(required, Coordinate)]
    pub x: f64,
    #[validate(required, Coordinate)]
    pub y: f64,
}

/// The response: the shape being drawn right now, plus every shape on the board.
#[derive(Debug, Serialize)]
pub struct Guess {
    #[serde(flatten)]
    pub scores: Scores,
    pub points: usize,
    pub latency_ms: f64,
    pub shapes: Vec<BoardShape>,
}

#[derive(Debug, Serialize)]
pub struct Scores {
    pub label: Option<Shape>,
    pub confidence: f32,
    pub probabilities: BTreeMap<&'static str, f32>,
}

/// One shape on the board; `strokes` index the non-empty strokes of the request.
#[derive(Debug, Serialize)]
pub struct BoardShape {
    #[serde(flatten)]
    pub scores: Scores,
    pub bbox: BBox,
    pub strokes: Vec<usize>,
    pub points: usize,
    pub current: bool,
}

pub async fn store(
    classifier: Inject<Classifier>,
    Valid(input): Valid<NewPrediction>,
) -> Result<Json<Guess>, ModelUnavailable> {
    let strokes = input.into_strokes();
    let points = strokes.iter().map(Vec::len).sum();

    let started = Instant::now();
    let board = classifier.classify_board(&strokes)?;
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;

    let guess = Guess::new(&board, points, latency_ms);
    tracing::info!(
        label = guess.scores.label.map_or("none", Shape::as_str),
        confidence = guess.scores.confidence,
        points,
        shapes = guess.shapes.len(),
        latency_ms,
        "Shape predicted"
    );

    Ok(Json(guess))
}

impl NewPrediction {
    /// Converts the validated input into model strokes, dropping empty ones.
    pub fn into_strokes(self) -> Vec<Stroke> {
        self.strokes
            .into_iter()
            .filter(|stroke| !stroke.is_empty())
            .map(|stroke| stroke.into_iter().map(PointInput::into_point).collect())
            .collect()
    }
}

impl PointInput {
    #[allow(clippy::cast_possible_truncation)]
    fn into_point(self) -> Point {
        Point {
            x: self.x as f32,
            y: self.y as f32,
        }
    }
}

impl Guess {
    /// The top-level guess is the current shape's; with no current shape it is the empty guess.
    pub fn new(board: &[BoardGuess], points: usize, latency_ms: f64) -> Self {
        let current = board.iter().find(|guess| guess.group.current);

        Self {
            scores: Scores::new(current.and_then(|guess| guess.prediction.as_ref())),
            points,
            latency_ms: (latency_ms * 1000.0).round() / 1000.0,
            shapes: board.iter().map(BoardShape::new).collect(),
        }
    }
}

impl Scores {
    pub fn new(prediction: Option<&Prediction>) -> Self {
        let probabilities = Shape::ALL
            .iter()
            .enumerate()
            .map(|(index, shape)| (shape.as_str(), prediction.map_or(0.0, |p| p.probabilities[index])))
            .collect();

        Self {
            label: prediction.map(|p| p.label),
            confidence: prediction.map_or(0.0, Prediction::confidence),
            probabilities,
        }
    }
}

impl BoardShape {
    fn new(guess: &BoardGuess) -> Self {
        Self {
            scores: Scores::new(guess.prediction.as_ref()),
            bbox: guess.group.bbox,
            strokes: guess.group.strokes.clone(),
            points: guess.group.points,
            current: guess.group.current,
        }
    }
}

/// Rejects coordinates that aren't JSON numbers representable as a finite `f32`.
pub struct Coordinate;

impl ValidationRule for Coordinate {
    async fn validate(&self, field: &Field<'_>) -> Result<(), RuleError> {
        let finite = field
            .value
            .and_then(|value| value.as_number()?.as_f64())
            .is_some_and(|value| value.abs() <= f64::from(f32::MAX));

        if finite {
            Ok(())
        } else {
            Err(field.reject("The :attribute field must be a finite number."))
        }
    }
}

/// Caps the number of points across every stroke.
pub struct TotalPoints;

impl ValidationRule for TotalPoints {
    async fn validate(&self, field: &Field<'_>) -> Result<(), RuleError> {
        let total: usize = field
            .value
            .and_then(|value| value.as_array())
            .unwrap_or_default()
            .iter()
            .map(|stroke| stroke.as_array().map_or(0, <[_]>::len))
            .sum();

        if total > MAX_POINTS {
            return Err(field.reject(format!(
                "The :attribute field must have at most {MAX_POINTS} points in total."
            )));
        }

        Ok(())
    }
}
