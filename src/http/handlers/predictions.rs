use std::collections::BTreeMap;
use std::time::Instant;

use laravel::prelude::*;
use laravel::validation::{Field, RuleError, ValidationRule};
use serde::Serialize;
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

#[derive(Debug, Serialize)]
pub struct Guess {
    pub label: Option<Shape>,
    pub confidence: f32,
    pub probabilities: BTreeMap<&'static str, f32>,
    pub points: usize,
    pub latency_ms: f64,
}

pub async fn store(
    classifier: Inject<Classifier>,
    Valid(input): Valid<NewPrediction>,
) -> Result<Json<Guess>, ModelUnavailable> {
    let strokes = input.into_strokes();
    let points = strokes.iter().map(Vec::len).sum();

    let started = Instant::now();
    let prediction = classifier.classify(&strokes)?;
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;

    let guess = Guess::new(prediction.as_ref(), points, latency_ms);
    tracing::info!(
        label = guess.label.map_or("none", Shape::as_str),
        confidence = guess.confidence,
        points,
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
    pub fn new(prediction: Option<&Prediction>, points: usize, latency_ms: f64) -> Self {
        let probabilities = Shape::ALL
            .iter()
            .enumerate()
            .map(|(index, shape)| (shape.as_str(), prediction.map_or(0.0, |p| p.probabilities[index])))
            .collect();

        Self {
            label: prediction.map(|p| p.label),
            confidence: prediction.map_or(0.0, Prediction::confidence),
            probabilities,
            points,
            latency_ms: (latency_ms * 1000.0).round() / 1000.0,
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
