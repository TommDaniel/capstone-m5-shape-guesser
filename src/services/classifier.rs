use std::path::Path;

use laravel::config::Section;
use laravel::container::singleton;
use laravel::prelude::*;
use serde_json::{Value, json};
use shape_ml::segment::BoardGuess;
use shape_ml::{Model, Prediction, Shape, Stroke};

use crate::config::services::ShapeModel;

/// The trained shape model and its training metrics, loaded once per process.
pub struct Classifier {
    model: Result<Model, String>,
    metadata: Option<Value>,
}

/// The model (or its metrics) couldn't be loaded, so the API answers `503`.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct ModelUnavailable {
    pub code: &'static str,
    pub message: String,
}

impl Classifier {
    /// Loads the model at `model_path` and the `metrics.json` beside it, keeping failures for later requests.
    pub fn load(model_path: &Path) -> Self {
        let model = Model::load(model_path).map_err(|error| {
            let message = format!("The model at `{}` can't be loaded: {error}", model_path.display());
            tracing::warn!("{message}");
            message
        });

        Self {
            model,
            metadata: read_metadata(&model_path.with_file_name("metrics.json")),
        }
    }

    pub fn classify(&self, strokes: &[Stroke]) -> Result<Option<Prediction>, ModelUnavailable> {
        Ok(shape_ml::classify(self.model()?, strokes))
    }

    /// Splits the board into shapes, drops stray marks and classifies each shape on its own.
    pub fn classify_board(&self, strokes: &[Stroke]) -> Result<Vec<BoardGuess>, ModelUnavailable> {
        Ok(shape_ml::segment::classify_board(self.model()?, strokes))
    }

    fn model(&self) -> Result<&Model, ModelUnavailable> {
        self.model.as_ref().map_err(|message| ModelUnavailable {
            code: "model_unavailable",
            message: message.clone(),
        })
    }

    /// The training metrics merged with the model's `classes`, as served by `GET /api/model`.
    pub fn metadata(&self) -> Result<&Value, ModelUnavailable> {
        self.metadata.as_ref().ok_or_else(|| ModelUnavailable {
            code: "metrics_unavailable",
            message: "The model's metrics.json is missing or invalid.".to_owned(),
        })
    }
}

impl IntoResponse for ModelUnavailable {
    fn into_response(self) -> Response {
        let body = json!({ "error": self.code, "message": self.message });

        (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
    }
}

#[singleton]
async fn classifier(config: Section<ShapeModel>) -> laravel::Result<Classifier> {
    let path = laravel::config().app.base_path.join(&config.path);

    Ok(tokio::task::spawn_blocking(move || Classifier::load(&path)).await?)
}

fn read_metadata(path: &Path) -> Option<Value> {
    let metrics = std::fs::read_to_string(path)
        .map_err(|error| tracing::warn!(path = %path.display(), %error, "The model metrics can't be read"))
        .ok()?;

    let Ok(Value::Object(mut metadata)) = serde_json::from_str(&metrics) else {
        tracing::warn!(path = %path.display(), "The model metrics aren't a JSON object");
        return None;
    };

    let classes: Vec<&str> = Shape::ALL.iter().map(|shape| shape.as_str()).collect();
    metadata.insert("classes".to_owned(), json!(classes));

    Some(Value::Object(metadata))
}
