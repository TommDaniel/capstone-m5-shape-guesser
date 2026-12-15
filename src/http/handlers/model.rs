use laravel::prelude::*;
use serde_json::Value;

use crate::services::classifier::{Classifier, ModelUnavailable};

pub async fn show(classifier: Inject<Classifier>) -> Result<Json<Value>, ModelUnavailable> {
    Ok(Json(classifier.metadata()?.clone()))
}
