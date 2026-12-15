use std::path::PathBuf;

use laravel::config::Section;

#[derive(Debug, Clone, Section)]
pub struct Sentry {
    #[env("SENTRY_DSN")]
    pub dsn: Option<String>,
}

#[derive(Debug, Clone, Section)]
pub struct ShapeModel {
    /// The trained model's weights; `metrics.json` is read from the same directory.
    #[env("SHAPE_MODEL_PATH", default = "models/model.json")]
    pub path: PathBuf,
}
