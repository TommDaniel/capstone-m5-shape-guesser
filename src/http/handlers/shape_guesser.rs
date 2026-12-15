use laravel::inertia::{self, Page, props};
use laravel::prelude::*;

use crate::services::classifier::Classifier;

pub async fn show(classifier: Inject<Classifier>) -> Page {
    let model = classifier.metadata().ok();

    inertia::render("ShapeGuesser", props! { model })
}
