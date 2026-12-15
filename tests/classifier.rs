use std::fs;
use std::path::PathBuf;

use app::http::handlers::predictions::Guess;
use app::services::classifier::Classifier;
use serde_json::json;
use shape_ml::{Point, Prediction, Shape};

fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("shape-guesser-{name}-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_missing_model_is_reported_on_use() {
    let dir = scratch_dir("missing");
    let classifier = Classifier::load(&dir.join("model.json"));

    let error = classifier.classify(&[vec![Point { x: 0.0, y: 0.0 }; 5]]).unwrap_err();

    assert_eq!(error.code, "model_unavailable");
    assert!(error.message.contains("model.json"));
    assert_eq!(classifier.metadata().unwrap_err().code, "metrics_unavailable");
}

#[test]
fn metrics_are_merged_with_the_classes() {
    let dir = scratch_dir("metrics");
    fs::write(dir.join("metrics.json"), r#"{ "seed": 42, "classes": ["stale"] }"#).unwrap();

    let classifier = Classifier::load(&dir.join("model.json"));

    assert_eq!(
        classifier.metadata().unwrap(),
        &json!({ "seed": 42, "classes": ["circle", "square", "triangle"] })
    );
}

#[test]
fn metrics_that_are_not_an_object_are_ignored() {
    for (name, contents) in [("array", "[1, 2]"), ("broken", "{ not json")] {
        let dir = scratch_dir(name);
        fs::write(dir.join("metrics.json"), contents).unwrap();

        assert!(Classifier::load(&dir.join("model.json")).metadata().is_err());
    }
}

#[test]
fn a_guess_without_a_prediction_is_all_zeros() {
    let guess = Guess::new(None, 2, 0.123_456);

    assert_eq!(
        serde_json::to_value(&guess).unwrap(),
        json!({
            "label": null,
            "confidence": 0.0,
            "probabilities": { "circle": 0.0, "square": 0.0, "triangle": 0.0 },
            "points": 2,
            "latency_ms": 0.123,
        })
    );
}

#[test]
fn a_guess_maps_probabilities_to_their_classes() {
    let prediction = Prediction {
        label: Shape::Triangle,
        probabilities: [0.25, 0.125, 0.625],
    };

    let guess = Guess::new(Some(&prediction), 30, 1.0);

    assert_eq!(
        serde_json::to_value(&guess).unwrap(),
        json!({
            "label": "triangle",
            "confidence": 0.625,
            "probabilities": { "circle": 0.25, "square": 0.125, "triangle": 0.625 },
            "points": 30,
            "latency_ms": 1.0,
        })
    );
}
