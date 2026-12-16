use std::fs;
use std::path::PathBuf;

use app::http::handlers::predictions::Guess;
use app::services::classifier::Classifier;
use serde_json::json;
use shape_ml::segment::{BBox, BoardGuess, ShapeGroup};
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
fn a_missing_model_fails_board_classification_too() {
    let classifier = Classifier::load(&scratch_dir("missing-board").join("model.json"));

    let error = classifier
        .classify_board(&[vec![Point { x: 0.0, y: 0.0 }; 5]])
        .unwrap_err();

    assert_eq!(error.code, "model_unavailable");
}

fn board_guess(strokes: Vec<usize>, current: bool, prediction: Option<Prediction>) -> BoardGuess {
    BoardGuess {
        group: ShapeGroup {
            strokes,
            bbox: BBox {
                x: 1.0,
                y: 2.0,
                width: 3.0,
                height: 4.0,
            },
            points: 30,
            current,
        },
        prediction,
    }
}

#[test]
fn an_empty_board_gets_the_empty_guess() {
    let guess = Guess::new(&[], 2, 0.123_456);

    assert_eq!(
        serde_json::to_value(&guess).unwrap(),
        json!({
            "label": null,
            "confidence": 0.0,
            "probabilities": { "circle": 0.0, "square": 0.0, "triangle": 0.0 },
            "points": 2,
            "latency_ms": 0.123,
            "shapes": [],
        })
    );
}

#[test]
fn the_top_level_guess_is_the_current_shape() {
    let square = Prediction {
        label: Shape::Square,
        probabilities: [0.0, 1.0, 0.0],
    };
    let triangle = Prediction {
        label: Shape::Triangle,
        probabilities: [0.25, 0.125, 0.625],
    };

    let guess = Guess::new(
        &[
            board_guess(vec![0], false, Some(square)),
            board_guess(vec![1, 2], true, Some(triangle)),
        ],
        60,
        1.0,
    );

    let body = serde_json::to_value(&guess).unwrap();
    assert_eq!(body["label"], "triangle");
    assert_eq!(body["confidence"], 0.625);
    assert_eq!(body["points"], 60);
    assert_eq!(body["shapes"][0]["label"], "square");
    assert_eq!(
        body["shapes"][1],
        json!({
            "label": "triangle",
            "confidence": 0.625,
            "probabilities": { "circle": 0.25, "square": 0.125, "triangle": 0.625 },
            "bbox": { "x": 1.0, "y": 2.0, "width": 3.0, "height": 4.0 },
            "strokes": [1, 2],
            "points": 30,
            "current": true,
        })
    );
}

#[test]
fn a_current_shape_without_enough_ink_gets_no_top_level_label() {
    let circle = Prediction {
        label: Shape::Circle,
        probabilities: [1.0, 0.0, 0.0],
    };

    let guess = Guess::new(
        &[
            board_guess(vec![0], false, Some(circle)),
            board_guess(vec![1], true, None),
        ],
        32,
        0.0,
    );

    let body = serde_json::to_value(&guess).unwrap();
    assert_eq!(body["label"], serde_json::Value::Null);
    assert_eq!(body["confidence"], 0.0);
    assert_eq!(body["shapes"][1]["label"], serde_json::Value::Null);
    assert_eq!(body["shapes"][0]["label"], "circle");
}
