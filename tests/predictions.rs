use laravel::testing::prelude::*;
use serde_json::Value;

fn app_without_model() -> Application {
    app::testing::configure()
        .with_env("SHAPE_MODEL_PATH", "tests/missing/model.json")
        .create()
}

fn circle(points: usize, radius: f64) -> Value {
    let stroke: Vec<Value> = (0..points)
        .map(|i| {
            let angle = std::f64::consts::TAU * i as f64 / points as f64;
            json!({ "x": 200.0 + radius * angle.cos(), "y": 200.0 + radius * angle.sin() })
        })
        .collect();

    json!([stroke])
}

fn square(x: f64, y: f64, side: f64) -> Value {
    let corners = [(x, y), (x + side, y), (x + side, y + side), (x, y + side), (x, y)];
    let stroke: Vec<Value> = corners
        .windows(2)
        .flat_map(|edge| {
            let ((x0, y0), (x1, y1)) = (edge[0], edge[1]);
            (0..12).map(move |i| {
                let t = f64::from(i) / 12.0;
                json!({ "x": x0 + (x1 - x0) * t, "y": y0 + (y1 - y0) * t })
            })
        })
        .collect();

    json!(stroke)
}

fn strokes_of(count: usize, points_each: usize) -> Value {
    let stroke = vec![json!({ "x": 1.0, "y": 2.0 }); points_each];

    json!(vec![stroke; count])
}

#[laravel::test]
async fn a_drawing_gets_a_guess_with_probabilities_for_every_class(app: Application) {
    let response = app
        .post("/api/predict")
        .json(json!({ "strokes": circle(48, 120.0) }))
        .await;

    response
        .assert_ok()
        .assert_exact_json_structure(json!([
            "label",
            "confidence",
            "probabilities",
            "points",
            "latency_ms",
            "shapes"
        ]))
        .assert_json_path("points", 48)
        .assert_json_path_where("latency_ms", |ms: f64| ms >= 0.0);

    let body = response.json();
    let probabilities = body["probabilities"].as_object().unwrap();
    let mut classes: Vec<&str> = probabilities.keys().map(String::as_str).collect();
    classes.sort_unstable();
    assert_eq!(classes, ["circle", "square", "triangle"]);

    let sum: f64 = probabilities.values().map(|p| p.as_f64().unwrap()).sum();
    assert!((sum - 1.0).abs() < 1e-3, "probabilities sum to {sum}");

    let label = body["label"].as_str().unwrap();
    let confidence = body["confidence"].as_f64().unwrap();
    assert!(classes.contains(&label));
    assert!((confidence - probabilities[label].as_f64().unwrap()).abs() < 1e-6);
    assert!(probabilities.values().all(|p| p.as_f64().unwrap() <= confidence));
}

#[laravel::test]
async fn every_shape_on_the_board_is_labelled_and_the_current_one_is_on_top(app: Application) {
    let circle = circle(48, 60.0)[0].clone();
    let response = app
        .post("/api/predict")
        .json(json!({ "strokes": [square(400.0, 50.0, 150.0), [], circle] }))
        .await;

    response
        .assert_ok()
        .assert_json_path("label", "circle")
        .assert_json_path("points", 96)
        .assert_json_path("shapes.0.label", "square")
        .assert_json_path("shapes.0.strokes", json!([0]))
        .assert_json_path("shapes.0.points", 48)
        .assert_json_path("shapes.0.current", false)
        .assert_json_path(
            "shapes.0.bbox",
            json!({ "x": 400.0, "y": 50.0, "width": 150.0, "height": 150.0 }),
        )
        .assert_json_path("shapes.1.label", "circle")
        .assert_json_path("shapes.1.strokes", json!([1]))
        .assert_json_path("shapes.1.current", true);

    let body = response.json();
    assert_eq!(body["shapes"].as_array().unwrap().len(), 2);
    assert_eq!(body["confidence"], body["shapes"][1]["confidence"]);
    assert_eq!(body["probabilities"], body["shapes"][1]["probabilities"]);
    let bbox = &body["shapes"][1]["bbox"];
    assert!((bbox["x"].as_f64().unwrap() - 140.0).abs() < 0.01);
    assert!((bbox["width"].as_f64().unwrap() - 120.0).abs() < 0.01);
}

#[laravel::test]
async fn a_stray_mark_does_not_change_the_guess(app: Application) {
    let alone = app
        .post("/api/predict")
        .json(json!({ "strokes": [square(100.0, 100.0, 150.0)] }))
        .await;
    let stray = json!([{ "x": 500.0, "y": 420.0 }, { "x": 504.0, "y": 423.0 }]);

    let response = app
        .post("/api/predict")
        .json(json!({ "strokes": [stray, square(100.0, 100.0, 150.0)] }))
        .await;

    response
        .assert_ok()
        .assert_json_path("label", "square")
        .assert_json_path("points", 50)
        .assert_json_path("shapes.0.strokes", json!([1]))
        .assert_json_path("shapes.0.current", true);
    assert_eq!(response.json()["shapes"].as_array().unwrap().len(), 1);
    assert_eq!(response.json()["probabilities"], alone.json()["probabilities"]);
}

#[laravel::test]
async fn a_clean_circle_is_recognised(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": circle(64, 150.0) }))
        .await
        .assert_ok()
        .assert_json_path("label", "circle");
}

#[laravel::test]
async fn too_little_ink_gets_no_guess(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": [[{ "x": 1, "y": 1 }, { "x": 2, "y": 2 }]] }))
        .await
        .assert_ok()
        .assert_json(json!({
            "label": null,
            "confidence": 0.0,
            "probabilities": { "circle": 0.0, "square": 0.0, "triangle": 0.0 },
            "points": 2,
            "shapes": [{
                "label": null,
                "confidence": 0.0,
                "probabilities": { "circle": 0.0, "square": 0.0, "triangle": 0.0 },
                "bbox": { "x": 1.0, "y": 1.0, "width": 1.0, "height": 1.0 },
                "strokes": [0],
                "points": 2,
                "current": true,
            }],
        }));
}

#[laravel::test]
async fn empty_strokes_are_ignored(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": [[], [{ "x": 1, "y": 1 }], []] }))
        .await
        .assert_ok()
        .assert_json_path("label", Value::Null)
        .assert_json_path("points", 1);
}

#[laravel::test]
async fn the_limits_are_inclusive(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": strokes_of(64, 64) }))
        .await
        .assert_ok()
        .assert_json_path("points", 4096);
}

#[laravel::test]
async fn strokes_are_required(app: Application) {
    app.post("/api/predict")
        .json(json!({}))
        .await
        .assert_unprocessable()
        .assert_invalid_messages(&[("strokes", "required")]);
}

#[laravel::test]
async fn strokes_cannot_be_empty(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": [] }))
        .await
        .assert_unprocessable()
        .assert_invalid(&["strokes"]);
}

#[laravel::test]
async fn strokes_must_be_a_list_of_lists(app: Application) {
    for strokes in [
        json!("circle"),
        json!({ "x": 1 }),
        json!([{ "x": 1, "y": 2 }]),
        json!([[1, 2]]),
    ] {
        app.post("/api/predict")
            .json(json!({ "strokes": strokes }))
            .await
            .assert_unprocessable();
    }
}

#[laravel::test]
async fn at_most_64_strokes_are_accepted(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": strokes_of(65, 1) }))
        .await
        .assert_unprocessable()
        .assert_invalid(&["strokes"]);
}

#[laravel::test]
async fn at_most_4096_points_are_accepted(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": strokes_of(2, 2049) }))
        .await
        .assert_unprocessable()
        .assert_invalid_messages(&[("strokes", "4096 points")]);
}

#[laravel::test]
async fn points_need_both_coordinates(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": [[{ "x": 1, "y": 1 }, { "x": 2 }]] }))
        .await
        .assert_unprocessable()
        .assert_invalid(&["strokes.0.1.y"])
        .assert_valid(&["strokes.0.1.x", "strokes.0.0.x", "strokes.0.0.y"]);
}

#[laravel::test]
async fn coordinates_must_be_finite_numbers(app: Application) {
    for value in [
        json!("12"),
        json!("NaN"),
        json!("Infinity"),
        json!(null),
        json!(true),
        json!([1]),
    ] {
        app.post("/api/predict")
            .json(json!({ "strokes": [[{ "x": value, "y": 1 }]] }))
            .await
            .assert_unprocessable()
            .assert_invalid(&["strokes.0.0.x"]);
    }
}

#[laravel::test]
async fn coordinates_must_fit_in_a_float(app: Application) {
    for number in ["1e39", "-1e39", "1e400"] {
        app.post("/api/predict")
            .header("content-type", "application/json")
            .header("accept", "application/json")
            .body(format!(r#"{{"strokes": [[{{"x": 1, "y": {number}}}]]}}"#))
            .await
            .assert_unprocessable()
            .assert_invalid(&["strokes.0.0.y"]);
    }
}

#[laravel::test(app = app_without_model)]
async fn a_missing_model_answers_service_unavailable(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": circle(16, 50.0) }))
        .await
        .assert_status(503)
        .assert_json_path("error", "model_unavailable")
        .assert_json_path_where("message", |message: String| {
            message.contains("tests/missing/model.json")
        });
}

#[laravel::test(app = app_without_model)]
async fn invalid_input_is_rejected_even_without_a_model(app: Application) {
    app.post("/api/predict")
        .json(json!({ "strokes": [] }))
        .await
        .assert_unprocessable();
}
