use laravel::testing::prelude::*;

fn app_without_model() -> Application {
    app::testing::configure()
        .with_env("SHAPE_MODEL_PATH", "tests/missing/model.json")
        .create()
}

#[laravel::test]
async fn the_model_metadata_lists_the_classes(app: Application) {
    app.get("/api/model")
        .await
        .assert_ok()
        .assert_json(json!({ "classes": ["circle", "square", "triangle"] }));
}

#[laravel::test(app = app_without_model)]
async fn missing_metrics_answer_service_unavailable(app: Application) {
    app.get("/api/model")
        .await
        .assert_status(503)
        .assert_json(json!({ "error": "metrics_unavailable" }));
}
