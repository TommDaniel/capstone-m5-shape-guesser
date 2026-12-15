use laravel::testing::prelude::*;

fn app_without_model() -> Application {
    app::testing::configure()
        .with_env("SHAPE_MODEL_PATH", "tests/missing/model.json")
        .create()
}

#[laravel::test]
async fn the_shape_guesser_page_receives_the_model(app: Application) {
    app.get("/")
        .await
        .assert_ok()
        .assert_inertia()
        .component("ShapeGuesser")
        .equals("model.classes", json!(["circle", "square", "triangle"]));
}

#[laravel::test(app = app_without_model)]
async fn the_page_still_renders_without_a_model(app: Application) {
    app.get("/")
        .await
        .assert_ok()
        .assert_inertia()
        .component("ShapeGuesser")
        .equals("model", json!(null));
}

#[laravel::test]
async fn the_health_check_is_up(app: Application) {
    app.get("/up").await.assert_ok();
}

#[laravel::test]
async fn unknown_pages_are_not_found(app: Application) {
    app.get("/nope").await.assert_not_found();
}
