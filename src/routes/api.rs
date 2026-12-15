use laravel::prelude::*;

use crate::http::handlers::{model, predictions};

pub fn routes(route: &mut Router) {
    route.post("/predict", predictions::store);
    route.get("/model", model::show);
}
