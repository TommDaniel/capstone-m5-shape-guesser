use laravel::prelude::*;

use crate::http::handlers::shape_guesser;

pub fn routes(route: &mut Router) {
    route.get("/", shape_guesser::show);

    route.fallback(async || laravel::abort(404));
}
