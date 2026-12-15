//! Binário `shape-ml`: toda a lógica está em `shape_ml::cli` (testável).

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = shape_ml::cli::main_with_args(&args, &mut std::io::stdout(), &mut std::io::stderr());
    std::process::exit(code);
}
