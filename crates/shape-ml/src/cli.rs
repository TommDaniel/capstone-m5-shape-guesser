//! CLI `shape-ml` — parsing de argumentos escrito à mão (testável) e execução.
//!
//! ```text
//! shape-ml generate --seed 42 --out data/
//! shape-ml train    --data data/ --seed 42 --out models/
//! shape-ml evaluate --model models/model.json --data data/test.json
//! ```

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Map, Value, json};

use crate::data::augment::AugmentConfig;
use crate::data::dataset::{GenerateConfig, generate_all, load_split, split_path, to_matrix};
use crate::data::geometry::generator::Sample;
use crate::model::Model;
use crate::training::metrics::{Evaluation, evaluate, round4};
use crate::training::report::{confusion_matrix_svg, learning_curve_svg};
use crate::training::trainer::{TrainConfig, evaluate_loss, history_csv, train_samples};
use crate::utils::time::now_iso8601;

pub const USAGE: &str = "\
shape-ml — classificador de formas do zero (círculo / quadrado / triângulo)

USO:
  shape-ml generate [--seed N] [--out DIR] [--train-size N] [--val-size N] [--test-size N]
  shape-ml train    [--data DIR] [--seed N] [--out DIR] [--epochs N] [--batch-size N]
                    [--lr F] [--lr-decay F] [--weight-decay F] [--patience N]
                    [--hidden 128,64] [--train-size N] [--augment on|off]
  shape-ml evaluate [--model FILE] [--data FILE] [--out FILE]
  shape-ml help
";

/// Argumentos de `generate`.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateArgs {
    pub out: PathBuf,
    pub config: GenerateConfig,
}

/// Argumentos de `train`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainArgs {
    pub data: PathBuf,
    pub out: PathBuf,
    pub config: TrainConfig,
    /// Limita o nº de amostras de treino usadas (None = todas).
    pub train_size: Option<usize>,
}

/// Argumentos de `evaluate`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluateArgs {
    pub model: PathBuf,
    pub data: PathBuf,
    pub out: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    Generate(GenerateArgs),
    Train(TrainArgs),
    Evaluate(EvaluateArgs),
    Help,
}

/// Lê pares `--flag valor` e devolve erro para flags desconhecidas/sem valor.
fn flag_pairs<'a>(args: &'a [String], allowed: &[&str]) -> Result<Vec<(&'a str, &'a str)>, String> {
    let mut out = Vec::new();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        if !allowed.contains(&flag.as_str()) {
            return Err(format!("flag desconhecida: {flag}"));
        }
        let value = it.next().ok_or_else(|| format!("{flag} precisa de um valor"))?;
        out.push((flag.as_str(), value.as_str()));
    }
    Ok(out)
}

fn num<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
    v.parse().map_err(|_| format!("valor inválido para {flag}: {v}"))
}

fn positive(flag: &str, v: &str) -> Result<usize, String> {
    match num::<usize>(flag, v)? {
        0 => Err(format!("{flag} deve ser > 0")),
        n => Ok(n),
    }
}

/// Converte os argumentos (sem o nome do programa) num `Command`.
pub fn parse_args(args: &[String]) -> Result<Command, String> {
    let Some((cmd, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    match cmd.as_str() {
        "help" | "--help" | "-h" => Ok(Command::Help),
        "generate" => {
            let mut a = GenerateArgs {
                out: PathBuf::from("data"),
                config: GenerateConfig::default(),
            };
            let allowed = ["--seed", "--out", "--train-size", "--val-size", "--test-size"];
            for (f, v) in flag_pairs(rest, &allowed)? {
                match f {
                    "--seed" => a.config.seed = num(f, v)?,
                    "--out" => a.out = PathBuf::from(v),
                    "--train-size" => a.config.train_size = positive(f, v)?,
                    "--val-size" => a.config.val_size = positive(f, v)?,
                    _ => a.config.test_size = positive(f, v)?,
                }
            }
            Ok(Command::Generate(a))
        }
        "train" => {
            let mut a = TrainArgs {
                data: PathBuf::from("data"),
                out: PathBuf::from("models"),
                config: TrainConfig::default(),
                train_size: None,
            };
            let allowed = [
                "--data",
                "--seed",
                "--out",
                "--epochs",
                "--batch-size",
                "--lr",
                "--lr-decay",
                "--weight-decay",
                "--patience",
                "--hidden",
                "--train-size",
                "--augment",
            ];
            for (f, v) in flag_pairs(rest, &allowed)? {
                match f {
                    "--data" => a.data = PathBuf::from(v),
                    "--seed" => a.config.seed = num(f, v)?,
                    "--out" => a.out = PathBuf::from(v),
                    "--epochs" => a.config.epochs = positive(f, v)?,
                    "--batch-size" => a.config.batch_size = positive(f, v)?,
                    "--lr" => a.config.learning_rate = num(f, v)?,
                    "--lr-decay" => a.config.lr_decay = num(f, v)?,
                    "--weight-decay" => a.config.weight_decay = num(f, v)?,
                    "--patience" => a.config.patience = positive(f, v)?,
                    "--hidden" => {
                        a.config.hidden = v.split(',').map(|s| positive(f, s.trim())).collect::<Result<_, _>>()?
                    }
                    "--augment" => {
                        a.config.augment = match v {
                            "on" => Some(AugmentConfig::default()),
                            "off" => None,
                            _ => return Err(format!("--augment espera on|off, veio {v}")),
                        }
                    }
                    _ => a.train_size = Some(positive(f, v)?),
                }
            }
            Ok(Command::Train(a))
        }
        "evaluate" => {
            let mut a = EvaluateArgs {
                model: PathBuf::from("models/model.json"),
                data: PathBuf::from("data/test.json"),
                out: None,
            };
            for (f, v) in flag_pairs(rest, &["--model", "--data", "--out"])? {
                match f {
                    "--model" => a.model = PathBuf::from(v),
                    "--data" => a.data = PathBuf::from(v),
                    _ => a.out = Some(PathBuf::from(v)),
                }
            }
            Ok(Command::Evaluate(a))
        }
        other => Err(format!("comando desconhecido: {other}")),
    }
}

/// Executa um comando, escrevendo o progresso em `out`.
pub fn run(cmd: &Command, out: &mut dyn Write) -> Result<(), String> {
    match cmd {
        Command::Help => w(out, USAGE),
        Command::Generate(a) => run_generate(a, out),
        Command::Train(a) => run_train(a, out).map(|_| ()),
        Command::Evaluate(a) => run_evaluate(a, out),
    }
}

/// Ponto de entrada usado pelo `main.rs`: devolve o código de saída do processo.
pub fn main_with_args(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    match parse_args(args).and_then(|c| run(&c, out)) {
        Ok(()) => 0,
        Err(e) => {
            let _ = writeln!(err, "[ERRO] {e}\n\n{USAGE}");
            2
        }
    }
}

fn w(out: &mut dyn Write, s: &str) -> Result<(), String> {
    out.write_all(s.as_bytes()).map_err(|e| e.to_string())
}

fn write_file(path: &Path, content: &str) -> Result<(), String> {
    std::fs::write(path, content).map_err(|e| format!("{}: {e}", path.display()))
}

fn run_generate(a: &GenerateArgs, out: &mut dyn Write) -> Result<(), String> {
    let c = &a.config;
    w(
        out,
        &format!(
            "[INFO] Gerando dataset (seed {}): treino {} / validação {} / teste {}\n",
            c.seed, c.train_size, c.val_size, c.test_size
        ),
    )?;
    let started = Instant::now();
    let manifest = generate_all(c, &a.out).map_err(|e| e.to_string())?;
    for (name, info) in &manifest.splits {
        w(
            out,
            &format!(
                "[INFO] {name}: {} amostras {:?} checksum {}\n",
                info.size, info.class_counts, info.checksum_fnv1a64
            ),
        )?;
    }
    w(
        out,
        &format!(
            "[INFO] Manifest e prévias salvos em {} ({:.1}s)\n",
            a.out.display(),
            started.elapsed().as_secs_f32()
        ),
    )
}

fn load_samples(dir: &Path, name: &str) -> Result<Vec<Sample>, String> {
    Ok(load_split(&split_path(dir, name))?.samples)
}

/// Treina, avalia no teste e grava todos os artefatos. Devolve o `metrics.json`.
pub fn run_train(a: &TrainArgs, out: &mut dyn Write) -> Result<Value, String> {
    let cfg = &a.config;
    let mut train_set = load_samples(&a.data, "train")?;
    if let Some(n) = a.train_size {
        train_set.truncate(n);
    }
    let val_samples = load_samples(&a.data, "val")?;
    let test_path = split_path(&a.data, "test");
    let test_samples = if test_path.exists() {
        load_samples(&a.data, "test")?
    } else {
        Vec::new()
    };
    if train_set.is_empty() || val_samples.is_empty() {
        return Err("treino e validação não podem ser vazios".into());
    }

    w(out, "[INFO] Rasterizando amostras (preprocess::rasterize)...\n")?;
    let (xt, yt) = to_matrix(&train_set);
    let (xv, yv) = to_matrix(&val_samples);
    let arch = Model::new(&cfg.hidden, 0);
    w(
        out,
        &format!(
            "\n[INFO] Iniciando treinamento...\n[INFO] Arquitetura: {}\n[INFO] Parâmetros: {}\n[INFO] Épocas (máx.): {}\n[INFO] Batch size: {}\n[INFO] Learning rate: {} (decaimento {}/época), weight decay {}\n[INFO] Aumento de dados: {}\n[INFO] Amostras: treino {} / validação {} / teste {}\n\n",
            arch.architecture(),
            arch.parameter_count(),
            cfg.epochs,
            cfg.batch_size,
            cfg.learning_rate,
            cfg.lr_decay,
            cfg.weight_decay,
            if cfg.augment.is_some() { "ligado" } else { "desligado" },
            xt.rows,
            xv.rows,
            test_samples.len()
        ),
    )?;

    let started = Instant::now();
    let mut io_err = Ok(());
    let result = train_samples(cfg, &train_set, (&xv, &yv), |h, total| {
        let line = format!(
            "[INFO] Época {}/{} - loss {:.4} - acc {:.2}% - val_loss {:.4} - val_acc {:.2}% - lr {:.6} - {}ms\n",
            h.epoch,
            total,
            h.train_loss,
            h.train_acc * 100.0,
            h.val_loss,
            h.val_acc * 100.0,
            h.lr,
            h.millis
        );
        if io_err.is_ok() {
            io_err = w(out, &line);
        }
    });
    io_err?;
    let seconds = started.elapsed().as_secs_f32();
    let model = result.model;
    w(
        out,
        &format!(
            "\n[INFO] Treinamento completo em {seconds:.1}s — melhor época {} {}\n",
            result.best_epoch,
            if result.stopped_early { "(early stopping)" } else { "" }
        ),
    )?;

    let (train_loss, train_acc) = evaluate_loss(&model, &xt, &yt);
    let (val_loss, val_acc) = evaluate_loss(&model, &xv, &yv);
    let test_eval = (!test_samples.is_empty()).then(|| evaluate(&model, &test_samples));

    std::fs::create_dir_all(&a.out).map_err(|e| e.to_string())?;
    model.save(a.out.join("model.json")).map_err(|e| e.to_string())?;
    write_file(&a.out.join("training_log.csv"), &history_csv(&result.history))?;
    write_file(
        &a.out.join("learning_curve.svg"),
        &learning_curve_svg(&result.history, result.best_epoch),
    )?;

    let manifest: Value = std::fs::read_to_string(a.data.join("manifest.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(Value::Null);
    let mut m = Map::new();
    m.insert("architecture".into(), json!(model.architecture()));
    m.insert("layer_sizes".into(), json!(model.layer_sizes()));
    m.insert("parameters".into(), json!(model.parameter_count()));
    m.insert("classes".into(), json!(["circle", "square", "triangle"]));
    m.insert("seed".into(), json!(cfg.seed));
    m.insert("trained_at".into(), json!(now_iso8601()));
    m.insert("epochs_run".into(), json!(result.history.len()));
    m.insert("best_epoch".into(), json!(result.best_epoch));
    m.insert("stopped_early".into(), json!(result.stopped_early));
    m.insert("training_seconds".into(), json!(round4(seconds)));
    m.insert(
        "hyperparameters".into(),
        json!({
            "optimizer": "adam",
            "learning_rate": f32_json(cfg.learning_rate),
            "lr_decay_per_epoch": f32_json(cfg.lr_decay),
            "weight_decay": f32_json(cfg.weight_decay),
            "batch_size": cfg.batch_size,
            "max_epochs": cfg.epochs,
            "patience": cfg.patience,
            "hidden": cfg.hidden,
            "init": "he_normal",
            "augmentation": cfg.augment.map(|a| json!({
                "prob": f32_json(a.prob),
                "rotate_deg": f32_json(a.rotate_deg),
                "scale_jitter": f32_json(a.scale_jitter),
                "shear": f32_json(a.shear),
                "truncate_prob": f32_json(a.truncate_prob),
                "min_completion": f32_json(a.min_completion),
            })),
            "loss": "softmax_cross_entropy",
        }),
    );
    m.insert(
        "dataset".into(),
        json!({
            "train_size": xt.rows,
            "val_size": xv.rows,
            "test_size": test_samples.len(),
            "generator_version": manifest.get("generator_version"),
            "data_seed": manifest.get("seed"),
            "checksums": manifest.get("splits").map(|s| {
                s.as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v["checksum_fnv1a64"].clone())).collect::<Map<_, _>>())
            }),
        }),
    );
    m.insert("train_accuracy".into(), json!(round4(train_acc)));
    m.insert("train_loss".into(), json!(round4(train_loss)));
    m.insert("val_accuracy".into(), json!(round4(val_acc)));
    m.insert("val_loss".into(), json!(round4(val_loss)));
    let mut summary = Map::new();
    summary.insert("train_accuracy".into(), json!(round4(train_acc)));
    summary.insert("val_accuracy".into(), json!(round4(val_acc)));
    if let Some(e) = &test_eval {
        insert_eval(&mut m, e);
        summary.insert("test_accuracy".into(), json!(round4(e.accuracy)));
        summary.insert("complete_accuracy".into(), json!(round4(e.complete_accuracy)));
        summary.insert("by_completion".into(), rounded_map(&e.by_completion));
        summary.insert(
            "early_guess_mean_completion".into(),
            json!(e.early_guess.mean_completion),
        );
        write_file(
            &a.out.join("confusion_matrix.svg"),
            &confusion_matrix_svg(
                &e.confusion_matrix,
                &format!("Matriz de confusão — teste ({} amostras)", e.samples),
            ),
        )?;
        w(out, &eval_summary(e))?;
    }
    // Resumo aninhado no formato esperado por GET /api/model (docs/CONTRACTS.md).
    m.insert("metrics".into(), Value::Object(summary));
    let metrics = Value::Object(m);
    write_file(
        &a.out.join("metrics.json"),
        &(serde_json::to_string_pretty(&metrics).map_err(|e| e.to_string())? + "\n"),
    )?;
    w(out, &format!("[INFO] Artefatos salvos em {}\n", a.out.display()))?;
    Ok(metrics)
}

/// f32 → JSON pela representação decimal mais curta (`0.001`, não `0.0010000000474974513`).
fn f32_json(v: f32) -> Value {
    json!(v.to_string().parse::<f64>().unwrap_or(0.0))
}

fn rounded_map(m: &std::collections::BTreeMap<String, f32>) -> Value {
    Value::Object(m.iter().map(|(k, v)| (k.clone(), json!(round4(*v)))).collect())
}

fn insert_eval(m: &mut Map<String, Value>, e: &Evaluation) {
    m.insert("test_accuracy".into(), json!(round4(e.accuracy)));
    m.insert("test_loss".into(), json!(round4(e.loss)));
    m.insert("complete_accuracy".into(), json!(round4(e.complete_accuracy)));
    let per_class: Map<String, Value> = e
        .per_class
        .iter()
        .map(|(k, c)| {
            (
                k.clone(),
                json!({
                    "precision": round4(c.precision),
                    "recall": round4(c.recall),
                    "f1": round4(c.f1),
                    "support": c.support,
                }),
            )
        })
        .collect();
    m.insert("per_class".into(), Value::Object(per_class));
    m.insert("confusion_matrix".into(), json!(e.confusion_matrix));
    m.insert("by_completion".into(), rounded_map(&e.by_completion));
    m.insert("by_completion_counts".into(), json!(e.by_completion_counts));
    m.insert("early_guess".into(), json!(e.early_guess));
}

/// Resumo legível de uma avaliação.
pub fn eval_summary(e: &Evaluation) -> String {
    let mut s = format!(
        "[INFO] Teste: acc {:.2}% - loss {:.4} - formas completas {:.2}%\n",
        e.accuracy * 100.0,
        e.loss,
        e.complete_accuracy * 100.0
    );
    for (k, v) in &e.by_completion {
        s += &format!(
            "[INFO]   completion {k}: {:.2}% (n={})\n",
            v * 100.0,
            e.by_completion_counts[k]
        );
    }
    s += &format!(
        "[INFO] Palpite precoce: correto e estável a partir de {:.1}% do desenho em média (mediana {:.0}%, {} formas, {} nunca estáveis)\n",
        e.early_guess.mean_completion * 100.0,
        e.early_guess.median_completion * 100.0,
        e.early_guess.shapes,
        e.early_guess.never_stable
    );
    s
}

fn run_evaluate(a: &EvaluateArgs, out: &mut dyn Write) -> Result<(), String> {
    let model = Model::load(&a.model).map_err(|e| format!("{}: {e}", a.model.display()))?;
    let samples = load_split(&a.data)?.samples;
    w(
        out,
        &format!(
            "[INFO] Avaliando {} ({}) em {} amostras de {}\n",
            a.model.display(),
            model.architecture(),
            samples.len(),
            a.data.display()
        ),
    )?;
    let e = evaluate(&model, &samples);
    w(out, &eval_summary(&e))?;
    let mut m = Map::new();
    insert_eval(&mut m, &e);
    let json = serde_json::to_string_pretty(&Value::Object(m)).map_err(|e| e.to_string())? + "\n";
    match &a.out {
        Some(path) => {
            write_file(path, &json)?;
            w(out, &format!("[INFO] Relatório salvo em {}\n", path.display()))
        }
        None => w(out, &json),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn parse_defaults_and_flags() {
        assert_eq!(parse_args(&[]).unwrap(), Command::Help);
        assert_eq!(parse_args(&args("--help")).unwrap(), Command::Help);
        match parse_args(&args(
            "generate --seed 7 --out x --train-size 30 --val-size 6 --test-size 9",
        ))
        .unwrap()
        {
            Command::Generate(g) => {
                assert_eq!(g.out, PathBuf::from("x"));
                assert_eq!(
                    (
                        g.config.seed,
                        g.config.train_size,
                        g.config.val_size,
                        g.config.test_size
                    ),
                    (7, 30, 6, 9)
                );
            }
            c => panic!("{c:?}"),
        }
        match parse_args(&args(
            "train --data d --seed 3 --out o --epochs 5 --batch-size 8 --lr 0.01 --lr-decay 0.9 --weight-decay 0 --patience 2 --hidden 32,16 --train-size 50 --augment off",
        ))
        .unwrap()
        {
            Command::Train(t) => {
                assert_eq!(t.data, PathBuf::from("d"));
                assert_eq!(t.config.hidden, vec![32, 16]);
                assert_eq!(t.config.epochs, 5);
                assert_eq!(t.config.learning_rate, 0.01);
                assert_eq!(t.train_size, Some(50));
                assert_eq!(t.config.patience, 2);
                assert_eq!(t.config.augment, None);
            }
            c => panic!("{c:?}"),
        }
        match parse_args(&args("evaluate")).unwrap() {
            Command::Evaluate(e) => {
                assert_eq!(e.model, PathBuf::from("models/model.json"));
                assert_eq!(e.out, None);
            }
            c => panic!("{c:?}"),
        }
    }

    #[test]
    fn rounding_for_json() {
        assert_eq!(serde_json::json!(round4(0.857_1)).to_string(), "0.8571");
        assert_eq!(f32_json(0.001).to_string(), "0.001");
    }

    #[test]
    fn parse_errors() {
        for bad in [
            "fly",
            "generate --seed",
            "generate --seed abc",
            "generate --bogus 1",
            "train --epochs 0",
            "train --hidden 32,x",
            "train --augment maybe",
            "evaluate --model",
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn main_with_args_codes() {
        let (mut o, mut e) = (Vec::new(), Vec::new());
        assert_eq!(main_with_args(&args("help"), &mut o, &mut e), 0);
        assert!(String::from_utf8(o).unwrap().contains("USO"));
        let (mut o, mut e) = (Vec::new(), Vec::new());
        assert_eq!(main_with_args(&args("nope"), &mut o, &mut e), 2);
        assert!(String::from_utf8(e).unwrap().contains("comando desconhecido"));
        let (mut o, mut e) = (Vec::new(), Vec::new());
        assert_eq!(
            main_with_args(&args("evaluate --model /nao/existe.json"), &mut o, &mut e),
            2
        );
    }
}
