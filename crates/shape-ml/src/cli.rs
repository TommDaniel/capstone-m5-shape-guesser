//! CLI `shape-ml` — parsing de argumentos escrito à mão (testável) e execução.
//!
//! ```text
//! shape-ml generate --seed 42 --out data/
//! shape-ml train    --data data/ --seed 42 --out models/
//! shape-ml evaluate --model models/model.json --data data/test.json
//! shape-ml tune     --data data/ --trials 30 --seed 42 --out models/tuning/
//! shape-ml seeds    --data data/ --seeds 1,2,3,4,5 --out models/seeds/
//! shape-ml ablate   --data data/ --seed 42 --out models/ablation/
//! shape-ml robustness --model models/model.json --out models/robustness.json
//! ```

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Map, Value, json};

use crate::data::augment::AugmentConfig;
use crate::data::dataset::{GenerateConfig, generate_all, load_split, split_path, to_matrix};
use crate::data::geometry::generator::Sample;
use crate::model::Model;
use crate::training::experiments::{
    ExperimentData, RunResult, SearchSpace, ablation_configs, ablation_csv, ablation_multiseed_csv,
    ablation_multiseed_summary, ablation_summary, config_json, default_threads, hidden_str, run_parallel, run_trials,
    search_svg, seed_configs, seeds_csv, seeds_summary, train_and_test, trial_configs, trials_csv, tuning_summary,
};
use crate::training::metrics::{Evaluation, evaluate, round4};
use crate::training::report::{confusion_matrix_svg, learning_curve_svg};
use crate::training::robustness::{robustness_json, robustness_svg, robustness_table, run_robustness};
use crate::training::trainer::{TrainConfig, evaluate_loss, history_csv, train_samples};
use crate::utils::time::now_iso8601;

pub const USAGE: &str = "\
shape-ml — classificador de formas do zero (círculo / quadrado / triângulo)

USO:
  shape-ml generate [--seed N] [--out DIR] [--train-size N] [--val-size N] [--test-size N]
  shape-ml train    [--data DIR] [--seed N] [--out DIR] [--tuning FILE] [TREINO...]
  shape-ml evaluate [--model FILE] [--data FILE] [--out FILE]
  shape-ml tune     [--data DIR] [--trials N] [--seed N] [--out DIR] [--threads N] [TREINO...]
  shape-ml seeds    [--data DIR] [--seeds 1,2,3] [--out DIR] [--threads N] [TREINO...]
  shape-ml ablate   [--data DIR] [--seed N | --seeds 42,1,2] [--out DIR] [--threads N] [TREINO...]
  shape-ml robustness [--model FILE] [--out FILE.json] [--seed N] [--samples N]
  shape-ml help

TREINO (flags de hiperparâmetros, aceitas por train/tune/seeds/ablate):
  [--epochs N] [--batch-size N] [--lr F] [--lr-decay F] [--weight-decay F]
  [--dropout F] [--patience N] [--hidden 128,64] [--augment on|off]
  [--early-stopping on|off] [--train-size N]

tune: busca aleatória; trial 0 = config manual; pontua só na validação (não lê test.json).
seeds/ablate: partem da config final (padrão do train) e reportam validação e teste.
robustness: v1 (classify) × v2 (classify_board) em cenários à mão; grava .json e .svg.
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
    /// `summary.json` da busca (padrão: `<out>/tuning/summary.json`, se existir).
    pub tuning: Option<PathBuf>,
}

/// Argumentos de `tune`, `seeds` e `ablate`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentArgs {
    pub data: PathBuf,
    pub out: PathBuf,
    /// Config base (tune: a manual; seeds/ablate: a final), já com as flags aplicadas.
    pub config: TrainConfig,
    pub train_size: Option<usize>,
    pub threads: usize,
    /// Só `tune`: nº de trials sorteados.
    pub trials: usize,
    /// Só `seeds`.
    pub seeds: Vec<u64>,
}

/// Argumentos de `evaluate`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluateArgs {
    pub model: PathBuf,
    pub data: PathBuf,
    pub out: Option<PathBuf>,
}

/// Argumentos de `robustness`.
#[derive(Debug, Clone, PartialEq)]
pub struct RobustnessArgs {
    pub model: PathBuf,
    /// Relatório JSON; o SVG vai ao lado, com a extensão trocada.
    pub out: PathBuf,
    pub seed: u64,
    /// Desenhos por classe e cenário.
    pub samples: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    Generate(GenerateArgs),
    Train(TrainArgs),
    Evaluate(EvaluateArgs),
    Tune(ExperimentArgs),
    Seeds(ExperimentArgs),
    Ablate(ExperimentArgs),
    Robustness(RobustnessArgs),
    Help,
}

/// Flags de hiperparâmetros compartilhadas por train/tune/seeds/ablate.
const TRAIN_FLAGS: [&str; 11] = [
    "--epochs",
    "--batch-size",
    "--lr",
    "--lr-decay",
    "--weight-decay",
    "--dropout",
    "--patience",
    "--hidden",
    "--augment",
    "--early-stopping",
    "--train-size",
];

fn on_off(flag: &str, v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(format!("{flag} espera on|off, veio {v}")),
    }
}

/// Aplica uma flag de [`TRAIN_FLAGS`] à config.
fn apply_train_flag(cfg: &mut TrainConfig, train_size: &mut Option<usize>, f: &str, v: &str) -> Result<(), String> {
    match f {
        "--epochs" => cfg.epochs = positive(f, v)?,
        "--batch-size" => cfg.batch_size = positive(f, v)?,
        "--lr" => cfg.learning_rate = num(f, v)?,
        "--lr-decay" => cfg.lr_decay = num(f, v)?,
        "--weight-decay" => cfg.weight_decay = num(f, v)?,
        "--dropout" => {
            let p: f32 = num(f, v)?;
            if !(0.0..1.0).contains(&p) {
                return Err(format!("--dropout deve estar em [0, 1), veio {v}"));
            }
            cfg.dropout = p;
        }
        "--patience" => cfg.patience = positive(f, v)?,
        "--hidden" => cfg.hidden = v.split(',').map(|s| positive(f, s.trim())).collect::<Result<_, _>>()?,
        "--augment" => cfg.augment = on_off(f, v)?.then(AugmentConfig::default),
        "--early-stopping" => cfg.early_stopping = on_off(f, v)?,
        _ => *train_size = Some(positive(f, v)?),
    }
    Ok(())
}

fn parse_experiment(rest: &[String], extra: &[&str], base: TrainConfig, out: &str) -> Result<ExperimentArgs, String> {
    let mut a = ExperimentArgs {
        data: PathBuf::from("data"),
        out: PathBuf::from(out),
        config: base,
        train_size: None,
        threads: default_threads(),
        trials: 30,
        seeds: vec![1, 2, 3, 4, 5],
    };
    let mut allowed = vec!["--data", "--out", "--threads"];
    allowed.extend(extra);
    allowed.extend(TRAIN_FLAGS);
    for (f, v) in flag_pairs(rest, &allowed)? {
        match f {
            "--data" => a.data = PathBuf::from(v),
            "--out" => a.out = PathBuf::from(v),
            "--threads" => a.threads = positive(f, v)?,
            "--trials" => a.trials = positive(f, v)?,
            "--seed" => a.config.seed = num(f, v)?,
            "--seeds" => {
                a.seeds = v.split(',').map(|s| num(f, s.trim())).collect::<Result<_, _>>()?;
            }
            _ => apply_train_flag(&mut a.config, &mut a.train_size, f, v)?,
        }
    }
    Ok(a)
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
                tuning: None,
            };
            let mut allowed = vec!["--data", "--seed", "--out", "--tuning"];
            allowed.extend(TRAIN_FLAGS);
            for (f, v) in flag_pairs(rest, &allowed)? {
                match f {
                    "--data" => a.data = PathBuf::from(v),
                    "--seed" => a.config.seed = num(f, v)?,
                    "--out" => a.out = PathBuf::from(v),
                    "--tuning" => a.tuning = Some(PathBuf::from(v)),
                    _ => apply_train_flag(&mut a.config, &mut a.train_size, f, v)?,
                }
            }
            Ok(Command::Train(a))
        }
        "tune" => Ok(Command::Tune(parse_experiment(
            rest,
            &["--trials", "--seed"],
            TrainConfig::hand_picked(),
            "models/tuning",
        )?)),
        "seeds" => Ok(Command::Seeds(parse_experiment(
            rest,
            &["--seeds"],
            TrainConfig::default(),
            "models/seeds",
        )?)),
        "ablate" => {
            let mut a = parse_experiment(rest, &["--seed", "--seeds"], TrainConfig::default(), "models/ablation")?;
            // Sem --seeds: uma única seed (a de --seed, padrão 42).
            if !rest.iter().any(|f| f == "--seeds") {
                a.seeds = vec![a.config.seed];
            }
            Ok(Command::Ablate(a))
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
        "robustness" => {
            let mut a = RobustnessArgs {
                model: PathBuf::from("models/model.json"),
                out: PathBuf::from("models/robustness.json"),
                seed: 7,
                samples: 100,
            };
            for (f, v) in flag_pairs(rest, &["--model", "--out", "--seed", "--samples"])? {
                match f {
                    "--model" => a.model = PathBuf::from(v),
                    "--out" => a.out = PathBuf::from(v),
                    "--seed" => a.seed = num(f, v)?,
                    _ => a.samples = positive(f, v)?,
                }
            }
            Ok(Command::Robustness(a))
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
        Command::Tune(a) => run_tune(a, out).map(|_| ()),
        Command::Seeds(a) => run_seeds(a, out).map(|_| ()),
        Command::Ablate(a) => run_ablate(a, out).map(|_| ()),
        Command::Robustness(a) => run_robustness_cmd(a, out),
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
            "\n[INFO] Iniciando treinamento...\n[INFO] Arquitetura: {}\n[INFO] Parâmetros: {}\n[INFO] Épocas (máx.): {}\n[INFO] Batch size: {}\n[INFO] Learning rate: {} (decaimento {}/época), weight decay {}, dropout {}\n[INFO] Aumento de dados: {}\n[INFO] Amostras: treino {} / validação {} / teste {}\n\n",
            arch.architecture(),
            arch.parameter_count(),
            cfg.epochs,
            cfg.batch_size,
            cfg.learning_rate,
            cfg.lr_decay,
            cfg.weight_decay,
            cfg.dropout,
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
    let mut hyper = config_json(cfg);
    if let Value::Object(h) = &mut hyper {
        h.remove("seed");
        h.insert("loss".into(), json!("softmax_cross_entropy"));
    }
    m.insert("hyperparameters".into(), hyper);
    m.insert("config".into(), config_json(cfg));
    let tuning_path = a
        .tuning
        .clone()
        .unwrap_or_else(|| a.out.join("tuning").join("summary.json"));
    if let Some(t) = std::fs::read_to_string(&tuning_path)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
    {
        let best_cfg = t["best"]["config"].clone();
        let mine = config_json(cfg);
        let same = best_cfg.as_object().is_some_and(|b| {
            b.iter()
                .filter(|(k, _)| k.as_str() != "seed")
                .all(|(k, v)| mine.get(k) == Some(v))
        });
        m.insert(
            "tuning".into(),
            json!({
                "summary": tuning_path.display().to_string(),
                "best_trial": t["best"]["trial"],
                "best_is_baseline": t["best"]["is_baseline"],
                "selection_metric": t["selection_metric"],
                "trials": t["trials"],
                "config_matches_best": same,
            }),
        );
    }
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

/// Carrega treino (opcionalmente truncado), validação e — se `with_test` — teste.
fn load_experiment_splits(a: &ExperimentArgs, with_test: bool) -> Result<[Vec<Sample>; 3], String> {
    let mut train = load_samples(&a.data, "train")?;
    if let Some(n) = a.train_size {
        train.truncate(n);
    }
    let val = load_samples(&a.data, "val")?;
    let test = if with_test {
        load_samples(&a.data, "test")?
    } else {
        Vec::new()
    };
    if train.is_empty() || val.is_empty() {
        return Err("treino e validação não podem ser vazios".into());
    }
    Ok([train, val, test])
}

fn write_json(path: &Path, v: &Value) -> Result<(), String> {
    write_file(
        path,
        &(serde_json::to_string_pretty(v).map_err(|e| e.to_string())? + "\n"),
    )
}

fn create_dir(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))
}

/// `tune`: busca aleatória. **Não lê `test.json`** — a escolha usa só a validação.
pub fn run_tune(a: &ExperimentArgs, out: &mut dyn Write) -> Result<Value, String> {
    let [train, val, _] = load_experiment_splits(a, false)?;
    let space = SearchSpace::default();
    let configs = trial_configs(&space, &a.config, a.trials, a.config.seed);
    w(
        out,
        &format!(
            "[INFO] Busca aleatória: {} trials + trial 0 (config manual), seed {}, {} threads, até {} épocas (paciência {})\n[INFO] Pontuação: perda de validação ({} amostras). O teste não é carregado.\n",
            a.trials,
            a.config.seed,
            a.threads,
            a.config.epochs,
            a.config.patience,
            val.len()
        ),
    )?;
    let data = ExperimentData::new(&train, &val, &[]);
    let started = Instant::now();
    let trials = run_trials(&data, &configs, a.threads, &|t| {
        eprintln!(
            "[INFO] trial {:>2}: val_loss {:.4} val_acc {:.2}% (0.2-0.4: {:.2}%) — {} lr {} wd {} dropout {} batch {} decay {} — {} épocas, {:.1}s",
            t.trial,
            t.best_val_loss,
            t.val.accuracy * 100.0,
            t.val.hard_bucket() * 100.0,
            hidden_str(&t.config.hidden),
            t.config.learning_rate,
            t.config.weight_decay,
            t.config.dropout,
            t.config.batch_size,
            t.config.lr_decay,
            t.epochs_run,
            t.seconds
        );
    });
    let total = started.elapsed().as_secs_f32();
    let summary = tuning_summary(&trials, &space, a.config.seed, a.threads, total);
    create_dir(&a.out)?;
    write_file(&a.out.join("trials.csv"), &trials_csv(&trials))?;
    write_json(&a.out.join("summary.json"), &summary)?;
    write_file(&a.out.join("search.svg"), &search_svg(&trials))?;
    w(
        out,
        &format!(
            "[INFO] Busca concluída em {total:.1}s. Melhor: trial {} (val_loss {}, val_acc {}). Manual (trial 0): val_loss {}, val_acc {}\n[INFO] Reproduzir: {}\n[INFO] Artefatos salvos em {}\n",
            summary["best"]["trial"],
            summary["best"]["metrics"]["best_val_loss"],
            summary["best"]["metrics"]["val_accuracy"],
            summary["baseline"]["best_val_loss"],
            summary["baseline"]["val_accuracy"],
            summary["best"]["train_command"].as_str().unwrap_or_default(),
            a.out.display()
        ),
    )?;
    Ok(summary)
}

/// `seeds`: a config final com várias seeds de treino → média ± desvio no teste.
pub fn run_seeds(a: &ExperimentArgs, out: &mut dyn Write) -> Result<Value, String> {
    if a.seeds.is_empty() {
        return Err("--seeds vazio".into());
    }
    let [train, val, test] = load_experiment_splits(a, true)?;
    let configs = seed_configs(&a.config, &a.seeds);
    w(
        out,
        &format!(
            "[INFO] Robustez: {} seeds {:?}, {} threads\n",
            configs.len(),
            a.seeds,
            a.threads
        ),
    )?;
    let data = ExperimentData::new(&train, &val, &test);
    let started = Instant::now();
    let runs = run_parallel(configs.len(), a.threads, |i| {
        let r = train_and_test(&data, &format!("seed {}", configs[i].seed), "", &configs[i]);
        eprintln!(
            "[INFO] seed {}: test_acc {:.2}% val_acc {:.2}% ({} épocas, {:.1}s)",
            r.config.seed,
            r.test_accuracy * 100.0,
            r.val.accuracy * 100.0,
            r.epochs_run,
            r.seconds
        );
        r
    });
    let summary = seeds_summary(&runs, &a.config, started.elapsed().as_secs_f32());
    create_dir(&a.out)?;
    write_file(&a.out.join("seeds.csv"), &seeds_csv(&runs))?;
    write_json(&a.out.join("summary.json"), &summary)?;
    w(
        out,
        &format!(
            "[INFO] Teste: {} ± {} | 0.2-0.4: {} ± {} | palpite precoce: {} ± {}\n[INFO] Artefatos salvos em {}\n",
            summary["test_accuracy"]["mean"],
            summary["test_accuracy"]["std"],
            summary["by_completion"]["0.2-0.4"]["mean"],
            summary["by_completion"]["0.2-0.4"]["std"],
            summary["early_guess_mean_completion"]["mean"],
            summary["early_guess_mean_completion"]["std"],
            a.out.display()
        ),
    )?;
    Ok(summary)
}

/// `ablate`: tira uma técnica de cada vez da config final. Com várias `--seeds`, cada
/// variante roda com cada seed e o `results.csv` traz média ± desvio.
pub fn run_ablate(a: &ExperimentArgs, out: &mut dyn Write) -> Result<Value, String> {
    if a.seeds.is_empty() {
        return Err("--seeds vazio".into());
    }
    let [train, val, test] = load_experiment_splits(a, true)?;
    let variants = ablation_configs(&a.config);
    let jobs: Vec<(usize, TrainConfig)> = variants
        .iter()
        .enumerate()
        .flat_map(|(v, (_, _, cfg))| seed_configs(cfg, &a.seeds).into_iter().map(move |c| (v, c)))
        .collect();
    w(
        out,
        &format!(
            "[INFO] Ablação: {} variantes × seeds {:?} = {} treinos, {} threads\n",
            variants.len(),
            a.seeds,
            jobs.len(),
            a.threads
        ),
    )?;
    let data = ExperimentData::new(&train, &val, &test);
    let started = Instant::now();
    let runs = run_parallel(jobs.len(), a.threads, |i| {
        let (v, cfg) = &jobs[i];
        let (name, desc, _) = &variants[*v];
        let r = train_and_test(&data, name, desc, cfg);
        eprintln!(
            "[INFO] {name} (seed {}): val_acc {:.2}% test_acc {:.2}% ({} épocas, {:.1}s)",
            cfg.seed,
            r.val.accuracy * 100.0,
            r.test_accuracy * 100.0,
            r.epochs_run,
            r.seconds
        );
        r
    });
    let total = started.elapsed().as_secs_f32();
    create_dir(&a.out)?;
    let (csv, summary) = if a.seeds.len() == 1 {
        (ablation_csv(&runs), ablation_summary(&runs, total))
    } else {
        let groups: Vec<Vec<RunResult>> = (0..variants.len())
            .map(|v| {
                runs.iter()
                    .zip(&jobs)
                    .filter(|(_, j)| j.0 == v)
                    .map(|(r, _)| r.clone())
                    .collect()
            })
            .collect();
        write_file(&a.out.join("runs.csv"), &ablation_csv(&runs))?;
        (
            ablation_multiseed_csv(&groups),
            ablation_multiseed_summary(&groups, &a.seeds, total),
        )
    };
    write_file(&a.out.join("results.csv"), &csv)?;
    write_json(&a.out.join("summary.json"), &summary)?;
    w(out, &csv)?;
    w(out, &format!("[INFO] Artefatos salvos em {}\n", a.out.display()))?;
    Ok(summary)
}

/// `robustness`: v1 × v2 nos cenários de [`crate::training::robustness`].
fn run_robustness_cmd(a: &RobustnessArgs, out: &mut dyn Write) -> Result<(), String> {
    let model = Model::load(&a.model).map_err(|e| format!("{}: {e}", a.model.display()))?;
    w(
        out,
        &format!(
            "[INFO] Robustez: {} desenhos por classe e cenário, seed {}\n",
            a.samples, a.seed
        ),
    )?;
    let results = run_robustness(&model, a.seed, a.samples);
    if let Some(dir) = a.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        create_dir(dir)?;
    }
    write_json(
        &a.out,
        &robustness_json(&results, &a.model.display().to_string(), a.seed, a.samples),
    )?;
    let svg = a.out.with_extension("svg");
    write_file(&svg, &robustness_svg(&results))?;
    w(out, &robustness_table(&results))?;
    w(
        out,
        &format!("[INFO] Relatório salvo em {} e {}\n", a.out.display(), svg.display()),
    )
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
    use crate::training::experiments::f32_json;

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
    fn parse_new_training_flags_and_experiments() {
        match parse_args(&args("train --dropout 0.3 --early-stopping off --tuning t.json")).unwrap() {
            Command::Train(t) => {
                assert_eq!(t.config.dropout, 0.3);
                assert!(!t.config.early_stopping);
                assert_eq!(t.tuning, Some(PathBuf::from("t.json")));
                assert_eq!(t.config.hidden, vec![256, 64]);
            }
            c => panic!("{c:?}"),
        }
        match parse_args(&args(
            "tune --data d --trials 7 --seed 3 --out o --threads 2 --epochs 9 --augment off",
        ))
        .unwrap()
        {
            Command::Tune(t) => {
                assert_eq!((t.trials, t.config.seed, t.threads, t.config.epochs), (7, 3, 2, 9));
                assert_eq!(t.out, PathBuf::from("o"));
                assert_eq!(t.config.augment, None);
                // Base da busca = config manual.
                assert_eq!(t.config.hidden, vec![128, 64]);
            }
            c => panic!("{c:?}"),
        }
        match parse_args(&args("tune")).unwrap() {
            Command::Tune(t) => {
                assert_eq!((t.trials, t.out.clone()), (30, PathBuf::from("models/tuning")));
                assert!(t.threads >= 1);
            }
            c => panic!("{c:?}"),
        }
        match parse_args(&args("seeds --seeds 4,5 --hidden 8 --train-size 20")).unwrap() {
            Command::Seeds(t) => {
                assert_eq!(t.seeds, vec![4, 5]);
                assert_eq!(
                    t.config,
                    TrainConfig {
                        hidden: vec![8],
                        ..TrainConfig::default()
                    }
                );
                assert_eq!(t.train_size, Some(20));
            }
            c => panic!("{c:?}"),
        }
        match parse_args(&args("seeds")).unwrap() {
            Command::Seeds(t) => assert_eq!(t.seeds, vec![1, 2, 3, 4, 5]),
            c => panic!("{c:?}"),
        }
        match parse_args(&args("ablate --seed 7")).unwrap() {
            Command::Ablate(t) => {
                assert_eq!(t.seeds, vec![7]);
                assert_eq!(t.out, PathBuf::from("models/ablation"));
            }
            c => panic!("{c:?}"),
        }
        match parse_args(&args("ablate --seeds 1,2")).unwrap() {
            Command::Ablate(t) => assert_eq!(t.seeds, vec![1, 2]),
            c => panic!("{c:?}"),
        }
    }

    #[test]
    fn parse_and_run_robustness() {
        match parse_args(&args("robustness")).unwrap() {
            Command::Robustness(r) => {
                assert_eq!(r.out, PathBuf::from("models/robustness.json"));
                assert_eq!((r.seed, r.samples), (7, 100));
            }
            c => panic!("{c:?}"),
        }
        let dir = std::env::temp_dir().join(format!("shape-ml-robustness-{}", std::process::id()));
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/model.json");
        let cmd = parse_args(&args(&format!(
            "robustness --model {model} --out {}/r.json --seed 3 --samples 2",
            dir.display()
        )))
        .unwrap();
        let mut o = Vec::new();
        run(&cmd, &mut o).unwrap();
        assert!(String::from_utf8(o).unwrap().contains("três formas"));
        let j: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("r.json")).unwrap()).unwrap();
        assert_eq!(j["samples_per_class"], 2);
        assert!(std::fs::read_to_string(dir.join("r.svg")).unwrap().starts_with("<svg"));
        let _ = std::fs::remove_dir_all(&dir);
        let bad = parse_args(&args("robustness --model /nao/existe.json")).unwrap();
        assert!(run(&bad, &mut Vec::new()).is_err());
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
            "train --dropout 1",
            "train --dropout -0.1",
            "train --early-stopping maybe",
            "tune --seeds 1",
            "tune --trials 0",
            "seeds --seeds 1,x",
            "seeds --seed 1",
            "ablate --trials 3",
            "ablate --threads 0",
            "robustness --samples 0",
            "robustness --data x",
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
