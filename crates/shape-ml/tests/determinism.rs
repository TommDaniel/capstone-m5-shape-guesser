//! Prova de reprodutibilidade: mesmo seed ⇒ mesmo dataset e mesmos pesos, byte a byte.
//! Também exercita a CLI de ponta a ponta (generate → train → evaluate) numa config minúscula.

use std::fs;
use std::path::{Path, PathBuf};

use shape_ml::cli::main_with_args;
use shape_ml::{Model, Point, classify};

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("shape_ml_it_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    d
}

fn run(cmd: String) -> (i32, String) {
    let args: Vec<String> = cmd.split_whitespace().map(String::from).collect();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = main_with_args(&args, &mut out, &mut err);
    let mut text = String::from_utf8(out).unwrap();
    text += &String::from_utf8(err).unwrap();
    (code, text)
}

fn pipeline(root: &Path) -> (Vec<u8>, Vec<u8>, String) {
    let data = root.join("data");
    let models = root.join("models");
    let (c, out) = run(format!(
        "generate --seed 9 --out {} --train-size 90 --val-size 30 --test-size 30",
        data.display()
    ));
    assert_eq!(c, 0, "{out}");
    let (c, out) = run(format!(
        "train --data {} --seed 9 --out {} --epochs 3 --batch-size 16 --hidden 12 --patience 5",
        data.display(),
        models.display()
    ));
    assert_eq!(c, 0, "{out}");
    assert!(out.contains("[INFO] Época 3/3"), "{out}");
    (
        fs::read(data.join("train.json")).unwrap(),
        fs::read(models.join("model.json")).unwrap(),
        fs::read_to_string(models.join("training_log.csv")).unwrap(),
    )
}

#[test]
fn generate_and_train_are_deterministic() {
    let (a, b) = (tmp("a"), tmp("b"));
    let ra = pipeline(&a);
    let rb = pipeline(&b);
    assert_eq!(ra.0, rb.0, "datasets diferentes com a mesma seed");
    assert_eq!(ra.1, rb.1, "pesos diferentes com a mesma seed");
    // O log só difere se perdas diferirem (tempo não entra no CSV).
    assert_eq!(ra.2, rb.2);

    // Artefatos esperados.
    for f in [
        "model.json",
        "metrics.json",
        "training_log.csv",
        "learning_curve.svg",
        "confusion_matrix.svg",
    ] {
        assert!(a.join("models").join(f).exists(), "{f}");
    }
    assert!(a.join("data/manifest.json").exists());
    let metrics: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(a.join("models/metrics.json")).unwrap()).unwrap();
    for key in [
        "architecture",
        "parameters",
        "seed",
        "trained_at",
        "epochs_run",
        "training_seconds",
        "train_accuracy",
        "val_accuracy",
        "test_accuracy",
        "test_loss",
        "per_class",
        "confusion_matrix",
        "by_completion",
        "early_guess",
        "metrics",
    ] {
        assert!(metrics.get(key).is_some(), "metrics.json sem {key}");
    }
    assert_eq!(metrics["dataset"]["train_size"], 90);

    // evaluate (stdout e --out) e o modelo carrega pela API pública.
    let model_path = a.join("models/model.json");
    let (c, out) = run(format!(
        "evaluate --model {} --data {}",
        model_path.display(),
        a.join("data/test.json").display()
    ));
    assert_eq!(c, 0, "{out}");
    assert!(out.contains("\"test_accuracy\""));
    let report = a.join("report.json");
    let (c, _) = run(format!(
        "evaluate --model {} --data {} --out {}",
        model_path.display(),
        a.join("data/val.json").display(),
        report.display()
    ));
    assert_eq!(c, 0);
    assert!(report.exists());
    let model = Model::load(&model_path).unwrap();
    let pts: Vec<Point> = (0..20)
        .map(|i| {
            let t = i as f32 / 20.0 * std::f32::consts::TAU;
            Point {
                x: t.cos() * 50.0,
                y: t.sin() * 50.0,
            }
        })
        .collect();
    assert!(classify(&model, &[pts]).is_some());

    // Treino com --train-size e sem test.json; erros de dados.
    fs::remove_file(a.join("data/test.json")).unwrap();
    let (c, out) = run(format!(
        "train --data {} --out {} --epochs 1 --hidden 4 --train-size 30",
        a.join("data").display(),
        a.join("m2").display()
    ));
    assert_eq!(c, 0, "{out}");
    assert!(!a.join("m2/confusion_matrix.svg").exists());
    let (c, _) = run(format!("train --data {}", a.join("nada").display()));
    assert_eq!(c, 2);

    fs::remove_dir_all(&a).ok();
    fs::remove_dir_all(&b).ok();
}

/// tune → train (com referência à busca) → seeds → ablate, ponta a ponta e minúsculo.
#[test]
fn tune_seeds_and_ablate_cli() {
    let root = tmp("exp");
    let data = root.join("data");
    let models = root.join("models");
    let (c, out) = run(format!(
        "generate --seed 5 --out {} --train-size 45 --val-size 15 --test-size 15",
        data.display()
    ));
    assert_eq!(c, 0, "{out}");
    let tiny = "--epochs 2 --patience 1 --hidden 6 --augment off --threads 3";
    let (c, out) = run(format!(
        "tune --data {} --trials 2 --seed 1 --out {} {tiny}",
        data.display(),
        models.join("tuning").display()
    ));
    assert_eq!(c, 0, "{out}");
    assert!(out.contains("Melhor: trial"), "{out}");
    for f in ["trials.csv", "summary.json", "search.svg"] {
        assert!(models.join("tuning").join(f).exists(), "{f}");
    }
    let summary: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(models.join("tuning/summary.json")).unwrap()).unwrap();
    assert_eq!(summary["trials"], 2);
    assert_eq!(summary["scored_on"], "validation");

    // train acha <out>/tuning/summary.json e registra a referência.
    let (c, out) = run(format!(
        "train --data {} --out {} --epochs 1 --hidden 4 --dropout 0.1",
        data.display(),
        models.display()
    ));
    assert_eq!(c, 0, "{out}");
    let metrics: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(models.join("metrics.json")).unwrap()).unwrap();
    assert_eq!(metrics["tuning"]["config_matches_best"], false);
    assert_eq!(metrics["config"]["dropout"], 0.1);
    assert_eq!(metrics["hyperparameters"]["dropout"], 0.1);
    assert!(metrics["tuning"]["best_trial"].is_number());

    let (c, out) = run(format!(
        "seeds --data {} --seeds 1,2 --out {} {tiny}",
        data.display(),
        models.join("seeds").display()
    ));
    assert_eq!(c, 0, "{out}");
    assert!(models.join("seeds/seeds.csv").exists() && models.join("seeds/summary.json").exists());

    let (c, out) = run(format!(
        "ablate --data {} --out {} {tiny}",
        data.display(),
        models.join("ablation").display()
    ));
    assert_eq!(c, 0, "{out}");
    assert!(out.contains("no_lr_decay"), "{out}");
    assert!(!models.join("ablation/runs.csv").exists());
    let (c, out) = run(format!(
        "ablate --data {} --seeds 1,2 --out {} {tiny} --train-size 30",
        data.display(),
        models.join("ablation_ms").display()
    ));
    assert_eq!(c, 0, "{out}");
    assert!(models.join("ablation_ms/runs.csv").exists());
    let ab: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(models.join("ablation_ms/summary.json")).unwrap()).unwrap();
    assert_eq!(ab["seeds"], serde_json::json!([1, 2]));

    // Erros: dados ausentes; seeds sem test.json.
    let (c, _) = run(format!("tune --data {}", root.join("nada").display()));
    assert_eq!(c, 2);
    fs::remove_file(data.join("test.json")).unwrap();
    let (c, _) = run(format!("seeds --data {} {tiny}", data.display()));
    assert_eq!(c, 2);
    fs::remove_dir_all(&root).ok();
}
