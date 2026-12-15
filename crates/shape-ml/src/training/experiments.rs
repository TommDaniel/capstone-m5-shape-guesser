//! Experimentos sistemáticos sobre o treino:
//!
//! - **busca aleatória de hiperparâmetros** (`shape-ml tune`), pontuada **só na validação**;
//! - **robustez a seeds** (`shape-ml seeds`): a config final com várias seeds → média ± desvio;
//! - **ablação** (`shape-ml ablate`): a config final tirando uma técnica de cada vez.
//!
//! Os trials rodam em paralelo com `std::thread` (um trial por thread, cada um single-thread).
//! Cada trial depende só da sua própria config e seed, então o resultado de cada um é o
//! mesmo qualquer que seja a ordem em que as threads os executam.
//!
//! ## Por que busca aleatória e não grade (Bergstra & Bengio, 2012)
//! Com o mesmo orçamento de N trials, a grade testa poucos valores distintos de cada
//! hiperparâmetro (uma grade 3×3×3 só vê 3 learning rates em 27 treinos). A busca
//! aleatória vê **N valores distintos** de cada um. Como em geral só 1–2 hiperparâmetros
//! importam de verdade (aqui, o learning rate), a busca aleatória explora muito melhor a
//! dimensão que importa e não desperdiça treinos variando as que não importam.
//!
//! ## Por que pontuar só na validação
//! Se escolhêssemos a config pelo teste, o teste viraria parte do treino (de forma
//! indireta) e a acurácia reportada ficaria otimista. O teste fica intocado até o fim para
//! continuar sendo uma estimativa **sem viés** do desempenho em dados novos.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use serde_json::{Value, json};

use super::metrics::{by_completion, evaluate, round4};
use super::trainer::{Optimizer, TrainConfig, TrainResult, train_samples};
use crate::core::init::Init;
use crate::core::loss::softmax_cross_entropy;
use crate::core::matrix::Matrix;
use crate::data::geometry::generator::Sample;
use crate::model::Model;
use crate::utils::rng::{Rng, derive_seed};
use crate::utils::xml_escape;

/// Faixa de completion mais difícil (desenhos com 20–40% do traço).
pub const HARD_BUCKET: &str = "0.2-0.4";

/// f32 → JSON pela representação decimal mais curta (`0.001`, não `0.0010000000474974513`).
pub fn f32_json(v: f32) -> Value {
    json!(v.to_string().parse::<f64>().unwrap_or(0.0))
}

/// Arredonda para 3 algarismos significativos (valores sorteados legíveis e reprodutíveis
/// pela linha de comando).
pub fn round_sig3(v: f32) -> f32 {
    format!("{v:.2e}").parse().unwrap_or(v)
}

/// `exp(U(ln lo, ln hi))`: cada ordem de grandeza tem a mesma chance.
pub fn log_uniform(rng: &mut Rng, lo: f32, hi: f32) -> f32 {
    (lo.ln() + rng.next_f32() * (hi.ln() - lo.ln())).exp()
}

/// Espaço de busca.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchSpace {
    /// Learning rate, log-uniforme.
    pub learning_rate: (f32, f32),
    pub hidden: Vec<Vec<usize>>,
    /// Weight decay, log-uniforme — ou 0 com probabilidade `weight_decay_zero_prob`.
    pub weight_decay: (f32, f32),
    pub weight_decay_zero_prob: f32,
    pub dropout: Vec<f32>,
    pub batch_size: Vec<usize>,
    pub lr_decay: Vec<f32>,
}

impl Default for SearchSpace {
    fn default() -> Self {
        SearchSpace {
            learning_rate: (3e-4, 3e-3),
            hidden: vec![vec![64, 32], vec![128, 64], vec![256, 128], vec![128], vec![256, 64]],
            weight_decay: (1e-5, 1e-3),
            weight_decay_zero_prob: 0.2,
            dropout: vec![0.0, 0.1, 0.2, 0.3],
            batch_size: vec![32, 64, 128],
            lr_decay: vec![0.9, 0.95, 1.0],
        }
    }
}

impl SearchSpace {
    /// Sorteia uma config: os campos do espaço são sorteados, o resto vem de `base`.
    pub fn sample(&self, base: &TrainConfig, rng: &mut Rng) -> TrainConfig {
        let lr = round_sig3(log_uniform(rng, self.learning_rate.0, self.learning_rate.1));
        let hidden = self.hidden[rng.below(self.hidden.len())].clone();
        let weight_decay = if rng.chance(self.weight_decay_zero_prob) {
            0.0
        } else {
            round_sig3(log_uniform(rng, self.weight_decay.0, self.weight_decay.1))
        };
        TrainConfig {
            learning_rate: lr,
            hidden,
            weight_decay,
            dropout: self.dropout[rng.below(self.dropout.len())],
            batch_size: self.batch_size[rng.below(self.batch_size.len())],
            lr_decay: self.lr_decay[rng.below(self.lr_decay.len())],
            ..base.clone()
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "learning_rate": {"distribution": "log_uniform", "low": f32_json(self.learning_rate.0), "high": f32_json(self.learning_rate.1)},
            "hidden": {"distribution": "choice", "values": self.hidden},
            "weight_decay": {"distribution": "log_uniform_or_zero", "low": f32_json(self.weight_decay.0), "high": f32_json(self.weight_decay.1), "zero_prob": f32_json(self.weight_decay_zero_prob)},
            "dropout": {"distribution": "choice", "values": self.dropout.iter().map(|&v| f32_json(v)).collect::<Vec<_>>()},
            "batch_size": {"distribution": "choice", "values": self.batch_size},
            "lr_decay": {"distribution": "choice", "values": self.lr_decay.iter().map(|&v| f32_json(v)).collect::<Vec<_>>()},
        })
    }
}

/// Lista de trials: o trial 0 é a config manual (`base`, referência); os trials
/// `1..=n` são sorteados de um único PRNG derivado de `seed` — **antes** de qualquer
/// thread começar, então a lista é sempre a mesma.
pub fn trial_configs(space: &SearchSpace, base: &TrainConfig, n: usize, seed: u64) -> Vec<TrainConfig> {
    let mut rng = Rng::new(derive_seed(seed, 777));
    let mut v = vec![base.clone()];
    v.extend((0..n).map(|_| space.sample(base, &mut rng)));
    v
}

/// Executa `f(0..n)` em até `threads` threads (fila de trabalho com contador atômico).
/// O resultado `i` sempre vem de `f(i)`, independente do escalonamento.
pub fn run_parallel<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let slots: Mutex<Vec<Option<T>>> = Mutex::new((0..n).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, n.max(1)) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= n {
                        break;
                    }
                    let r = f(i);
                    slots.lock().expect("mutex")[i] = Some(r);
                }
            });
        }
    });
    slots
        .into_inner()
        .expect("mutex")
        .into_iter()
        .map(|o| o.expect("todo trial produz resultado"))
        .collect()
}

/// Nº de threads padrão (núcleos disponíveis).
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Avaliação rápida (sem o "palpite precoce"): perda, acurácia e acurácia por completion.
#[derive(Debug, Clone, PartialEq)]
pub struct QuickEval {
    pub loss: f32,
    pub accuracy: f32,
    pub by_completion: BTreeMap<String, f32>,
}

impl QuickEval {
    pub fn hard_bucket(&self) -> f32 {
        self.by_completion.get(HARD_BUCKET).copied().unwrap_or(0.0)
    }
}

/// Um conjunto já rasterizado + completions (para avaliar várias vezes sem re-rasterizar).
pub struct EvalSet {
    pub x: Matrix,
    pub y: Vec<usize>,
    pub completions: Vec<f32>,
}

impl EvalSet {
    pub fn new(samples: &[Sample]) -> EvalSet {
        let (x, y) = crate::data::dataset::to_matrix(samples);
        EvalSet {
            x,
            y,
            completions: samples.iter().map(|s| s.completion).collect(),
        }
    }

    pub fn eval(&self, model: &Model) -> QuickEval {
        if self.y.is_empty() {
            return QuickEval {
                loss: 0.0,
                accuracy: 0.0,
                by_completion: by_completion(&[], &[]).0,
            };
        }
        let logits = model.logits(&self.x);
        let loss = softmax_cross_entropy(&logits, &self.y).0;
        let correct: Vec<bool> = logits.argmax_rows().iter().zip(&self.y).map(|(p, t)| p == t).collect();
        QuickEval {
            loss,
            accuracy: correct.iter().filter(|&&c| c).count() as f32 / correct.len() as f32,
            by_completion: by_completion(&self.completions, &correct).0,
        }
    }
}

/// Dados compartilhados (somente leitura) por todas as threads.
pub struct ExperimentData<'a> {
    pub train: &'a [Sample],
    pub val_samples: &'a [Sample],
    pub val: EvalSet,
    pub test: &'a [Sample],
}

impl<'a> ExperimentData<'a> {
    pub fn new(train: &'a [Sample], val: &'a [Sample], test: &'a [Sample]) -> Self {
        ExperimentData {
            train,
            val_samples: val,
            val: EvalSet::new(val),
            test,
        }
    }

    /// Treina uma config (single-thread) e avalia na validação.
    pub fn train(&self, cfg: &TrainConfig) -> (TrainResult, QuickEval, f32) {
        let started = Instant::now();
        let r = train_samples(cfg, self.train, (&self.val.x, &self.val.y), |_, _| {});
        let q = self.val.eval(&r.model);
        (r, q, started.elapsed().as_secs_f32())
    }
}

/// Resultado de um trial da busca.
#[derive(Debug, Clone)]
pub struct TrialResult {
    pub trial: usize,
    pub config: TrainConfig,
    pub epochs_run: usize,
    pub best_epoch: usize,
    pub best_val_loss: f32,
    pub val: QuickEval,
    pub seconds: f32,
    pub params: usize,
}

/// Roda todos os trials (em paralelo). `progress` recebe uma linha por trial concluído.
pub fn run_trials(
    data: &ExperimentData,
    configs: &[TrainConfig],
    threads: usize,
    progress: &(dyn Fn(&TrialResult) + Sync),
) -> Vec<TrialResult> {
    run_parallel(configs.len(), threads, |i| {
        let cfg = &configs[i];
        let (r, val, seconds) = data.train(cfg);
        let t = TrialResult {
            trial: i,
            config: cfg.clone(),
            epochs_run: r.history.len(),
            best_epoch: r.best_epoch,
            best_val_loss: r.best_val_loss(),
            val,
            seconds,
            params: r.model.parameter_count(),
        };
        progress(&t);
        t
    })
}

/// Índices dos trials ordenados pelo critério de seleção: **menor perda de validação**
/// (empate → maior acurácia de validação → menor id).
pub fn rank_trials(trials: &[TrialResult]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..trials.len()).collect();
    idx.sort_by(|&a, &b| {
        let (ta, tb) = (&trials[a], &trials[b]);
        ta.best_val_loss
            .total_cmp(&tb.best_val_loss)
            .then(tb.val.accuracy.total_cmp(&ta.val.accuracy))
            .then(ta.trial.cmp(&tb.trial))
    });
    idx
}

pub fn hidden_str(h: &[usize]) -> String {
    h.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("-")
}

/// Config completa em JSON (vai para `metrics.json`, `summary.json` etc.).
pub fn config_json(cfg: &TrainConfig) -> Value {
    json!({
        "seed": cfg.seed,
        "hidden": cfg.hidden,
        "max_epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "learning_rate": f32_json(cfg.learning_rate),
        "lr_decay_per_epoch": f32_json(cfg.lr_decay),
        "weight_decay": f32_json(cfg.weight_decay),
        "dropout": f32_json(cfg.dropout),
        "patience": cfg.patience,
        "early_stopping": cfg.early_stopping,
        "optimizer": cfg.optimizer.as_str(),
        "momentum": match cfg.optimizer { Optimizer::Sgd { momentum } => f32_json(momentum), Optimizer::Adam => Value::Null },
        "init": cfg.init.as_str(),
        "augmentation": cfg.augment.map(|a| json!({
            "prob": f32_json(a.prob),
            "rotate_deg": f32_json(a.rotate_deg),
            "scale_jitter": f32_json(a.scale_jitter),
            "shear": f32_json(a.shear),
            "truncate_prob": f32_json(a.truncate_prob),
            "min_completion": f32_json(a.min_completion),
        })),
    })
}

/// Mesma config ignorando a seed (para saber se o treino final usa a melhor config).
pub fn same_hyperparameters(a: &TrainConfig, b: &TrainConfig) -> bool {
    TrainConfig { seed: 0, ..a.clone() } == TrainConfig { seed: 0, ..b.clone() }
}

/// Linha de comando `train` que reproduz uma config de busca.
pub fn train_command(cfg: &TrainConfig) -> String {
    format!(
        "shape-ml train --data data/ --seed {} --out models/ --hidden {} --lr {} --lr-decay {} --weight-decay {} --dropout {} --batch-size {} --epochs {} --patience {}",
        cfg.seed,
        cfg.hidden.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","),
        cfg.learning_rate,
        cfg.lr_decay,
        cfg.weight_decay,
        cfg.dropout,
        cfg.batch_size,
        cfg.epochs,
        cfg.patience
    )
}

/// `trials.csv`.
pub fn trials_csv(trials: &[TrialResult]) -> String {
    let mut s = String::from(
        "trial,learning_rate,hidden,weight_decay,dropout,batch_size,lr_decay,epochs_run,best_epoch,best_val_loss,val_acc,val_acc_0.2-0.4,seconds,params\n",
    );
    for t in trials {
        let c = &t.config;
        s += &format!(
            "{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.2},{}\n",
            t.trial,
            c.learning_rate,
            hidden_str(&c.hidden),
            c.weight_decay,
            c.dropout,
            c.batch_size,
            c.lr_decay,
            t.epochs_run,
            t.best_epoch,
            t.best_val_loss,
            t.val.accuracy,
            t.val.hard_bucket(),
            t.seconds,
            t.params
        );
    }
    s
}

fn trial_json(t: &TrialResult) -> Value {
    json!({
        "trial": t.trial,
        "best_val_loss": round4(t.best_val_loss),
        "val_accuracy": round4(t.val.accuracy),
        "val_accuracy_0.2-0.4": round4(t.val.hard_bucket()),
        "epochs_run": t.epochs_run,
        "best_epoch": t.best_epoch,
        "seconds": round4(t.seconds),
        "params": t.params,
        "hidden": t.config.hidden,
        "learning_rate": f32_json(t.config.learning_rate),
        "weight_decay": f32_json(t.config.weight_decay),
        "dropout": f32_json(t.config.dropout),
        "batch_size": t.config.batch_size,
        "lr_decay": f32_json(t.config.lr_decay),
    })
}

/// `summary.json` da busca.
pub fn tuning_summary(
    trials: &[TrialResult],
    space: &SearchSpace,
    seed: u64,
    threads: usize,
    total_seconds: f32,
) -> Value {
    let ranking = rank_trials(trials);
    let best = &trials[ranking[0]];
    let by_acc = {
        let mut v: Vec<&TrialResult> = trials.iter().collect();
        v.sort_by(|a, b| b.val.accuracy.total_cmp(&a.val.accuracy).then(a.trial.cmp(&b.trial)));
        v[0].trial
    };
    json!({
        "method": "random_search",
        "reference": "Bergstra & Bengio (2012), Random Search for Hyper-Parameter Optimization, JMLR 13",
        "seed": seed,
        "trials": trials.len() - 1,
        "baseline_trial": 0,
        "baseline_note": "trial 0 = config escolhida à mão (referência); trials 1..N sorteados",
        "scored_on": "validation",
        "selection_metric": "best_val_loss",
        "selection_note": "menor perda de validação (mais suave que a acurácia em 2.000 amostras, e é o mesmo critério do early stopping)",
        "search_space": space.to_json(),
        "fixed": {
            "max_epochs": best.config.epochs,
            "patience": best.config.patience,
            "optimizer": best.config.optimizer.as_str(),
            "init": best.config.init.as_str(),
            "augmentation": best.config.augment.is_some(),
        },
        "threads": threads,
        "total_seconds": round4(total_seconds),
        "best": {
            "trial": best.trial,
            "is_baseline": best.trial == 0,
            "config": config_json(&best.config),
            "train_command": train_command(&best.config),
            "metrics": trial_json(best),
        },
        "best_by_val_accuracy_trial": by_acc,
        "baseline": trial_json(&trials[0]),
        "ranking": ranking.iter().map(|&i| trial_json(&trials[i])).collect::<Vec<_>>(),
    })
}

/// `search.svg`: (A) acurácia de validação de cada trial, ordenada; (B) learning rate
/// (escala log) × acurácia de validação. Trial 0 (manual) em laranja, os demais em azul.
pub fn search_svg(trials: &[TrialResult]) -> String {
    const BLUE: &str = "#257de0";
    const ORANGE: &str = "#f47230";
    const TEXT: &str = "#191919";
    const TEXT_2: &str = "#666666";
    const GRID: &str = "#e6e6e6";
    let best = trials[rank_trials(trials)[0]].trial;
    let (w, h) = (980.0f32, 420.0f32);
    let mut s = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"system-ui, sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n<text x=\"16\" y=\"24\" font-size=\"15\" fill=\"{TEXT}\">Busca aleatória de hiperparâmetros — {} trials + config manual (só validação)</text>\n<g transform=\"translate(16,44)\"><circle cx=\"5\" cy=\"-4\" r=\"5\" fill=\"{BLUE}\"/><text x=\"16\" fill=\"{TEXT}\">trial sorteado</text><circle cx=\"125\" cy=\"-4\" r=\"5\" fill=\"{ORANGE}\"/><text x=\"136\" fill=\"{TEXT}\">trial 0 = config manual</text><text x=\"300\" fill=\"{TEXT_2}\">★ = melhor pela perda de validação (trial {best})</text></g>\n",
        trials.len().saturating_sub(1)
    );
    let accs: Vec<f32> = trials.iter().map(|t| t.val.accuracy).collect();
    // Faixa em pontos percentuais, arredondada para 0,5 p.p. em volta dos dados.
    let min_pct = accs.iter().cloned().fold(f32::INFINITY, f32::min) * 100.0;
    let max_pct = accs.iter().cloned().fold(f32::NEG_INFINITY, f32::max) * 100.0;
    let lo = ((min_pct - 0.2) * 2.0).floor() / 200.0;
    let hi = ((max_pct + 0.2) * 2.0).ceil() / 200.0;
    let hi = if hi <= lo { lo + 0.01 } else { hi };
    let (top, bottom) = (70.0f32, h - 50.0);
    let y_of = |a: f32| bottom - (a - lo) / (hi - lo) * (bottom - top);
    let color = |t: &TrialResult| if t.trial == 0 { ORANGE } else { BLUE };

    // Grade e eixo Y compartilhados pelos dois painéis (mesma escala de acurácia).
    let panels = [(60.0f32, 470.0f32), (560.0f32, 960.0f32)];
    let steps = 5;
    for k in 0..=steps {
        let a = lo + (hi - lo) * k as f32 / steps as f32;
        let y = y_of(a);
        for (x0, x1) in panels {
            s += &format!(
                "<line x1=\"{x0}\" x2=\"{x1}\" y1=\"{y:.1}\" y2=\"{y:.1}\" stroke=\"{GRID}\"/><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"{TEXT_2}\">{:.1}%</text>\n",
                x0 - 6.0,
                y + 4.0,
                a * 100.0
            );
        }
    }

    // (A) pontos ordenados por acurácia (eixo não começa em 0 ⇒ pontos, não barras).
    let (ax0, ax1) = panels[0];
    let mut order: Vec<&TrialResult> = trials.iter().collect();
    order.sort_by(|a, b| b.val.accuracy.total_cmp(&a.val.accuracy).then(a.trial.cmp(&b.trial)));
    let slot = (ax1 - ax0) / order.len() as f32;
    s += &format!(
        "<text x=\"{ax0}\" y=\"{:.1}\" fill=\"{TEXT}\">A. Acurácia de validação por trial (ordenada)</text>\n",
        top - 10.0
    );
    for (i, t) in order.iter().enumerate() {
        let x = ax0 + (i as f32 + 0.5) * slot;
        let y = y_of(t.val.accuracy);
        s += &format!(
            "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"5\" fill=\"{}\" stroke=\"#ffffff\" stroke-width=\"2\"><title>trial {} — val_acc {:.2}% — val_loss {:.4} — {} lr {} wd {} dropout {} batch {}</title></circle>\n",
            color(t),
            t.trial,
            t.val.accuracy * 100.0,
            t.best_val_loss,
            xml_escape(&hidden_str(&t.config.hidden)),
            t.config.learning_rate,
            t.config.weight_decay,
            t.config.dropout,
            t.config.batch_size
        );
        if t.trial == best || t.trial == 0 {
            s += &format!(
                "<text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"10\" fill=\"{TEXT}\">{}{}</text>\n",
                y - 10.0,
                if t.trial == best { "★" } else { "" },
                t.trial
            );
        }
    }
    s += &format!(
        "<line x1=\"{ax0}\" x2=\"{ax1}\" y1=\"{bottom}\" y2=\"{bottom}\" stroke=\"{TEXT_2}\"/><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"{TEXT_2}\">trials (da maior para a menor acurácia)</text>\n",
        (ax0 + ax1) / 2.0,
        bottom + 20.0
    );

    // (B) learning rate (log) × acurácia.
    let (bx0, bx1) = panels[1];
    let lrs: Vec<f32> = trials.iter().map(|t| t.config.learning_rate.ln()).collect();
    let lmin = lrs.iter().cloned().fold(f32::INFINITY, f32::min) - 0.1;
    let lmax = lrs.iter().cloned().fold(f32::NEG_INFINITY, f32::max) + 0.1;
    let x_of = |l: f32| bx0 + (l - lmin) / (lmax - lmin) * (bx1 - bx0);
    s += &format!(
        "<text x=\"{bx0}\" y=\"{:.1}\" fill=\"{TEXT}\">B. Learning rate (escala log) × acurácia de validação</text>\n",
        top - 10.0
    );
    for tick in [3e-4f32, 5e-4, 1e-3, 2e-3, 3e-3] {
        let l = tick.ln();
        if l >= lmin && l <= lmax {
            let x = x_of(l);
            s += &format!(
                "<line x1=\"{x:.1}\" x2=\"{x:.1}\" y1=\"{bottom}\" y2=\"{:.1}\" stroke=\"{TEXT_2}\"/><text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"{TEXT_2}\">{tick:e}</text>\n",
                bottom + 4.0,
                bottom + 16.0
            );
        }
    }
    s += &format!(
        "<line x1=\"{bx0}\" x2=\"{bx1}\" y1=\"{bottom}\" y2=\"{bottom}\" stroke=\"{TEXT_2}\"/><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"{TEXT_2}\">learning rate</text>\n",
        (bx0 + bx1) / 2.0,
        bottom + 34.0
    );
    // Trial 0 por último (fica por cima).
    let mut pts: Vec<&TrialResult> = trials.iter().collect();
    pts.sort_by_key(|t| t.trial == 0);
    for t in pts {
        let (x, y) = (x_of(t.config.learning_rate.ln()), y_of(t.val.accuracy));
        s += &format!(
            "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"5\" fill=\"{}\" stroke=\"#ffffff\" stroke-width=\"2\"><title>trial {} — lr {} — val_acc {:.2}%</title></circle>\n",
            color(t),
            t.trial,
            t.config.learning_rate,
            t.val.accuracy * 100.0
        );
        if t.trial == best || t.trial == 0 {
            s += &format!(
                "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"10\" fill=\"{TEXT}\">{}{}</text>\n",
                x + 8.0,
                y + 4.0,
                if t.trial == best { "★" } else { "" },
                t.trial
            );
        }
    }
    s + "</svg>\n"
}

// ---------------------------------------------------------------------------------------
// Robustez a seeds e ablação: treinam e avaliam no teste (só para reportar, nunca para
// escolher nada).
// ---------------------------------------------------------------------------------------

/// Resultado completo de um treino avaliado em validação e teste.
#[derive(Debug, Clone)]
pub struct RunResult {
    pub name: String,
    pub description: String,
    pub config: TrainConfig,
    pub epochs_run: usize,
    pub best_epoch: usize,
    pub val: QuickEval,
    pub test_accuracy: f32,
    pub test_loss: f32,
    pub test_by_completion: BTreeMap<String, f32>,
    pub early_guess_mean: f32,
    pub seconds: f32,
}

impl RunResult {
    pub fn test_hard_bucket(&self) -> f32 {
        self.test_by_completion.get(HARD_BUCKET).copied().unwrap_or(0.0)
    }
}

/// Treina e avalia (validação + teste completo, com palpite precoce).
pub fn train_and_test(data: &ExperimentData, name: &str, description: &str, cfg: &TrainConfig) -> RunResult {
    let (r, val, seconds) = data.train(cfg);
    let e = evaluate(&r.model, data.test);
    RunResult {
        name: name.into(),
        description: description.into(),
        config: cfg.clone(),
        epochs_run: r.history.len(),
        best_epoch: r.best_epoch,
        val,
        test_accuracy: e.accuracy,
        test_loss: e.loss,
        test_by_completion: e.by_completion,
        early_guess_mean: e.early_guess.mean_completion as f32,
        seconds,
    }
}

/// Média e desvio-padrão amostral (n − 1).
pub fn mean_std(v: &[f32]) -> (f32, f32) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let n = v.len() as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = if v.len() > 1 {
        v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    (mean as f32, var.sqrt() as f32)
}

fn ms_json(v: &[f32]) -> Value {
    let (m, s) = mean_std(v);
    json!({"mean": round4(m), "std": round4(s), "min": round4(v.iter().cloned().fold(f32::INFINITY, f32::min)), "max": round4(v.iter().cloned().fold(f32::NEG_INFINITY, f32::max))})
}

/// Seeds de treino: a mesma config com seeds diferentes (init, embaralhamento,
/// aumento e dropout mudam; os dados são os mesmos).
pub fn seed_configs(base: &TrainConfig, seeds: &[u64]) -> Vec<TrainConfig> {
    seeds.iter().map(|&seed| TrainConfig { seed, ..base.clone() }).collect()
}

pub fn seeds_csv(runs: &[RunResult]) -> String {
    let buckets: Vec<String> = runs
        .first()
        .map(|r| r.test_by_completion.keys().cloned().collect())
        .unwrap_or_default();
    let mut s = String::from("seed,epochs_run,best_epoch,val_loss,val_acc,test_acc,test_loss");
    for b in &buckets {
        s += &format!(",test_acc_{b}");
    }
    s += ",early_guess_mean,seconds\n";
    for r in runs {
        s += &format!(
            "{},{},{},{:.6},{:.6},{:.6},{:.6}",
            r.config.seed, r.epochs_run, r.best_epoch, r.val.loss, r.val.accuracy, r.test_accuracy, r.test_loss
        );
        for b in &buckets {
            s += &format!(",{:.6}", r.test_by_completion[b]);
        }
        s += &format!(",{:.4},{:.2}\n", r.early_guess_mean, r.seconds);
    }
    s
}

pub fn seeds_summary(runs: &[RunResult], base: &TrainConfig, total_seconds: f32) -> Value {
    let col = |f: &dyn Fn(&RunResult) -> f32| runs.iter().map(f).collect::<Vec<f32>>();
    let buckets: Vec<String> = runs
        .first()
        .map(|r| r.test_by_completion.keys().cloned().collect())
        .unwrap_or_default();
    let by_completion: serde_json::Map<String, Value> = buckets
        .iter()
        .map(|b| (b.clone(), ms_json(&col(&|r| r.test_by_completion[b]))))
        .collect();
    json!({
        "seeds": runs.iter().map(|r| r.config.seed).collect::<Vec<_>>(),
        "note": "mesmos dados (seed de dados fixa); a seed muda init, embaralhamento, aumento e dropout. std = desvio-padrão amostral (n-1)",
        "config": config_json(&TrainConfig { seed: 0, ..base.clone() }),
        "test_accuracy": ms_json(&col(&|r| r.test_accuracy)),
        "test_loss": ms_json(&col(&|r| r.test_loss)),
        "val_accuracy": ms_json(&col(&|r| r.val.accuracy)),
        "val_loss": ms_json(&col(&|r| r.val.loss)),
        "by_completion": by_completion,
        "early_guess_mean_completion": ms_json(&col(&|r| r.early_guess_mean)),
        "epochs_run": ms_json(&col(&|r| r.epochs_run as f32)),
        "total_seconds": round4(total_seconds),
        "runs": runs.iter().map(|r| json!({
            "seed": r.config.seed,
            "test_accuracy": round4(r.test_accuracy),
            "test_0.2-0.4": round4(r.test_hard_bucket()),
            "early_guess_mean_completion": round4(r.early_guess_mean),
            "val_accuracy": round4(r.val.accuracy),
            "epochs_run": r.epochs_run,
        })).collect::<Vec<_>>(),
    })
}

/// LR do SGD na ablação: o Adam normaliza o passo por parâmetro, o SGD não; usamos o
/// valor clássico 0,01 com momento 0,9 (passo efetivo ~0,1·g), sem ajuste fino.
pub const SGD_LR: f32 = 0.01;

/// Variantes da ablação: a config final e, para cada técnica **em uso**, a mesma config
/// sem ela. Tudo com a mesma seed e os mesmos dados.
pub fn ablation_configs(base: &TrainConfig) -> Vec<(String, String, TrainConfig)> {
    let mut v = vec![("final".to_string(), "config final completa".to_string(), base.clone())];
    let mut add = |name: &str, desc: &str, cfg: TrainConfig| v.push((name.into(), desc.into(), cfg));
    if base.augment.is_some() {
        add(
            "no_augmentation",
            "sem aumento de dados",
            TrainConfig {
                augment: None,
                ..base.clone()
            },
        );
    }
    if base.dropout > 0.0 {
        add(
            "no_dropout",
            "sem dropout",
            TrainConfig {
                dropout: 0.0,
                ..base.clone()
            },
        );
    }
    if base.weight_decay > 0.0 {
        add(
            "no_weight_decay",
            "sem weight decay",
            TrainConfig {
                weight_decay: 0.0,
                ..base.clone()
            },
        );
    }
    if base.lr_decay < 1.0 {
        add(
            "no_lr_decay",
            "sem decaimento do LR (lr constante)",
            TrainConfig {
                lr_decay: 1.0,
                ..base.clone()
            },
        );
    }
    if base.early_stopping {
        add(
            "no_early_stopping",
            "sem early stopping (todas as épocas, pesos finais)",
            TrainConfig {
                early_stopping: false,
                ..base.clone()
            },
        );
    }
    if base.optimizer == Optimizer::Adam {
        add(
            "sgd_momentum",
            "SGD com momento 0,9 (lr 0,01) no lugar do Adam",
            TrainConfig {
                optimizer: Optimizer::Sgd { momentum: 0.9 },
                learning_rate: SGD_LR,
                ..base.clone()
            },
        );
    }
    if base.init == Init::He {
        add(
            "xavier_init",
            "inicialização Xavier no lugar de He",
            TrainConfig {
                init: Init::Xavier,
                ..base.clone()
            },
        );
    }
    v
}

pub fn ablation_csv(runs: &[RunResult]) -> String {
    let base = runs
        .first()
        .map(|r| (r.val.accuracy, r.test_accuracy))
        .unwrap_or((0.0, 0.0));
    let mut s = String::from(
        "variant,description,epochs_run,val_loss,val_acc,val_acc_0.2-0.4,test_acc,test_acc_0.2-0.4,early_guess_mean,delta_val_acc,delta_test_acc,seconds\n",
    );
    for r in runs {
        s += &format!(
            "{},\"{}\",{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{:+.6},{:+.6},{:.2}\n",
            r.name,
            r.description,
            r.epochs_run,
            r.val.loss,
            r.val.accuracy,
            r.val.hard_bucket(),
            r.test_accuracy,
            r.test_hard_bucket(),
            r.early_guess_mean,
            r.val.accuracy - base.0,
            r.test_accuracy - base.1,
            r.seconds
        );
    }
    s
}

pub fn ablation_summary(runs: &[RunResult], total_seconds: f32) -> Value {
    let base = &runs[0];
    json!({
        "seed": base.config.seed,
        "note": "cada variante remove UMA técnica da config final; mesma seed e mesmos dados. O teste aqui é só reportado, nunca usado para escolher nada.",
        "final_config": config_json(&base.config),
        "total_seconds": round4(total_seconds),
        "variants": runs.iter().map(|r| json!({
            "variant": r.name,
            "description": r.description,
            "epochs_run": r.epochs_run,
            "val_loss": round4(r.val.loss),
            "val_accuracy": round4(r.val.accuracy),
            "val_0.2-0.4": round4(r.val.hard_bucket()),
            "test_accuracy": round4(r.test_accuracy),
            "test_loss": round4(r.test_loss),
            "test_0.2-0.4": round4(r.test_hard_bucket()),
            "early_guess_mean_completion": round4(r.early_guess_mean),
            "delta_val_accuracy": round4(r.val.accuracy - base.val.accuracy),
            "delta_test_accuracy": round4(r.test_accuracy - base.test_accuracy),
            "seconds": round4(r.seconds),
        })).collect::<Vec<_>>(),
    })
}

/// Ablação com várias seeds: uma linha por variante, média ± desvio entre seeds.
/// `groups[v]` = execuções da variante `v` (a 0 é a config final).
pub fn ablation_multiseed_csv(groups: &[Vec<RunResult>]) -> String {
    let col = |g: &[RunResult], f: &dyn Fn(&RunResult) -> f32| mean_std(&g.iter().map(f).collect::<Vec<f32>>());
    let base_val = col(&groups[0], &|r| r.val.accuracy).0;
    let base_test = col(&groups[0], &|r| r.test_accuracy).0;
    let mut s = String::from(
        "variant,description,seeds,epochs_run_mean,val_loss_mean,val_acc_mean,val_acc_std,val_acc_0.2-0.4_mean,test_acc_mean,test_acc_std,test_acc_0.2-0.4_mean,early_guess_mean,delta_val_acc,delta_test_acc\n",
    );
    for g in groups {
        let (va, vs) = col(g, &|r| r.val.accuracy);
        let (ta, ts) = col(g, &|r| r.test_accuracy);
        s += &format!(
            "{},\"{}\",{},{:.1},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{:+.6},{:+.6}\n",
            g[0].name,
            g[0].description,
            g.len(),
            col(g, &|r| r.epochs_run as f32).0,
            col(g, &|r| r.val.loss).0,
            va,
            vs,
            col(g, &|r| r.val.hard_bucket()).0,
            ta,
            ts,
            col(g, &|r| r.test_hard_bucket()).0,
            col(g, &|r| r.early_guess_mean).0,
            va - base_val,
            ta - base_test
        );
    }
    s
}

pub fn ablation_multiseed_summary(groups: &[Vec<RunResult>], seeds: &[u64], total_seconds: f32) -> Value {
    let col = |g: &[RunResult], f: &dyn Fn(&RunResult) -> f32| g.iter().map(f).collect::<Vec<f32>>();
    let base_val = mean_std(&col(&groups[0], &|r| r.val.accuracy)).0;
    let base_test = mean_std(&col(&groups[0], &|r| r.test_accuracy)).0;
    json!({
        "seeds": seeds,
        "note": "cada variante remove UMA técnica da config final; cada uma treinada com todas as seeds (mesmos dados). Média ± desvio-padrão amostral. O teste é só reportado.",
        "final_config": config_json(&TrainConfig { seed: 0, ..groups[0][0].config.clone() }),
        "total_seconds": round4(total_seconds),
        "variants": groups.iter().map(|g| {
            let va = col(g, &|r| r.val.accuracy);
            let ta = col(g, &|r| r.test_accuracy);
            json!({
                "variant": g[0].name,
                "description": g[0].description,
                "val_loss": ms_json(&col(g, &|r| r.val.loss)),
                "val_accuracy": ms_json(&va),
                "val_0.2-0.4": ms_json(&col(g, &|r| r.val.hard_bucket())),
                "test_accuracy": ms_json(&ta),
                "test_0.2-0.4": ms_json(&col(g, &|r| r.test_hard_bucket())),
                "early_guess_mean_completion": ms_json(&col(g, &|r| r.early_guess_mean)),
                "epochs_run": ms_json(&col(g, &|r| r.epochs_run as f32)),
                "delta_val_accuracy": round4(mean_std(&va).0 - base_val),
                "delta_test_accuracy": round4(mean_std(&ta).0 - base_test),
            })
        }).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::dataset::generate_split;
    use crate::data::geometry::generator::GeneratorParams;

    fn tiny_base() -> TrainConfig {
        TrainConfig {
            hidden: vec![6],
            epochs: 2,
            patience: 1,
            ..TrainConfig::hand_picked()
        }
    }

    #[test]
    fn sampling_is_deterministic_and_inside_the_space() {
        let space = SearchSpace::default();
        let base = TrainConfig::hand_picked();
        let a = trial_configs(&space, &base, 40, 7);
        let b = trial_configs(&space, &base, 40, 7);
        assert_eq!(a, b);
        assert_eq!(a.len(), 41);
        assert_eq!(a[0], base);
        assert_ne!(a, trial_configs(&space, &base, 40, 8));
        // Prefixo estável: pedir menos trials não muda os primeiros.
        assert_eq!(trial_configs(&space, &base, 5, 7)[..], a[..6]);
        let mut zero_wd = 0;
        for c in &a[1..] {
            assert!((3e-4..=3e-3).contains(&c.learning_rate), "{}", c.learning_rate);
            assert!(space.hidden.contains(&c.hidden));
            assert!(c.weight_decay == 0.0 || (1e-5..=1e-3).contains(&c.weight_decay));
            zero_wd += (c.weight_decay == 0.0) as usize;
            assert!(space.dropout.contains(&c.dropout));
            assert!(space.batch_size.contains(&c.batch_size));
            assert!(space.lr_decay.contains(&c.lr_decay));
            assert_eq!((c.epochs, c.patience, c.seed), (base.epochs, base.patience, base.seed));
            assert_eq!(round_sig3(c.learning_rate), c.learning_rate);
        }
        assert!(zero_wd > 0 && zero_wd < 40);
        let j = space.to_json();
        assert_eq!(j["hidden"]["values"][0], json!([64, 32]));
    }

    #[test]
    fn log_uniform_covers_decades_evenly() {
        let mut rng = Rng::new(3);
        let v: Vec<f32> = (0..4000).map(|_| log_uniform(&mut rng, 1e-4, 1e-2)).collect();
        assert!(v.iter().all(|x| (1e-4..=1e-2).contains(x)));
        let below = v.iter().filter(|&&x| x < 1e-3).count() as f32 / 4000.0;
        assert!((below - 0.5).abs() < 0.04, "{below}");
        assert_eq!(round_sig3(0.001_234_5), 0.001_23);
    }

    #[test]
    fn parallel_runner_keeps_order() {
        let r = run_parallel(23, 4, |i| i * i);
        assert_eq!(r, (0..23).map(|i| i * i).collect::<Vec<_>>());
        assert!(run_parallel(0, 4, |i| i).is_empty());
        assert_eq!(run_parallel(3, 0, |i| i + 1), vec![1, 2, 3]);
        assert!(default_threads() >= 1);
    }

    #[test]
    fn ablation_configs_remove_one_thing_each() {
        let base = TrainConfig {
            dropout: 0.2,
            ..TrainConfig::hand_picked()
        };
        let v = ablation_configs(&base);
        let names: Vec<&str> = v.iter().map(|x| x.0.as_str()).collect();
        assert_eq!(
            names,
            [
                "final",
                "no_augmentation",
                "no_dropout",
                "no_weight_decay",
                "no_lr_decay",
                "no_early_stopping",
                "sgd_momentum",
                "xavier_init"
            ]
        );
        assert_eq!(v[0].2, base);
        assert_eq!(v[1].2.augment, None);
        assert_eq!(v[2].2.dropout, 0.0);
        assert_eq!(v[3].2.weight_decay, 0.0);
        assert_eq!(v[4].2.lr_decay, 1.0);
        assert!(!v[5].2.early_stopping);
        assert_eq!(v[6].2.optimizer, Optimizer::Sgd { momentum: 0.9 });
        assert_eq!(v[6].2.learning_rate, SGD_LR);
        assert_eq!(v[7].2.init, Init::Xavier);
        // Cada variante difere da base em exatamente um "aspecto".
        for (_, _, c) in &v[1..] {
            assert_ne!(*c, base);
            assert_eq!(
                (c.seed, &c.hidden, c.batch_size),
                (base.seed, &base.hidden, base.batch_size)
            );
        }
        // Técnicas que não estão em uso não geram variante.
        let bare = TrainConfig {
            augment: None,
            dropout: 0.0,
            weight_decay: 0.0,
            lr_decay: 1.0,
            early_stopping: false,
            optimizer: Optimizer::Sgd { momentum: 0.9 },
            init: Init::Xavier,
            ..base
        };
        assert_eq!(ablation_configs(&bare).len(), 1);
    }

    #[test]
    fn stats_and_helpers() {
        let (m, s) = mean_std(&[1.0, 2.0, 3.0, 4.0]);
        assert!((m - 2.5).abs() < 1e-6);
        assert!((s - 1.290_994).abs() < 1e-5);
        assert_eq!(mean_std(&[]), (0.0, 0.0));
        assert_eq!(mean_std(&[5.0]), (5.0, 0.0));
        assert_eq!(hidden_str(&[128, 64]), "128-64");
        let base = TrainConfig::hand_picked();
        assert!(same_hyperparameters(
            &base,
            &TrainConfig {
                seed: 1,
                ..base.clone()
            }
        ));
        assert!(!same_hyperparameters(
            &base,
            &TrainConfig {
                dropout: 0.1,
                ..base.clone()
            }
        ));
        let cmd = train_command(&base);
        assert!(cmd.contains("--hidden 128,64 --lr 0.001"), "{cmd}");
        let j = config_json(&TrainConfig {
            optimizer: Optimizer::Sgd { momentum: 0.9 },
            augment: None,
            ..base.clone()
        });
        assert_eq!(j["optimizer"], "sgd_momentum");
        assert_eq!(j["momentum"], json!(0.9));
        assert_eq!(j["augmentation"], Value::Null);
        assert_eq!(config_json(&base)["momentum"], Value::Null);
        assert_eq!(config_json(&base)["init"], "he_normal");
        let seeds = seed_configs(&base, &[1, 2]);
        assert_eq!(seeds.iter().map(|c| c.seed).collect::<Vec<_>>(), vec![1, 2]);
        let empty = EvalSet::new(&[]).eval(&Model::new(&[2], 0));
        assert_eq!((empty.loss, empty.accuracy, empty.hard_bucket()), (0.0, 0.0, 0.0));
    }

    /// Ponta a ponta numa config minúscula: busca, ranking, CSV/JSON/SVG, seeds e ablação.
    #[test]
    fn tiny_tune_seeds_and_ablation() {
        let p = GeneratorParams::default();
        let train = generate_split(45, 1, &p);
        let val = generate_split(15, 2, &p);
        let test = generate_split(15, 3, &p);
        let data = ExperimentData::new(&train, &val, &test);
        let space = SearchSpace {
            hidden: vec![vec![4], vec![6, 3]],
            ..SearchSpace::default()
        };
        let configs = trial_configs(&space, &tiny_base(), 3, 5);
        let count = AtomicUsize::new(0);
        let trials = run_trials(&data, &configs, 3, &|_| {
            count.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(count.load(Ordering::SeqCst), 4);
        // Mesmo resultado rodando com 1 thread (independe do escalonamento).
        let serial = run_trials(&data, &configs, 1, &|_| {});
        for (a, b) in trials.iter().zip(&serial) {
            assert_eq!(
                (a.trial, a.best_val_loss, a.val.accuracy),
                (b.trial, b.best_val_loss, b.val.accuracy)
            );
        }
        let rank = rank_trials(&trials);
        assert_eq!(rank.len(), 4);
        assert!(trials[rank[0]].best_val_loss <= trials[rank[3]].best_val_loss);
        let csv = trials_csv(&trials);
        assert_eq!(csv.lines().count(), 5);
        assert!(csv.starts_with("trial,learning_rate,hidden"));
        let summary = tuning_summary(&trials, &space, 5, 3, 1.5);
        assert_eq!(summary["trials"], 3);
        assert_eq!(summary["ranking"].as_array().unwrap().len(), 4);
        assert_eq!(summary["best"]["trial"], json!(trials[rank[0]].trial));
        assert_eq!(summary["scored_on"], "validation");
        let svg = search_svg(&trials);
        assert!(svg.starts_with("<svg") && svg.ends_with("</svg>\n"));
        assert_eq!(svg.matches("<circle cx").count(), 4 + 4 + 2);

        let seeds = seed_configs(&tiny_base(), &[1, 2]);
        let runs = run_parallel(seeds.len(), 2, |i| train_and_test(&data, "s", "", &seeds[i]));
        let s = seeds_summary(&runs, &tiny_base(), 1.0);
        assert_eq!(s["seeds"], json!([1, 2]));
        assert!(s["by_completion"]["0.2-0.4"]["mean"].is_number());
        assert_eq!(seeds_csv(&runs).lines().count(), 3);
        assert!(seeds_csv(&runs).contains("test_acc_0.2-0.4"));

        let ab = ablation_configs(&tiny_base());
        let runs: Vec<RunResult> = ab
            .iter()
            .take(2)
            .map(|(n, d, c)| train_and_test(&data, n, d, c))
            .collect();
        let csv = ablation_csv(&runs);
        assert!(csv.lines().nth(1).unwrap().starts_with("final,"));
        assert!(csv.contains("+0.000000"));
        let j = ablation_summary(&runs, 2.0);
        assert_eq!(j["variants"][0]["delta_test_accuracy"], json!(0.0));
        assert_eq!(j["variants"].as_array().unwrap().len(), 2);

        let groups = vec![runs.clone(), runs.clone()];
        let csv = ablation_multiseed_csv(&groups);
        assert_eq!(csv.lines().count(), 3);
        assert!(
            csv.lines()
                .nth(1)
                .unwrap()
                .starts_with("final,\"config final completa\",2,")
        );
        let j = ablation_multiseed_summary(&groups, &[1, 2], 3.0);
        assert_eq!(j["seeds"], json!([1, 2]));
        assert_eq!(j["variants"][1]["delta_val_accuracy"], json!(0.0));
        assert!(j["variants"][0]["test_accuracy"]["std"].is_number());
    }
}
