//! Laço de treino: mini-batches embaralhados, Adam, decaimento da taxa de aprendizado
//! e *early stopping* pela perda de validação (restaurando o melhor checkpoint).

use crate::core::adam::{AdamConfig, AdamState};
use crate::core::loss::softmax_cross_entropy;
use crate::core::matrix::Matrix;
use crate::data::augment::{AugmentConfig, augment};
use crate::data::geometry::generator::Sample;
use crate::model::{DEFAULT_HIDDEN, Model};
use crate::preprocess::{INPUT_SIZE, rasterize};
use crate::utils::rng::{Rng, derive_seed};

/// Hiperparâmetros do treino.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    pub seed: u64,
    pub hidden: Vec<usize>,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f32,
    /// A cada época: `lr ← lr · lr_decay`.
    pub lr_decay: f32,
    pub weight_decay: f32,
    /// Épocas sem melhorar a perda de validação antes de parar.
    pub patience: usize,
    /// Aumento de dados on-the-fly (só em `train_samples`). `None` desliga.
    pub augment: Option<AugmentConfig>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            seed: 42,
            hidden: DEFAULT_HIDDEN.to_vec(),
            epochs: 40,
            batch_size: 64,
            learning_rate: 1e-3,
            lr_decay: 0.95,
            weight_decay: 1e-4,
            patience: 6,
            augment: Some(AugmentConfig::default()),
        }
    }
}

/// Estatísticas de uma época (uma linha do `training_log.csv`).
#[derive(Debug, Clone, PartialEq)]
pub struct EpochStats {
    pub epoch: usize,
    pub train_loss: f32,
    pub train_acc: f32,
    pub val_loss: f32,
    pub val_acc: f32,
    pub lr: f32,
    pub millis: u128,
}

/// Resultado do treino.
#[derive(Debug, Clone)]
pub struct TrainResult {
    /// Modelo do **melhor** checkpoint (menor perda de validação).
    pub model: Model,
    pub history: Vec<EpochStats>,
    pub best_epoch: usize,
    pub stopped_early: bool,
}

/// Perda média e acurácia de um conjunto (em lotes, sem cache de treino).
pub fn evaluate_loss(model: &Model, x: &Matrix, y: &[usize]) -> (f32, f32) {
    if x.rows == 0 {
        return (0.0, 0.0);
    }
    let mut loss = 0.0f64;
    let mut correct = 0usize;
    let chunk = 512;
    for start in (0..x.rows).step_by(chunk) {
        let idx: Vec<usize> = (start..(start + chunk).min(x.rows)).collect();
        let (bx, by) = gather(x, y, &idx);
        let logits = model.logits(&bx);
        let (l, _) = softmax_cross_entropy(&logits, &by);
        loss += l as f64 * idx.len() as f64;
        correct += logits.argmax_rows().iter().zip(&by).filter(|(p, t)| p == t).count();
    }
    ((loss / x.rows as f64) as f32, correct as f32 / x.rows as f32)
}

/// Monta um mini-batch a partir de índices.
pub fn gather(x: &Matrix, y: &[usize], idx: &[usize]) -> (Matrix, Vec<usize>) {
    let mut data = Vec::with_capacity(idx.len() * x.cols);
    for &i in idx {
        data.extend_from_slice(x.row(i));
    }
    (
        Matrix::from_vec(idx.len(), x.cols, data),
        idx.iter().map(|&i| y[i]).collect(),
    )
}

/// Treina um MLP do zero com entradas já rasterizadas (sem aumento de dados).
/// `on_epoch` é chamado ao fim de cada época (para logs).
pub fn train(
    cfg: &TrainConfig,
    train: (&Matrix, &[usize]),
    val: (&Matrix, &[usize]),
    on_epoch: impl FnMut(&EpochStats, usize),
) -> TrainResult {
    train_loop(cfg, train.0.clone(), train.1, |_| None, val, on_epoch)
}

/// Treina a partir das **amostras** (traços). Se `cfg.augment` estiver ligado, a cada
/// época cada amostra é aumentada (com probabilidade `prob`) e rasterizada de novo.
pub fn train_samples(
    cfg: &TrainConfig,
    samples: &[Sample],
    val: (&Matrix, &[usize]),
    on_epoch: impl FnMut(&EpochStats, usize),
) -> TrainResult {
    let (x0, y) = crate::data::dataset::to_matrix(samples);
    let mut rng = Rng::new(derive_seed(cfg.seed, 12));
    let aug = cfg.augment;
    let refresh = |_epoch: usize| -> Option<Matrix> {
        let a = aug?;
        let mut data = Vec::with_capacity(samples.len() * INPUT_SIZE);
        for s in samples {
            if rng.chance(a.prob) {
                data.extend(rasterize(&augment(s, &mut rng, &a)));
            } else {
                data.extend(rasterize(&s.strokes));
            }
        }
        Some(Matrix::from_vec(samples.len(), INPUT_SIZE, data))
    };
    train_loop(cfg, x0, &y, refresh, val, on_epoch)
}

/// Laço de treino genérico. `refresh(epoch)` pode devolver novas entradas para a época
/// (aumento de dados); `None` mantém as atuais.
fn train_loop(
    cfg: &TrainConfig,
    mut x_train: Matrix,
    y_train: &[usize],
    mut refresh: impl FnMut(usize) -> Option<Matrix>,
    val: (&Matrix, &[usize]),
    mut on_epoch: impl FnMut(&EpochStats, usize),
) -> TrainResult {
    assert_eq!(x_train.rows, y_train.len());
    assert!(x_train.rows > 0, "conjunto de treino vazio");
    let mut model = Model::new(&cfg.hidden, derive_seed(cfg.seed, 10));
    let mut shuffle_rng = Rng::new(derive_seed(cfg.seed, 11));
    // Um estado Adam para os pesos e outro para os biases de cada camada.
    let mut states: Vec<(AdamState, AdamState)> = model
        .layers()
        .iter()
        .map(|l| (AdamState::new(l.weights.len()), AdamState::new(l.biases.len())))
        .collect();
    let mut adam = AdamConfig {
        learning_rate: cfg.learning_rate,
        weight_decay: cfg.weight_decay,
        ..AdamConfig::default()
    };

    let mut order: Vec<usize> = (0..x_train.rows).collect();
    let mut history = Vec::new();
    let mut best = (f32::INFINITY, 0usize, model.clone());
    let mut stopped_early = false;

    for epoch in 1..=cfg.epochs {
        let started = std::time::Instant::now();
        if let Some(x) = refresh(epoch) {
            x_train = x;
        }
        shuffle_rng.shuffle(&mut order);
        let (mut loss_sum, mut correct) = (0.0f64, 0usize);
        for batch in order.chunks(cfg.batch_size.max(1)) {
            let (bx, by) = gather(&x_train, y_train, batch);
            // forward → perda → backward → passo do otimizador
            model.zero_grad();
            let logits = model.forward_train(&bx);
            let (loss, dlogits) = softmax_cross_entropy(&logits, &by);
            model.backward(&dlogits);
            for (layer, (sw, sb)) in model.layers_mut().iter_mut().zip(states.iter_mut()) {
                sw.step(&mut layer.weights, &layer.grad_weights, &adam, true);
                sb.step(&mut layer.biases, &layer.grad_biases, &adam, false);
            }
            loss_sum += loss as f64 * batch.len() as f64;
            correct += logits.argmax_rows().iter().zip(&by).filter(|(p, t)| p == t).count();
        }
        let (val_loss, val_acc) = evaluate_loss(&model, val.0, val.1);
        let stats = EpochStats {
            epoch,
            train_loss: (loss_sum / x_train.rows as f64) as f32,
            train_acc: correct as f32 / x_train.rows as f32,
            val_loss,
            val_acc,
            lr: adam.learning_rate,
            millis: started.elapsed().as_millis(),
        };
        on_epoch(&stats, cfg.epochs);
        history.push(stats);

        if val_loss < best.0 {
            best = (val_loss, epoch, model.clone());
        } else if epoch - best.1 >= cfg.patience {
            stopped_early = true;
            break;
        }
        adam.learning_rate *= cfg.lr_decay;
    }

    TrainResult {
        model: best.2,
        history,
        best_epoch: best.1,
        stopped_early,
    }
}

/// `training_log.csv`.
pub fn history_csv(history: &[EpochStats]) -> String {
    let mut s = String::from("epoch,train_loss,train_acc,val_loss,val_acc,lr\n");
    for h in history {
        s += &format!(
            "{},{:.6},{:.6},{:.6},{:.6},{:.8}\n",
            h.epoch, h.train_loss, h.train_acc, h.val_loss, h.val_acc, h.lr
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::INPUT_SIZE;

    /// Problema de brinquedo tipo XOR embutido na entrada de 784 posições:
    /// classe depende de dois "pixels" (a, b): (0,0)→0, (1,1)→0, (1,0)→1, (0,1)→2.
    /// Não é linearmente separável ⇒ precisa da camada oculta.
    fn xor_data(n: usize, seed: u64) -> (Matrix, Vec<usize>) {
        let mut rng = Rng::new(seed);
        let mut data = vec![0.0; n * INPUT_SIZE];
        let mut y = Vec::new();
        for i in 0..n {
            let (a, b) = (rng.chance(0.5), rng.chance(0.5));
            data[i * INPUT_SIZE + 100] = if a { 1.0 } else { 0.0 } + rng.range(0.0, 0.1);
            data[i * INPUT_SIZE + 500] = if b { 1.0 } else { 0.0 } + rng.range(0.0, 0.1);
            data[i * INPUT_SIZE + 700] = 1.0; // "bias" constante
            y.push(match (a, b) {
                (true, false) => 1,
                (false, true) => 2,
                _ => 0,
            });
        }
        (Matrix::from_vec(n, INPUT_SIZE, data), y)
    }

    #[test]
    fn learns_xor_like_problem() {
        let (x, y) = xor_data(400, 1);
        let (vx, vy) = xor_data(100, 2);
        let cfg = TrainConfig {
            hidden: vec![16],
            epochs: 60,
            batch_size: 32,
            learning_rate: 0.01,
            lr_decay: 1.0,
            weight_decay: 0.0,
            patience: 100,
            seed: 3,
            augment: None,
        };
        let mut calls = 0;
        let r = train(&cfg, (&x, &y), (&vx, &vy), |_, total| {
            calls += 1;
            assert_eq!(total, 60);
        });
        assert_eq!(calls, r.history.len());
        let (_, acc) = evaluate_loss(&r.model, &vx, &vy);
        assert!(acc > 0.97, "acc {acc}");
        assert!(r.history.last().unwrap().train_loss < r.history[0].train_loss);
    }

    #[test]
    fn early_stopping_restores_best() {
        // Validação com rótulos aleatórios ⇒ a perda de validação logo piora.
        let (x, y) = xor_data(200, 4);
        let (vx, _) = xor_data(60, 5);
        let mut rng = Rng::new(9);
        let vy: Vec<usize> = (0..60).map(|_| rng.below(3)).collect();
        let cfg = TrainConfig {
            hidden: vec![32],
            epochs: 200,
            batch_size: 16,
            learning_rate: 0.02,
            lr_decay: 1.0,
            weight_decay: 0.0,
            patience: 3,
            seed: 1,
            augment: None,
        };
        let r = train(&cfg, (&x, &y), (&vx, &vy), |_, _| {});
        assert!(r.stopped_early);
        assert_eq!(r.history.len(), r.best_epoch + 3);
        let best_val = r.history[r.best_epoch - 1].val_loss;
        let (now, _) = evaluate_loss(&r.model, &vx, &vy);
        assert!((now - best_val).abs() < 1e-5);
    }

    #[test]
    fn train_samples_with_and_without_augmentation() {
        use crate::data::dataset::{generate_split, to_matrix};
        use crate::data::geometry::generator::GeneratorParams;
        let p = GeneratorParams::default();
        let tr = generate_split(60, 1, &p);
        let (vx, vy) = to_matrix(&generate_split(15, 2, &p));
        let mut cfg = TrainConfig {
            hidden: vec![6],
            epochs: 2,
            ..TrainConfig::default()
        };
        let a = train_samples(&cfg, &tr, (&vx, &vy), |_, _| {});
        let b = train_samples(&cfg, &tr, (&vx, &vy), |_, _| {});
        assert_eq!(a.model.to_json(), b.model.to_json());
        cfg.augment = None;
        let c = train_samples(&cfg, &tr, (&vx, &vy), |_, _| {});
        assert_ne!(a.model.to_json(), c.model.to_json());
        assert_eq!(c.history.len(), 2);
    }

    #[test]
    fn csv_and_empty_eval() {
        let h = vec![EpochStats {
            epoch: 1,
            train_loss: 0.5,
            train_acc: 0.8,
            val_loss: 0.6,
            val_acc: 0.75,
            lr: 0.001,
            millis: 3,
        }];
        let csv = history_csv(&h);
        assert!(csv.starts_with("epoch,train_loss,train_acc,val_loss,val_acc,lr\n1,0.5"));
        let m = Model::new(&[2], 0);
        assert_eq!(evaluate_loss(&m, &Matrix::zeros(0, INPUT_SIZE), &[]), (0.0, 0.0));
        assert_eq!(TrainConfig::default().hidden, vec![128, 64]);
    }
}
