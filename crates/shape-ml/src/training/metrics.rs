//! Métricas de avaliação: acurácia, matriz de confusão, precisão/recall/F1 por classe,
//! acurácia por faixa de completion e a métrica de **palpite precoce**.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::core::loss::softmax_cross_entropy;
use crate::core::matrix::Matrix;
use crate::data::dataset::to_matrix;
use crate::data::geometry::generator::Sample;
use crate::data::geometry::truncate_strokes;
use crate::preprocess::{INPUT_SIZE, MIN_POINTS, point_count, rasterize};
use crate::{Model, Shape};

/// Faixas de completion reportadas (`[lo, hi)`, a última inclui 1.0).
pub const COMPLETION_BUCKETS: [(f32, f32); 4] = [(0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)];
/// Passo da simulação de desenho progressivo (5% de cada vez).
pub const EARLY_GUESS_STEPS: usize = 20;

/// Métricas de uma classe.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ClassMetrics {
    pub precision: f32,
    pub recall: f32,
    pub f1: f32,
    pub support: usize,
}

/// Resultado do palpite precoce.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct EarlyGuess {
    /// Quantas formas completas foram "redesenhadas" progressivamente.
    pub shapes: usize,
    /// Média da menor fração a partir da qual o palpite fica correto **e não muda mais**
    /// (só entre as formas acertadas quando completas).
    pub mean_completion: f64,
    pub median_completion: f64,
    /// Mesma média, por classe.
    pub mean_completion_by_class: BTreeMap<String, f64>,
    /// Formas que, mesmo completas, terminam com palpite errado.
    pub never_stable: usize,
    /// Acurácia ao longo do desenho progressivo (fração → acurácia).
    pub accuracy_at: BTreeMap<String, f64>,
}

/// Avaliação completa de um conjunto.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Evaluation {
    pub samples: usize,
    pub accuracy: f32,
    pub loss: f32,
    /// `confusion_matrix[real][previsto]`, na ordem de `Shape::ALL`.
    pub confusion_matrix: [[usize; 3]; 3],
    pub per_class: BTreeMap<String, ClassMetrics>,
    pub by_completion: BTreeMap<String, f32>,
    pub by_completion_counts: BTreeMap<String, usize>,
    /// Acurácia só nas formas completas (completion = 1).
    pub complete_accuracy: f32,
    pub early_guess: EarlyGuess,
}

/// Matriz de confusão `[real][previsto]`.
pub fn confusion_matrix(targets: &[usize], preds: &[usize]) -> [[usize; 3]; 3] {
    let mut cm = [[0usize; 3]; 3];
    for (&t, &p) in targets.iter().zip(preds) {
        cm[t][p] += 1;
    }
    cm
}

/// Acurácia = traço da matriz / total.
pub fn accuracy(cm: &[[usize; 3]; 3]) -> f32 {
    let total: usize = cm.iter().flatten().sum();
    if total == 0 {
        return 0.0;
    }
    (0..3).map(|i| cm[i][i]).sum::<usize>() as f32 / total as f32
}

/// Precisão = VP / (VP + FP) (coluna); recall = VP / (VP + FN) (linha);
/// F1 = média harmônica. Divisões por zero viram 0.
pub fn per_class(cm: &[[usize; 3]; 3]) -> BTreeMap<String, ClassMetrics> {
    let div = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f32 / b as f32 };
    Shape::ALL
        .iter()
        .map(|s| {
            let k = s.index();
            let tp = cm[k][k];
            let predicted: usize = (0..3).map(|r| cm[r][k]).sum();
            let actual: usize = cm[k].iter().sum();
            let precision = div(tp, predicted);
            let recall = div(tp, actual);
            let f1 = if precision + recall > 0.0 {
                2.0 * precision * recall / (precision + recall)
            } else {
                0.0
            };
            (
                s.as_str().to_string(),
                ClassMetrics {
                    precision,
                    recall,
                    f1,
                    support: actual,
                },
            )
        })
        .collect()
}

fn bucket_name(lo: f32, hi: f32) -> String {
    format!("{lo:.1}-{hi:.1}")
}

/// Acurácia por faixa de completion (e contagem por faixa).
pub fn by_completion(completions: &[f32], correct: &[bool]) -> (BTreeMap<String, f32>, BTreeMap<String, usize>) {
    let mut acc = BTreeMap::new();
    let mut counts = BTreeMap::new();
    for (i, &(lo, hi)) in COMPLETION_BUCKETS.iter().enumerate() {
        let last = i + 1 == COMPLETION_BUCKETS.len();
        let (mut n, mut ok) = (0usize, 0usize);
        for (&c, &k) in completions.iter().zip(correct) {
            if c >= lo && (c < hi || (last && c <= hi)) {
                n += 1;
                ok += k as usize;
            }
        }
        let name = bucket_name(lo, hi);
        acc.insert(name.clone(), if n == 0 { 0.0 } else { ok as f32 / n as f32 });
        counts.insert(name, n);
    }
    (acc, counts)
}

/// Dada a sequência de acertos ao longo do desenho (fração crescente), devolve o índice
/// a partir do qual **todos** os palpites seguintes estão certos (None se o último erra).
pub fn first_stable_correct(correct_seq: &[bool]) -> Option<usize> {
    if !*correct_seq.last()? {
        return None;
    }
    let mut idx = correct_seq.len() - 1;
    while idx > 0 && correct_seq[idx - 1] {
        idx -= 1;
    }
    Some(idx)
}

/// Simula o desenho progressivo de cada forma **completa**: 5%, 10%, …, 100% do
/// comprimento do traço, prevendo a cada passo (como a UI faz em tempo real).
/// Menos de `MIN_POINTS` pontos conta como "sem palpite" (= errado).
pub fn early_guess(model: &Model, samples: &[Sample]) -> EarlyGuess {
    let complete: Vec<&Sample> = samples.iter().filter(|s| s.completion >= 1.0).collect();
    let fracs: Vec<f32> = (1..=EARLY_GUESS_STEPS)
        .map(|k| k as f32 / EARLY_GUESS_STEPS as f32)
        .collect();
    let mut correct_at = vec![0usize; fracs.len()];
    let mut stable: Vec<(Shape, f32)> = Vec::new();
    let mut never = 0usize;
    for s in &complete {
        let mut data = Vec::with_capacity(fracs.len() * INPUT_SIZE);
        let mut enough = Vec::with_capacity(fracs.len());
        for &f in &fracs {
            let part = truncate_strokes(&s.strokes, f);
            enough.push(point_count(&part) >= MIN_POINTS);
            data.extend(rasterize(&part));
        }
        let probs = model.predict_batch(&Matrix::from_vec(fracs.len(), INPUT_SIZE, data));
        let seq: Vec<bool> = probs
            .iter()
            .zip(&enough)
            .map(|(p, &ok)| ok && crate::core::matrix::argmax(p) == s.label.index())
            .collect();
        for (k, &c) in seq.iter().enumerate() {
            correct_at[k] += c as usize;
        }
        match first_stable_correct(&seq) {
            Some(i) => stable.push((s.label, fracs[i])),
            None => never += 1,
        }
    }
    let mean = |v: &[f32]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f32>() / v.len() as f32
        }
    };
    let mut all: Vec<f32> = stable.iter().map(|x| x.1).collect();
    all.sort_by(f32::total_cmp);
    let median = if all.is_empty() {
        0.0
    } else {
        round4(all[all.len() / 2])
    };
    let by_class = Shape::ALL
        .iter()
        .map(|sh| {
            let v: Vec<f32> = stable.iter().filter(|x| x.0 == *sh).map(|x| x.1).collect();
            (sh.as_str().to_string(), round4(mean(&v)))
        })
        .collect();
    let n = complete.len().max(1) as f32;
    let accuracy_at = fracs
        .iter()
        .zip(&correct_at)
        .filter(|(f, _)| {
            let pct = (**f * 100.0).round() as u32;
            pct.is_multiple_of(10) || pct == 25 || pct == 75
        })
        .map(|(f, &c)| (format!("{f:.2}"), round4(c as f32 / n)))
        .collect();
    EarlyGuess {
        shapes: complete.len(),
        mean_completion: round4(mean(&all)),
        median_completion: median,
        mean_completion_by_class: by_class,
        never_stable: never,
        accuracy_at,
    }
}

/// Arredonda para 4 casas, já em f64 (JSON legível: evita `0.8571000099182129`).
pub fn round4(v: f32) -> f64 {
    (v as f64 * 10_000.0).round() / 10_000.0
}

/// Avaliação completa de um conjunto de amostras.
pub fn evaluate(model: &Model, samples: &[Sample]) -> Evaluation {
    let (x, y) = to_matrix(samples);
    let logits = model.logits(&x);
    let loss = if samples.is_empty() {
        0.0
    } else {
        softmax_cross_entropy(&logits, &y).0
    };
    let preds = logits.argmax_rows();
    let cm = confusion_matrix(&y, &preds);
    let correct: Vec<bool> = preds.iter().zip(&y).map(|(p, t)| p == t).collect();
    let completions: Vec<f32> = samples.iter().map(|s| s.completion).collect();
    let (by_c, counts) = by_completion(&completions, &correct);
    let complete: Vec<bool> = samples
        .iter()
        .zip(&correct)
        .filter(|(s, _)| s.completion >= 1.0)
        .map(|(_, &c)| c)
        .collect();
    let complete_accuracy = if complete.is_empty() {
        0.0
    } else {
        complete.iter().filter(|&&c| c).count() as f32 / complete.len() as f32
    };
    Evaluation {
        samples: samples.len(),
        accuracy: accuracy(&cm),
        loss,
        confusion_matrix: cm,
        per_class: per_class(&cm),
        by_completion: by_c,
        by_completion_counts: counts,
        complete_accuracy,
        early_guess: early_guess(model, samples),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::dataset::generate_split;
    use crate::data::geometry::generator::GeneratorParams;

    #[test]
    fn confusion_and_per_class() {
        let t = [0, 0, 1, 1, 2, 2];
        let p = [0, 1, 1, 1, 2, 0];
        let cm = confusion_matrix(&t, &p);
        assert_eq!(cm, [[1, 1, 0], [0, 2, 0], [1, 0, 1]]);
        assert!((accuracy(&cm) - 4.0 / 6.0).abs() < 1e-6);
        let pc = per_class(&cm);
        let sq = &pc["square"];
        assert!((sq.precision - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(sq.recall, 1.0);
        assert!((sq.f1 - 0.8).abs() < 1e-6);
        assert_eq!(pc["circle"].support, 2);
        let empty = [[0usize; 3]; 3];
        assert_eq!(accuracy(&empty), 0.0);
        assert_eq!(per_class(&empty)["triangle"].f1, 0.0);
    }

    #[test]
    fn completion_buckets() {
        let (acc, n) = by_completion(
            &[0.2, 0.39, 0.4, 0.9, 1.0, 0.1],
            &[true, false, true, true, false, true],
        );
        assert_eq!(acc["0.2-0.4"], 0.5);
        assert_eq!(acc["0.4-0.6"], 1.0);
        assert_eq!(acc["0.6-0.8"], 0.0);
        assert_eq!(n["0.6-0.8"], 0);
        assert_eq!(acc["0.8-1.0"], 0.5);
        assert_eq!(n["0.8-1.0"], 2);
    }

    #[test]
    fn stable_correct_index() {
        assert_eq!(first_stable_correct(&[false, true, false, true, true]), Some(3));
        assert_eq!(first_stable_correct(&[true, true]), Some(0));
        assert_eq!(first_stable_correct(&[true, false]), None);
        assert_eq!(first_stable_correct(&[]), None);
    }

    #[test]
    fn evaluate_runs_end_to_end() {
        let samples = generate_split(30, 5, &GeneratorParams::default());
        let model = Model::new(&[8], 1);
        let e = evaluate(&model, &samples);
        assert_eq!(e.samples, 30);
        assert_eq!(e.confusion_matrix.iter().flatten().sum::<usize>(), 30);
        assert!(e.loss > 0.0);
        let complete = samples.iter().filter(|s| s.completion >= 1.0).count();
        assert_eq!(e.early_guess.shapes, complete);
        assert!(e.early_guess.accuracy_at.contains_key("1.00"));
        assert!(e.early_guess.accuracy_at.contains_key("0.25"));
        assert_eq!(e.early_guess.accuracy_at.len(), 12);
        let empty = evaluate(&model, &[]);
        assert_eq!((empty.accuracy, empty.loss, empty.complete_accuracy), (0.0, 0.0, 0.0));
        assert_eq!(round4(0.123456), 0.1235);
    }
}
