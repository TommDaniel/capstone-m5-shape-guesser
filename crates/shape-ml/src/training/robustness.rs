//! Teste de robustez: desenhos "à mão" fora do gerador de treino, em cenários que imitam
//! o uso real com a câmera (tremor, câmera 16:9, ganchos, risco solto, várias formas...).
//!
//! Por que um gerador **independente**: avaliar com o mesmo gerador do treino só mede se o
//! modelo decorou aquela distribuição. Este aqui é outro código (amostragem mais densa nos
//! cantos, como a mão desacelerando, e vértices com ruído gaussiano), com seed fixa.
//!
//! Cada cenário compara:
//! - **v1** — [`classify`](crate::classify) na lousa inteira (o pipeline antigo);
//! - **v2** — [`classify_board`](crate::segment::classify_board): o rótulo do grupo atual
//!   (ou, em "três formas", a fração das formas rotuladas certo).

use serde_json::{Map, Value, json};

use crate::segment::{BoardGuess, GROUP_GAP, NOISE_FRACTION, classify_board};
use crate::training::metrics::round4;
use crate::utils::rng::{Rng, derive_seed};
use crate::utils::xml_escape;
use crate::{Model, Point, Shape, Stroke, classify, preprocess::MIN_POINTS};

type P = (f32, f32);

/// Centro da lousa 640×480 (px lógicos), onde as formas isoladas são desenhadas.
const CENTER: P = (320.0, 240.0);

/// Um cenário do teste.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scenario {
    pub key: &'static str,
    pub title: &'static str,
    pub description: &'static str,
}

pub const SCENARIOS: [Scenario; 10] = [
    Scenario {
        key: "clean",
        title: "limpo",
        description: "60 pontos, tremor de 1 px",
    },
    Scenario {
        key: "few_points",
        title: "poucos pontos",
        description: "16 pontos no contorno inteiro",
    },
    Scenario {
        key: "jitter",
        title: "tremor 6 px",
        description: "ruído gaussiano de 6 px em cada ponto",
    },
    Scenario {
        key: "squash",
        title: "câmera 16:9",
        description: "x multiplicado por 0,75 (aspecto da câmera ≠ lousa)",
    },
    Scenario {
        key: "hooks",
        title: "ganchos",
        description: "gancho de 25 px no início e no fim do traço",
    },
    Scenario {
        key: "overshoot",
        title: "overshoot",
        description: "passa do ponto de partida e redesenha 25% do contorno",
    },
    Scenario {
        key: "stray",
        title: "risco solto",
        description: "um risco curto (2 pontos) longe do desenho, feito antes da forma",
    },
    Scenario {
        key: "broken",
        title: "traço quebrado",
        description: "contorno em 4 traços, com uma falha de 2 pontos entre eles",
    },
    Scenario {
        key: "half",
        title: "50% desenhado",
        description: "só a primeira metade do contorno",
    },
    Scenario {
        key: "three_shapes",
        title: "três formas na lousa",
        description: "círculo, quadrado e triângulo lado a lado (ordem sorteada); métrica = formas rotuladas certo",
    },
];

/// Acertos e total por classe (ordem de `Shape::ALL`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Score {
    pub correct: [usize; 3],
    pub total: [usize; 3],
}

impl Score {
    fn add(&mut self, shape: Shape, ok: bool) {
        self.total[shape.index()] += 1;
        self.correct[shape.index()] += usize::from(ok);
    }

    pub fn accuracy(&self) -> f32 {
        ratio(self.correct.iter().sum(), self.total.iter().sum())
    }

    pub fn class_accuracy(&self, shape: Shape) -> f32 {
        ratio(self.correct[shape.index()], self.total[shape.index()])
    }

    fn to_json(self) -> Value {
        let per_class: Map<String, Value> = Shape::ALL
            .iter()
            .map(|&s| (s.as_str().to_owned(), json!(round4(self.class_accuracy(s)))))
            .collect();
        json!({
            "accuracy": round4(self.accuracy()),
            "correct": self.correct.iter().sum::<usize>(),
            "total": self.total.iter().sum::<usize>(),
            "per_class": per_class,
        })
    }
}

fn ratio(a: usize, b: usize) -> f32 {
    if b == 0 { 0.0 } else { a as f32 / b as f32 }
}

/// Resultado de um cenário. `v1`/`v2` = métrica principal (grupo atual; em "três formas",
/// todas as formas). `current` = acurácia do grupo atual quando difere da principal.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioResult {
    pub scenario: Scenario,
    pub v1: Score,
    pub v2: Score,
    pub current: Option<(Score, Score)>,
}

/// Uma lousa gerada: os traços, a forma de cada desenho (com os índices dos seus traços)
/// e a forma que o usuário está desenhando agora.
struct Board {
    strokes: Vec<Stroke>,
    shapes: Vec<(Shape, Vec<usize>)>,
    current: Shape,
}

/// Roda todos os cenários com `per_class` desenhos por classe (em "três formas",
/// `per_class` lousas, cada uma com as três classes).
pub fn run_robustness(model: &Model, seed: u64, per_class: usize) -> Vec<ScenarioResult> {
    SCENARIOS
        .iter()
        .enumerate()
        .map(|(i, scenario)| {
            let mut rng = Rng::new(derive_seed(seed, i as u64));
            let boards: Vec<Board> = if scenario.key == "three_shapes" {
                (0..per_class).map(|_| three_shapes(&mut rng)).collect()
            } else {
                Shape::ALL
                    .iter()
                    .flat_map(|&s| (0..per_class).map(move |_| s))
                    .map(|s| single(scenario.key, s, &mut rng))
                    .collect()
            };
            score(*scenario, model, &boards)
        })
        .collect()
}

fn score(scenario: Scenario, model: &Model, boards: &[Board]) -> ScenarioResult {
    let (mut v1, mut v2) = (Score::default(), Score::default());
    let (mut v1_current, mut v2_current) = (Score::default(), Score::default());
    for board in boards {
        let whole = classify(model, &board.strokes).map(|p| p.label);
        let guesses = classify_board(model, &board.strokes);
        v1_current.add(board.current, whole == Some(board.current));
        v2_current.add(board.current, current_label(&guesses) == Some(board.current));
        for (shape, strokes) in &board.shapes {
            v1.add(*shape, whole == Some(*shape));
            let found = guesses
                .iter()
                .any(|g| &g.group.strokes == strokes && g.prediction.as_ref().map(|p| p.label) == Some(*shape));
            v2.add(*shape, found);
        }
    }
    if boards.iter().all(|b| b.shapes.len() == 1) {
        ScenarioResult {
            scenario,
            v1: v1_current,
            v2: v2_current,
            current: None,
        }
    } else {
        ScenarioResult {
            scenario,
            v1,
            v2,
            current: Some((v1_current, v2_current)),
        }
    }
}

fn current_label(guesses: &[BoardGuess]) -> Option<Shape> {
    guesses
        .iter()
        .find(|g| g.group.current)
        .and_then(|g| g.prediction.as_ref())
        .map(|p| p.label)
}

fn single(key: &str, s: Shape, rng: &mut Rng) -> Board {
    let mut extra: Vec<Vec<P>> = Vec::new();
    let parts: Vec<Vec<P>> = match key {
        "few_points" => vec![outline(s, rng, 16, 1.0)],
        "jitter" => vec![outline(s, rng, 60, 6.0)],
        "squash" => vec![
            outline(s, rng, 60, 1.0)
                .into_iter()
                .map(|(x, y)| (x * 0.75, y))
                .collect(),
        ],
        "hooks" => {
            let v = outline(s, rng, 60, 1.0);
            let mut drawn = hook(rng, v[0], 25.0);
            drawn.extend(&v);
            let mut tail = hook(rng, v[v.len() - 1], 25.0);
            tail.reverse();
            drawn.extend(tail);
            vec![drawn]
        }
        "overshoot" => {
            let mut v = outline(s, rng, 60, 1.0);
            let again = v[1..v.len() / 4].to_vec();
            v.extend(again);
            vec![v]
        }
        "stray" => {
            let v = outline(s, rng, 60, 1.0);
            let d = (rng.range(-200.0, 200.0), rng.range(150.0, 220.0));
            extra.push(vec![d, (d.0 + 4.0, d.1 + 3.0)]);
            vec![v]
        }
        "broken" => outline(s, rng, 60, 1.0)
            .chunks(16)
            .map(|c| c[..c.len().saturating_sub(2).max(1)].to_vec())
            .collect(),
        "half" => {
            let v = outline(s, rng, 60, 1.0);
            vec![v[..v.len() / 2].to_vec()]
        }
        _ => vec![outline(s, rng, 60, 1.0)],
    };
    let place = |v: &Vec<P>| place(v, CENTER, 1.0);
    let mut strokes: Vec<Stroke> = extra.iter().map(place).collect();
    let first = strokes.len();
    strokes.extend(parts.iter().map(place));
    Board {
        shapes: vec![(s, (first..strokes.len()).collect())],
        strokes,
        current: s,
    }
}

/// As três classes, em ordem sorteada, em três posições da lousa 640×480 (raio 60 px).
fn three_shapes(rng: &mut Rng) -> Board {
    let mut order = Shape::ALL;
    rng.shuffle(&mut order);
    let strokes: Vec<Stroke> = order
        .iter()
        .enumerate()
        .map(|(slot, &s)| place(&outline(s, rng, 60, 1.0), (110.0 + 210.0 * slot as f32, 240.0), 0.6))
        .collect();
    Board {
        strokes,
        shapes: order.iter().enumerate().map(|(i, &s)| (s, vec![i])).collect(),
        current: order[2],
    }
}

/// Leva um desenho centrado na origem (raio ~100) para a lousa.
fn place(v: &[P], center: P, scale: f32) -> Stroke {
    v.iter()
        .map(|&(x, y)| Point {
            x: center.0 + x * scale,
            y: center.1 + y * scale,
        })
        .collect()
}

/// Contorno fechado "à mão" de raio ~100 em volta da origem, com `n` pontos e tremor `jitter` px.
fn outline(s: Shape, rng: &mut Rng, n: usize, jitter: f32) -> Vec<P> {
    let mut corner = |x: f32, y: f32| (x + rng.normal() * 8.0, y + rng.normal() * 8.0);
    match s {
        Shape::Circle => {
            let phase = rng.range(0.0, std::f32::consts::TAU);
            let aspect = rng.range(0.85, 1.15);
            (0..=n)
                .map(|i| {
                    let t = phase + std::f32::consts::TAU * i as f32 / n as f32;
                    (
                        100.0 * aspect * t.cos() + rng.normal() * jitter,
                        100.0 * t.sin() + rng.normal() * jitter,
                    )
                })
                .collect()
        }
        Shape::Square => {
            let v = [
                corner(-100.0, -100.0),
                corner(100.0, -100.0),
                corner(100.0, 100.0),
                corner(-100.0, 100.0),
            ];
            polygon(&v, rng, n, jitter)
        }
        Shape::Triangle => {
            let v = [corner(0.0, -100.0), corner(100.0, 80.0), corner(-100.0, 80.0)];
            polygon(&v, rng, n, jitter)
        }
    }
}

/// Polígono fechado com mais pontos perto dos cantos (a mão desacelera ao virar).
fn polygon(verts: &[P], rng: &mut Rng, n: usize, jitter: f32) -> Vec<P> {
    let per = n / verts.len();
    let mut out = Vec::with_capacity(n + 1);
    for (i, &a) in verts.iter().enumerate() {
        let b = verts[(i + 1) % verts.len()];
        for j in 0..per {
            let t = 0.5 - 0.5 * (std::f32::consts::PI * j as f32 / per as f32).cos();
            out.push((
                a.0 + (b.0 - a.0) * t + rng.normal() * jitter,
                a.1 + (b.1 - a.1) * t + rng.normal() * jitter,
            ));
        }
    }
    out.push((verts[0].0 + rng.normal() * jitter, verts[0].1 + rng.normal() * jitter));
    out
}

/// Gancho reto de `len` px chegando em `at` por uma direção aleatória.
fn hook(rng: &mut Rng, at: P, len: f32) -> Vec<P> {
    let a = rng.range(0.0, std::f32::consts::TAU);
    (0..5)
        .map(|i| {
            let t = (5 - i) as f32 / 5.0 * len;
            (at.0 + a.cos() * t, at.1 + a.sin() * t)
        })
        .collect()
}

/// `robustness.json`.
pub fn robustness_json(results: &[ScenarioResult], model: &str, seed: u64, per_class: usize) -> Value {
    let scenarios: Vec<Value> = results
        .iter()
        .map(|r| {
            let mut m = Map::new();
            m.insert("key".into(), json!(r.scenario.key));
            m.insert("title".into(), json!(r.scenario.title));
            m.insert("description".into(), json!(r.scenario.description));
            m.insert(
                "metric".into(),
                json!(if r.current.is_some() {
                    "all_shapes"
                } else {
                    "current_group"
                }),
            );
            m.insert("v1".into(), r.v1.to_json());
            m.insert("v2".into(), r.v2.to_json());
            if let Some((v1, v2)) = r.current {
                m.insert(
                    "current_group".into(),
                    json!({ "v1": v1.to_json(), "v2": v2.to_json() }),
                );
            }
            Value::Object(m)
        })
        .collect();
    json!({
        "model": model,
        "seed": seed,
        "samples_per_class": per_class,
        "v1": "classify(lousa inteira)",
        "v2": "classify_board(grupo atual; em three_shapes, cada forma)",
        "segment": { "group_gap": GROUP_GAP, "noise_fraction": NOISE_FRACTION, "min_points": MIN_POINTS },
        "scenarios": scenarios,
    })
}

/// Tabela legível (uma linha por cenário).
pub fn robustness_table(results: &[ScenarioResult]) -> String {
    let mut s = format!("{:<24} {:>7} {:>7}\n", "cenário", "v1", "v2");
    for r in results {
        s += &format!(
            "{:<24} {:>6.1}% {:>6.1}%\n",
            r.scenario.title,
            r.v1.accuracy() * 100.0,
            r.v2.accuracy() * 100.0
        );
        if let Some((v1, v2)) = r.current {
            s += &format!(
                "{:<24} {:>6.1}% {:>6.1}%\n",
                "  (grupo atual)",
                v1.accuracy() * 100.0,
                v2.accuracy() * 100.0
            );
        }
    }
    s
}

/// `robustness.svg`: barras horizontais agrupadas, v1 (azul) × v2 (laranja) por cenário.
pub fn robustness_svg(results: &[ScenarioResult]) -> String {
    const V1: &str = "#257de0";
    const V2: &str = "#f47230";
    const TEXT: &str = "#191919";
    const TEXT_2: &str = "#666666";
    const GRID: &str = "#e6e6e6";
    let (left, plot_w, top, bar, row) = (200.0f32, 480.0f32, 76.0f32, 14.0f32, 44.0f32);
    let w = left + plot_w + 70.0;
    let h = top + row * results.len() as f32 + 40.0;
    let mut s = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"system-ui, sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n<text x=\"16\" y=\"24\" font-size=\"15\" fill=\"{TEXT}\">Robustez — acurácia por cenário (gerador independente do treino)</text>\n<g transform=\"translate(16,48)\"><rect y=\"-10\" width=\"12\" height=\"12\" rx=\"2\" fill=\"{V1}\"/><text x=\"18\" fill=\"{TEXT}\">v1 — classify (lousa inteira)</text><rect x=\"220\" y=\"-10\" width=\"12\" height=\"12\" rx=\"2\" fill=\"{V2}\"/><text x=\"238\" fill=\"{TEXT}\">v2 — classify_board (grupo atual; “três formas”: cada forma)</text></g>\n"
    );
    let bottom = top + row * results.len() as f32;
    for k in 0..=4 {
        let x = left + plot_w * k as f32 / 4.0;
        s += &format!(
            "<line x1=\"{x:.1}\" x2=\"{x:.1}\" y1=\"{}\" y2=\"{bottom}\" stroke=\"{GRID}\"/><text x=\"{x:.1}\" y=\"{}\" text-anchor=\"middle\" fill=\"{TEXT_2}\">{}%</text>\n",
            top - 6.0,
            bottom + 16.0,
            k * 25
        );
    }
    for (i, r) in results.iter().enumerate() {
        let y = top + row * i as f32 + 6.0;
        s += &format!(
            "<text x=\"{}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"{TEXT}\">{}</text>\n",
            left - 10.0,
            y + bar + 3.0,
            xml_escape(r.scenario.title)
        );
        for (k, (name, score, color)) in [("v1", r.v1, V1), ("v2", r.v2, V2)].into_iter().enumerate() {
            let acc = score.accuracy();
            let by = y + k as f32 * (bar + 2.0);
            let bw = (acc * plot_w).max(1.0);
            let pct = acc * 100.0;
            let label = if (pct * 10.0).round() % 10.0 == 0.0 {
                format!("{pct:.0}%")
            } else {
                format!("{pct:.1}%")
            };
            s += &format!(
                "<rect x=\"{left}\" y=\"{by:.1}\" width=\"{bw:.1}\" height=\"{bar}\" rx=\"2\" fill=\"{color}\"><title>{} — {name}: {:.1}% ({}/{})</title></rect>\n<text x=\"{:.1}\" y=\"{:.1}\" fill=\"{TEXT}\" font-size=\"11\">{label}</text>\n",
                xml_escape(r.scenario.title),
                acc * 100.0,
                score.correct.iter().sum::<usize>(),
                score.total.iter().sum::<usize>(),
                left + bw + 4.0,
                by + bar - 3.0,
            );
        }
    }
    s += &format!(
        "<line x1=\"{left}\" x2=\"{left}\" y1=\"{}\" y2=\"{bottom}\" stroke=\"{TEXT_2}\"/>\n",
        top - 2.0
    );
    s + "</svg>\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_math() {
        let mut s = Score::default();
        assert_eq!(s.accuracy(), 0.0);
        s.add(Shape::Circle, true);
        s.add(Shape::Circle, false);
        s.add(Shape::Square, true);
        assert!((s.accuracy() - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(s.class_accuracy(Shape::Circle), 0.5);
        assert_eq!(s.class_accuracy(Shape::Triangle), 0.0);
        assert_eq!(s.to_json()["per_class"]["square"], json!(1.0));
    }

    #[test]
    fn generators_are_deterministic_and_shaped() {
        let mut a = Rng::new(3);
        let mut b = Rng::new(3);
        for sc in SCENARIOS.iter().filter(|s| s.key != "three_shapes") {
            for s in Shape::ALL {
                let (x, y) = (single(sc.key, s, &mut a), single(sc.key, s, &mut b));
                assert_eq!(x.strokes, y.strokes);
                assert_eq!(x.current, s);
                let expected = match sc.key {
                    "stray" => 2,
                    "broken" => 4,
                    _ => 1,
                };
                assert_eq!(x.strokes.len(), expected, "{}", sc.key);
                // Os traços da forma são os últimos (o risco solto vem antes).
                assert_eq!(*x.shapes[0].1.last().unwrap(), x.strokes.len() - 1);
            }
        }
        let board = three_shapes(&mut a);
        assert_eq!(board.strokes.len(), 3);
        let mut classes: Vec<Shape> = board.shapes.iter().map(|(s, _)| *s).collect();
        assert_eq!(board.current, classes[2]);
        classes.sort_by_key(|s| s.index());
        assert_eq!(classes, Shape::ALL.to_vec());
    }

    #[test]
    fn small_run_writes_json_svg_and_table() {
        let model = Model::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/model.json")).unwrap();
        let results = run_robustness(&model, 7, 4);
        assert_eq!(results.len(), SCENARIOS.len());
        for r in &results {
            assert_eq!(r.v1.total.iter().sum::<usize>(), 12, "{}", r.scenario.key);
            assert_eq!(r.current.is_some(), r.scenario.key == "three_shapes");
        }
        // A v2 separa as três formas; a v1 acerta no máximo uma por lousa.
        let three = results.last().unwrap();
        assert!(three.v1.accuracy() <= 1.0 / 3.0 + 1e-6);
        assert!(three.v2.accuracy() > 0.9);
        // Determinístico.
        assert_eq!(run_robustness(&model, 7, 4), results);

        let j = robustness_json(&results, "m.json", 7, 4);
        assert_eq!(j["scenarios"].as_array().unwrap().len(), SCENARIOS.len());
        assert_eq!(j["scenarios"][9]["metric"], "all_shapes");
        assert!(j["scenarios"][9]["current_group"]["v2"]["accuracy"].is_number());
        assert_eq!(j["scenarios"][0]["metric"], "current_group");
        let svg = robustness_svg(&results);
        assert!(svg.starts_with("<svg") && svg.ends_with("</svg>\n"));
        assert_eq!(svg.matches("<title>").count(), 2 * SCENARIOS.len());
        let table = robustness_table(&results);
        assert_eq!(table.lines().count(), 1 + SCENARIOS.len() + 1);
    }
}
