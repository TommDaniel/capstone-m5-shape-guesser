//! Gerador sintético de **traços** (não de pixels) que imita desenho com pinça na webcam.
//!
//! Por que traços? Porque o modelo em produção recebe traços: gerando traços e passando
//! pelo **mesmo** `preprocess::rasterize`, treino e uso real ficam idênticos.
//!
//! Receita de uma amostra:
//! 1. **Molde ideal fechado** da forma (num quadrado ~unitário, y para baixo):
//!    - círculo: elipse (proporção 0.8–1.25) com "ondulação" de baixa frequência no raio;
//!    - quadrado: retângulo levemente irregular (proporção 0.8–1.25), cantos que podem
//!      ser arredondados, "passados do ponto" (overshoot) ou vivos;
//!    - triângulo: equilátero, isósceles ou retângulo, com vértices perturbados.
//! 2. **Rotação**: ±`rotation_deg` (30°). Triângulos e círculos às vezes recebem rotação
//!    livre (`free_rotation_prob`). Quadrados **nunca** passam de ±30°: um quadrado a 45°
//!    é um "losango", que tratamos como fora da distribuição (ver README, limitações).
//! 3. **Ponto inicial e sentido** aleatórios (polígonos começam num vértice 70% das vezes).
//! 4. **Fechamento imperfeito**: o caminho termina antes (folga) ou depois (sobreposição)
//!    do ponto inicial — `close_min..close_max` do perímetro.
//! 5. **Desenho parcial**: mantém só a fração `completion` do caminho (por comprimento
//!    de arco). Com probabilidade `complete_prob` a forma é completa (1.0); senão
//!    `completion ~ U(completion_min, 1)`. É isso que ensina o modelo a **chutar cedo**.
//! 6. **Amostragem irregular** dos pontos (velocidade da mão varia), **tremor** (ruído
//!    gaussiano por ponto) e **oscilação lenta** (senoides ao longo do arco).
//! 7. Escala/posição aleatórias em "pixels de canvas" e, às vezes, **quebra em 2 traços**
//!    (a pinça abriu no meio do desenho).

use serde::{Deserialize, Serialize};

use super::{V2, dist, point_at, polyline_length, prefix_by_length};
use crate::utils::rng::Rng;
use crate::{Point, Shape, Stroke};

/// Parâmetros do gerador (gravados no `manifest.json` para reprodutibilidade).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratorParams {
    /// Rotação máxima (graus, ±) para todas as formas.
    pub rotation_deg: f32,
    /// Probabilidade de rotação livre (0–360°) para círculos e triângulos.
    pub free_rotation_prob: f32,
    /// Faixa de proporção largura/altura de quadrados e círculos.
    pub aspect_min: f32,
    pub aspect_max: f32,
    /// Menor fração de desenho gerada.
    pub completion_min: f32,
    /// Probabilidade de a amostra ser a forma completa (completion = 1).
    pub complete_prob: f32,
    /// Fechamento: fração do perímetro (negativo = folga, positivo = passa do início).
    pub close_min: f32,
    pub close_max: f32,
    /// Probabilidade de quebrar em dois traços.
    pub split_prob: f32,
    /// Desvio-padrão do tremor (fração do tamanho da forma).
    pub tremor_min: f32,
    pub tremor_max: f32,
    /// Amplitude da oscilação lenta (fração do tamanho).
    pub wobble_min: f32,
    pub wobble_max: f32,
    /// Raio máximo de arredondamento de cantos (fração do lado).
    pub corner_round_max: f32,
    /// Overshoot máximo nos cantos (fração do lado).
    pub corner_overshoot_max: f32,
    /// Faixa do número de pontos de uma forma completa.
    pub points_min: usize,
    pub points_max: usize,
    /// Faixa de tamanho (px) e tamanho do canvas virtual.
    pub size_min: f32,
    pub size_max: f32,
    pub canvas_width: f32,
    pub canvas_height: f32,
}

impl Default for GeneratorParams {
    fn default() -> Self {
        GeneratorParams {
            rotation_deg: 30.0,
            free_rotation_prob: 0.15,
            aspect_min: 0.8,
            aspect_max: 1.25,
            completion_min: 0.2,
            complete_prob: 0.3,
            close_min: -0.06,
            close_max: 0.10,
            split_prob: 0.15,
            tremor_min: 0.002,
            tremor_max: 0.012,
            wobble_min: 0.005,
            wobble_max: 0.03,
            corner_round_max: 0.2,
            corner_overshoot_max: 0.08,
            points_min: 30,
            points_max: 140,
            size_min: 60.0,
            size_max: 420.0,
            canvas_width: 800.0,
            canvas_height: 600.0,
        }
    }
}

/// Uma amostra gerada: rótulo, fração desenhada e os traços (em pixels de canvas).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub label: Shape,
    pub completion: f32,
    pub strokes: Vec<Stroke>,
}

/// Gera uma amostra. `completion` força a fração desenhada (usado nas prévias);
/// `None` sorteia conforme `params`.
pub fn generate_sample(label: Shape, rng: &mut Rng, params: &GeneratorParams, completion: Option<f32>) -> Sample {
    // 1–2. Molde fechado já rotacionado; começa no ponto inicial escolhido.
    let closed = closed_template(label, rng, params);
    let perimeter = polyline_length(&closed);

    // 3. Sentido aleatório e ponto inicial.
    let mut loop_pts = closed;
    if rng.chance(0.5) {
        loop_pts.reverse();
    }
    let start = if label != Shape::Circle && rng.chance(0.7) {
        rng.range(-0.01, 0.01).rem_euclid(1.0) * perimeter
    } else {
        rng.range(0.0, 1.0) * perimeter
    };

    // 4. Caminho completo = perímetro × (1 + fechamento), percorrido a partir de `start`.
    let close = rng.range(params.close_min, params.close_max);
    let full_len = perimeter * (1.0 + close);
    // 5. Fração desenhada.
    let completion = completion.unwrap_or_else(|| {
        if rng.chance(params.complete_prob) {
            1.0
        } else {
            rng.range(params.completion_min, 1.0)
        }
    });
    let drawn_len = full_len * completion;

    // 6. Amostragem irregular ao longo do arco + ruídos.
    let n_full = params.points_min + rng.below(params.points_max - params.points_min + 1);
    let base_step = full_len / n_full as f32;
    let tremor = rng.range(params.tremor_min, params.tremor_max);
    let wobble = rng.range(params.wobble_min, params.wobble_max);
    let (f1, f2) = (rng.range(0.5, 2.5), rng.range(0.5, 2.5));
    let (ph1, ph2) = (
        rng.range(0.0, std::f32::consts::TAU),
        rng.range(0.0, std::f32::consts::TAU),
    );
    let speed_phase = rng.range(0.0, std::f32::consts::TAU);

    // 7. (sorteado antes do laço para não depender do nº de pontos) Escala/posição no canvas.
    let size = rng.range(params.size_min, params.size_max);
    let margin = size / 2.0 + 5.0;
    let cx = rng.range(margin, (params.canvas_width - margin).max(margin + 1.0));
    let cy = rng.range(margin, (params.canvas_height - margin).max(margin + 1.0));

    let mut pts: Vec<V2> = Vec::new();
    let mut s = 0.0f32;
    loop {
        let along = (start + s).rem_euclid(perimeter);
        let p = point_at(&loop_pts, along);
        let u = s / full_len; // posição relativa no desenho
        let wob = (
            wobble * (std::f32::consts::TAU * f1 * u + ph1).sin(),
            wobble * (std::f32::consts::TAU * f2 * u + ph2).cos(),
        );
        pts.push((p.0 + wob.0 + tremor * rng.normal(), p.1 + wob.1 + tremor * rng.normal()));
        if s >= drawn_len {
            break;
        }
        // Velocidade varia suavemente (mão acelera nas retas) + jitter log-normal.
        let speed = 1.0 + 0.4 * (std::f32::consts::TAU * 1.5 * u + speed_phase).sin();
        let step = base_step * speed * (0.35 * rng.normal()).exp();
        s = (s + step.max(base_step * 0.2)).min(drawn_len);
    }

    // 7. Para pixels de canvas.
    let to_px = |p: V2| Point {
        x: round2(cx + p.0 * size),
        y: round2(cy + p.1 * size),
    };

    let mut strokes: Vec<Stroke> = Vec::new();
    if pts.len() >= 10 && rng.chance(params.split_prob) {
        // Pinça abriu: corta, perde 0–2 pontos e o 2º traço recomeça levemente deslocado.
        let cut = 3 + rng.below(pts.len() - 6);
        let skip = rng.below(3);
        let shift = (rng.normal() * 0.01, rng.normal() * 0.01);
        strokes.push(pts[..cut].iter().map(|&p| to_px(p)).collect());
        strokes.push(
            pts[cut + skip..]
                .iter()
                .map(|&p| to_px((p.0 + shift.0, p.1 + shift.1)))
                .collect(),
        );
    } else {
        strokes.push(pts.into_iter().map(to_px).collect());
    }

    Sample {
        label,
        completion: (completion * 1000.0).round() / 1000.0,
        strokes,
    }
}

/// Arredonda para 2 casas (JSON menor; a reprodutibilidade vem da seed).
fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

/// Molde fechado (último ponto = primeiro), centrado em (0,0), tamanho ~1, rotacionado.
fn closed_template(label: Shape, rng: &mut Rng, params: &GeneratorParams) -> Vec<V2> {
    let free = label != Shape::Square && rng.chance(params.free_rotation_prob);
    let angle = if free {
        rng.range(0.0, std::f32::consts::TAU)
    } else {
        rng.range(-params.rotation_deg, params.rotation_deg).to_radians()
    };
    let raw = match label {
        Shape::Circle => circle_template(rng, params),
        Shape::Square => {
            let aspect = rng.range(params.aspect_min, params.aspect_max);
            let (w, h) = if aspect >= 1.0 {
                (1.0, 1.0 / aspect)
            } else {
                (aspect, 1.0)
            };
            let j = 0.04;
            let verts = vec![
                (-w / 2.0 + rng.normal() * j, -h / 2.0 + rng.normal() * j),
                (w / 2.0 + rng.normal() * j, -h / 2.0 + rng.normal() * j),
                (w / 2.0 + rng.normal() * j, h / 2.0 + rng.normal() * j),
                (-w / 2.0 + rng.normal() * j, h / 2.0 + rng.normal() * j),
            ];
            polygon_path(&rotate_start(verts, rng), rng, params)
        }
        Shape::Triangle => {
            let verts = triangle_vertices(rng);
            polygon_path(&rotate_start(verts, rng), rng, params)
        }
    };
    let (sin, cos) = angle.sin_cos();
    let rotated: Vec<V2> = raw
        .iter()
        .map(|&(x, y)| (x * cos - y * sin, x * sin + y * cos))
        .collect();
    normalize_unit(rotated)
}

/// Escolhe qual vértice é o inicial (o polígono começa a ser desenhado por ele).
fn rotate_start(mut verts: Vec<V2>, rng: &mut Rng) -> Vec<V2> {
    let k = rng.below(verts.len());
    verts.rotate_left(k);
    verts
}

/// Elipse com ondulação no raio (harmônicos 2 e 3) — círculos à mão nunca são perfeitos.
fn circle_template(rng: &mut Rng, params: &GeneratorParams) -> Vec<V2> {
    let aspect = rng.range(params.aspect_min, params.aspect_max);
    let (a2, a3) = (rng.range(0.0, 0.06), rng.range(0.0, 0.05));
    let (p2, p3) = (
        rng.range(0.0, std::f32::consts::TAU),
        rng.range(0.0, std::f32::consts::TAU),
    );
    let n = 96;
    (0..=n)
        .map(|i| {
            let t = std::f32::consts::TAU * i as f32 / n as f32;
            let r = 0.5 * (1.0 + a2 * (2.0 * t + p2).cos() + a3 * (3.0 * t + p3).cos());
            (r * aspect.sqrt() * t.cos(), r / aspect.sqrt() * t.sin())
        })
        .collect()
}

/// Três variações de triângulo, com ponta para cima (y negativo = cima no canvas).
fn triangle_vertices(rng: &mut Rng) -> Vec<V2> {
    let j = 0.05;
    let mut v = match rng.below(3) {
        // Equilátero.
        0 => vec![(0.0, -0.577), (0.5, 0.289), (-0.5, 0.289)],
        // Isósceles com altura/base variáveis.
        1 => {
            let h = rng.range(0.6, 1.3);
            let b = rng.range(0.7, 1.3);
            vec![(0.0, -h / 2.0), (b / 2.0, h / 2.0), (-b / 2.0, h / 2.0)]
        }
        // Retângulo (ângulo reto embaixo, à esquerda ou à direita).
        _ => {
            let (w, h) = (rng.range(0.7, 1.2), rng.range(0.7, 1.2));
            let sx = if rng.chance(0.5) { 1.0 } else { -1.0 };
            vec![
                (-sx * w / 2.0, -h / 2.0),
                (sx * w / 2.0, h / 2.0),
                (-sx * w / 2.0, h / 2.0),
            ]
        }
    };
    for p in &mut v {
        p.0 += rng.normal() * j;
        p.1 += rng.normal() * j;
    }
    v
}

/// Converte vértices num caminho fechado, tratando cada canto como
/// arredondado (Bézier quadrática), com overshoot (passa do vértice) ou vivo.
fn polygon_path(verts: &[V2], rng: &mut Rng, params: &GeneratorParams) -> Vec<V2> {
    let n = verts.len();
    let mut path: Vec<V2> = Vec::new();
    for k in 0..n {
        let prev = verts[(k + n - 1) % n];
        let v = verts[k];
        let next = verts[(k + 1) % n];
        let side = dist(prev, v).min(dist(v, next)).max(1e-6);
        let d_in = (
            (v.0 - prev.0) / dist(prev, v).max(1e-6),
            (v.1 - prev.1) / dist(prev, v).max(1e-6),
        );
        let d_out = (
            (next.0 - v.0) / dist(v, next).max(1e-6),
            (next.1 - v.1) / dist(v, next).max(1e-6),
        );
        let style = rng.next_f32();
        if style < 0.5 {
            // Arredondado: de v − r·d_in até v + r·d_out com controle em v.
            let r = rng.range(0.02, params.corner_round_max) * side;
            let a = (v.0 - r * d_in.0, v.1 - r * d_in.1);
            let b = (v.0 + r * d_out.0, v.1 + r * d_out.1);
            for i in 0..=6 {
                let t = i as f32 / 6.0;
                let q0 = super::lerp(a, v, t);
                let q1 = super::lerp(v, b, t);
                path.push(super::lerp(q0, q1, t));
            }
        } else if style < 0.75 {
            // Overshoot: a linha passa um pouco do canto antes de virar.
            let e = rng.range(0.01, params.corner_overshoot_max) * side;
            path.push((v.0 + e * d_in.0, v.1 + e * d_in.1));
        } else {
            path.push(v);
        }
    }
    // Começa exatamente no 1º canto (ponto do meio da curva, se arredondado) e fecha.
    let first = path[0];
    path.push(first);
    path
}

/// Centraliza a bbox em (0,0) e escala para o maior lado = 1.
fn normalize_unit(pts: Vec<V2>) -> Vec<V2> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in &pts {
        x0 = x0.min(p.0);
        y0 = y0.min(p.1);
        x1 = x1.max(p.0);
        y1 = y1.max(p.1);
    }
    let s = (x1 - x0).max(y1 - y0).max(1e-6);
    let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    pts.into_iter().map(|(x, y)| ((x - cx) / s, (y - cy) / s)).collect()
}

/// Caminho truncado por comprimento — reexportado para quem quiser montar amostras à mão.
pub fn truncate_path(path: &[V2], frac: f32) -> Vec<V2> {
    prefix_by_length(path, polyline_length(path) * frac)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::{MIN_POINTS, point_count};

    #[test]
    fn deterministic_per_seed() {
        let p = GeneratorParams::default();
        for shape in Shape::ALL {
            let a = generate_sample(shape, &mut Rng::new(5), &p, None);
            let b = generate_sample(shape, &mut Rng::new(5), &p, None);
            assert_eq!(a, b);
            let c = generate_sample(shape, &mut Rng::new(6), &p, None);
            assert_ne!(a, c);
        }
    }

    #[test]
    fn samples_are_valid() {
        let p = GeneratorParams::default();
        let mut rng = Rng::new(1);
        let mut splits = 0;
        let mut complete = 0;
        for i in 0..600 {
            let shape = Shape::ALL[i % 3];
            let s = generate_sample(shape, &mut rng, &p, None);
            assert_eq!(s.label, shape);
            assert!((p.completion_min..=1.0).contains(&s.completion));
            assert!(point_count(&s.strokes) >= MIN_POINTS, "{:?}", s.completion);
            assert!(s.strokes.iter().all(|st| !st.is_empty()));
            for pt in s.strokes.iter().flatten() {
                assert!(pt.x.is_finite() && pt.y.is_finite());
                assert!((-50.0..p.canvas_width + 50.0).contains(&pt.x));
                assert!((-50.0..p.canvas_height + 50.0).contains(&pt.y));
            }
            splits += (s.strokes.len() == 2) as usize;
            complete += (s.completion == 1.0) as usize;
        }
        assert!(splits > 30 && splits < 150, "splits {splits}");
        assert!(complete > 120 && complete < 260, "complete {complete}");
    }

    /// Desenho parcial tem menos "tinta" (comprimento) que o completo da mesma seed.
    #[test]
    fn completion_truncates_length() {
        let p = GeneratorParams {
            split_prob: 0.0,
            ..GeneratorParams::default()
        };
        let len = |s: &Sample| {
            let v: Vec<V2> = s.strokes[0].iter().map(|p| (p.x, p.y)).collect();
            polyline_length(&v)
        };
        for shape in Shape::ALL {
            let full = generate_sample(shape, &mut Rng::new(3), &p, Some(1.0));
            let half = generate_sample(shape, &mut Rng::new(3), &p, Some(0.5));
            assert_eq!(half.completion, 0.5);
            let ratio = len(&half) / len(&full);
            assert!((0.35..0.7).contains(&ratio), "{shape:?} ratio {ratio}");
        }
    }

    #[test]
    fn truncate_path_helper() {
        let path = vec![(0.0, 0.0), (10.0, 0.0)];
        assert_eq!(truncate_path(&path, 0.3), vec![(0.0, 0.0), (3.0, 0.0)]);
        let unit = normalize_unit(vec![(2.0, 2.0), (6.0, 4.0)]);
        assert_eq!(unit, vec![(-0.5, -0.25), (0.5, 0.25)]);
    }
}
