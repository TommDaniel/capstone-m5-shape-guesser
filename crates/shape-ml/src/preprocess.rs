//! Pré-processamento: traços (pontos em qualquer escala) → imagem 28×28 em `[0, 1]`.
//!
//! **Esta é a única implementação** usada tanto para gerar as entradas de treino
//! (a partir dos traços sintéticos do dataset) quanto para servir predições na API
//! (`classify`). Mesma função nos dois lados ⇒ **sem training/serving skew**: o modelo
//! sempre vê imagens produzidas exatamente do mesmo jeito.
//!
//! Passos:
//! 1. Junta todos os pontos finitos e calcula a *bounding box*.
//! 2. Escala pelo **maior lado** da bbox (preserva a proporção: um retângulo continua
//!    retangular, um círculo não vira elipse). Se a bbox é degenerada (um ponto só),
//!    a escala é 0 e tudo cai no centro — nunca dividimos por zero. Uma linha reta tem
//!    um lado 0 e o outro > 0: funciona normalmente (vira uma linha centralizada).
//! 3. Centraliza a bbox na grade, deixando uma margem de `MARGIN` pixels.
//! 4. Desenha cada segmento com um pincel suave (anti-aliasing): intensidade 1 até
//!    `BRUSH_CORE` px do segmento, caindo linearmente até 0 em `BRUSH_RADIUS` px.
//!    Pixels de segmentos sobrepostos ficam com o máximo (não somam, para não saturar).
//!
//! Coordenadas: `x` cresce para a direita e `y` para baixo (como no canvas). Como a
//! mesma convenção é usada no gerador, a orientação "triângulo com ponta para cima"
//! é consistente entre treino e uso real.

use super::{Point, Stroke};

pub const GRID: usize = 28;
pub const INPUT_SIZE: usize = GRID * GRID;
/// Abaixo disso não há "tinta" suficiente para palpitar.
pub const MIN_POINTS: usize = 3;
/// Margem (em pixels da grade) entre a bbox do desenho e a borda da imagem.
pub const MARGIN: f32 = 3.0;
/// Até esta distância do traço o pixel recebe intensidade 1.
pub const BRUSH_CORE: f32 = 0.5;
/// A partir desta distância o pixel não recebe tinta (borda suave entre CORE e RADIUS).
pub const BRUSH_RADIUS: f32 = 1.5;

/// Total de pontos em todos os traços.
pub fn point_count(strokes: &[Stroke]) -> usize {
    strokes.iter().map(Vec::len).sum()
}

/// Rasteriza os traços numa grade GRID×GRID em [0,1] (bbox → centraliza → escala preservando aspecto).
///
/// Saída em ordem row-major: o pixel (linha `r`, coluna `c`) está em `r * GRID + c`.
/// Traços vazios e pontos não finitos (NaN/inf) são ignorados; sem pontos ⇒ imagem toda 0.
pub fn rasterize(strokes: &[Stroke]) -> Vec<f32> {
    let mut img = vec![0.0f32; INPUT_SIZE];
    let clean: Vec<Vec<Point>> = strokes
        .iter()
        .map(|s| {
            s.iter()
                .copied()
                .filter(|p| p.x.is_finite() && p.y.is_finite())
                .collect::<Vec<_>>()
        })
        .filter(|s: &Vec<Point>| !s.is_empty())
        .collect();
    if clean.is_empty() {
        return img;
    }

    // 1. Bounding box.
    let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
    let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in clean.iter().flatten() {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    // 2. Escala pelo maior lado (em f64 para coordenadas enormes não perderem precisão).
    let side = (max_x - min_x).max(max_y - min_y) as f64;
    let target = GRID as f64 - 2.0 * MARGIN as f64;
    let scale = if side > 1e-9 { target / side } else { 0.0 };
    // 3. Centro da bbox → centro da grade.
    let cx = (min_x as f64 + max_x as f64) / 2.0;
    let cy = (min_y as f64 + max_y as f64) / 2.0;
    let half = GRID as f64 / 2.0;
    let to_grid = |p: &Point| -> (f32, f32) {
        (
            ((p.x as f64 - cx) * scale + half) as f32,
            ((p.y as f64 - cy) * scale + half) as f32,
        )
    };

    // 4. Desenha os segmentos (um traço de 1 ponto vira um "ponto" do pincel).
    for stroke in &clean {
        let pts: Vec<(f32, f32)> = stroke.iter().map(to_grid).collect();
        if pts.len() == 1 {
            draw_segment(&mut img, pts[0], pts[0]);
        }
        for w in pts.windows(2) {
            draw_segment(&mut img, w[0], w[1]);
        }
    }
    img
}

/// Pinta o segmento a→b com o pincel suave, só olhando os pixels perto dele.
fn draw_segment(img: &mut [f32], a: (f32, f32), b: (f32, f32)) {
    let r = BRUSH_RADIUS;
    let x0 = (a.0.min(b.0) - r).floor().max(0.0) as usize;
    let x1 = ((a.0.max(b.0) + r).ceil().max(0.0) as usize).min(GRID - 1);
    let y0 = (a.1.min(b.1) - r).floor().max(0.0) as usize;
    let y1 = ((a.1.max(b.1) + r).ceil().max(0.0) as usize).min(GRID - 1);
    for row in y0..=y1 {
        for col in x0..=x1 {
            // Centro do pixel.
            let p = (col as f32 + 0.5, row as f32 + 0.5);
            let d = distance_to_segment(p, a, b);
            let v = ((BRUSH_RADIUS - d) / (BRUSH_RADIUS - BRUSH_CORE)).clamp(0.0, 1.0);
            let px = &mut img[row * GRID + col];
            if v > *px {
                *px = v;
            }
        }
    }
}

/// Distância euclidiana do ponto `p` ao segmento `a→b` (projeção limitada a [0,1]).
fn distance_to_segment(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (qx, qy) = (a.0 + t * dx, a.1 + t * dy);
    ((p.0 - qx).powi(2) + (p.1 - qy).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(x: f32, y: f32) -> Point {
        Point { x, y }
    }

    fn square(x0: f32, y0: f32, s: f32) -> Vec<Stroke> {
        vec![vec![
            pt(x0, y0),
            pt(x0 + s, y0),
            pt(x0 + s, y0 + s),
            pt(x0, y0 + s),
            pt(x0, y0),
        ]]
    }

    fn ink(img: &[f32]) -> f32 {
        img.iter().sum()
    }

    #[test]
    fn values_in_unit_interval_and_size() {
        let img = rasterize(&square(10.0, 20.0, 100.0));
        assert_eq!(img.len(), INPUT_SIZE);
        assert!(img.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(ink(&img) > 20.0);
        assert!(img.contains(&1.0));
    }

    #[test]
    fn translation_and_scale_invariant() {
        let a = rasterize(&square(0.0, 0.0, 50.0));
        let b = rasterize(&square(1234.5, -77.0, 50.0));
        let c = rasterize(&square(3.0, 4.0, 5000.0));
        for i in 0..INPUT_SIZE {
            assert!((a[i] - b[i]).abs() < 1e-4);
            assert!((a[i] - c[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn aspect_ratio_preserved_and_centered() {
        // Retângulo largo 2:1 → altura ≈ metade da largura na grade.
        let img = rasterize(&[vec![
            pt(0.0, 0.0),
            pt(200.0, 0.0),
            pt(200.0, 100.0),
            pt(0.0, 100.0),
            pt(0.0, 0.0),
        ]]);
        let rows_with_ink: Vec<usize> = (0..GRID)
            .filter(|r| (0..GRID).any(|c| img[r * GRID + c] > 0.5))
            .collect();
        let cols_with_ink: Vec<usize> = (0..GRID)
            .filter(|c| (0..GRID).any(|r| img[r * GRID + c] > 0.5))
            .collect();
        let h = rows_with_ink.len();
        let w = cols_with_ink.len();
        assert!(w > h + 6, "w={w} h={h}");
        // Centralizado verticalmente: margens de cima e de baixo iguais.
        let top = rows_with_ink[0];
        let bottom = GRID - 1 - rows_with_ink[h - 1];
        assert!(top.abs_diff(bottom) <= 1);
    }

    #[test]
    fn degenerate_inputs() {
        // Sem traços / traços vazios / pontos inválidos → tudo zero.
        assert!(rasterize(&[]).iter().all(|&v| v == 0.0));
        assert!(rasterize(&[vec![], vec![]]).iter().all(|&v| v == 0.0));
        assert!(
            rasterize(&[vec![pt(f32::NAN, 1.0), pt(1.0, f32::INFINITY)]])
                .iter()
                .all(|&v| v == 0.0)
        );
        // Um ponto só (ou vários iguais): mancha no centro, sem NaN.
        let dot = rasterize(&[vec![pt(5.0, 5.0)], vec![pt(5.0, 5.0)]]);
        assert!(dot.iter().all(|v| v.is_finite()));
        // O centro da grade (14,14) é um canto de pixel: os 4 vizinhos recebem tinta igual.
        assert!(dot[14 * GRID + 14] > 0.7 && dot[13 * GRID + 13] == dot[14 * GRID + 14]);
        assert!(ink(&dot) < 10.0);
        // Linha horizontal: bbox com altura 0.
        let line = rasterize(&[vec![pt(0.0, 3.0), pt(10.0, 3.0)]]);
        assert!(line.iter().all(|v| v.is_finite()));
        assert_eq!(line[14 * GRID + 14], 1.0);
        assert_eq!(line[3 * GRID + 14], 0.0);
        // Coordenadas gigantes.
        let huge = rasterize(&square(1e30, 1e30, 1e30));
        assert!(huge.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn point_count_sums_strokes() {
        assert_eq!(point_count(&[vec![pt(0.0, 0.0)], vec![], vec![pt(1.0, 1.0); 3]]), 4);
    }

    #[test]
    fn distance_helper() {
        assert!((distance_to_segment((0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)) - 1.0).abs() < 1e-6);
        assert!((distance_to_segment((3.0, 0.0), (-1.0, 0.0), (1.0, 0.0)) - 2.0).abs() < 1e-6);
        assert!((distance_to_segment((0.0, 2.0), (0.0, 0.0), (0.0, 0.0)) - 2.0).abs() < 1e-6);
    }
}
