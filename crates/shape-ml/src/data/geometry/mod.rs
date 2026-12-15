//! Geometria de caminhos (polilinhas): comprimento, reamostragem e truncamento por
//! comprimento de arco. Usado pelo gerador e pela métrica de "palpite precoce".

pub mod generator;

use crate::{Point, Stroke};

/// Vetor 2D simples usado internamente pelo gerador.
pub type V2 = (f32, f32);

pub fn dist(a: V2, b: V2) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

pub fn lerp(a: V2, b: V2, t: f32) -> V2 {
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

/// Comprimento total da polilinha.
pub fn polyline_length(path: &[V2]) -> f32 {
    path.windows(2).map(|w| dist(w[0], w[1])).sum()
}

/// Ponto a uma distância `s` (comprimento de arco) do início. `s` é limitado a [0, L].
pub fn point_at(path: &[V2], s: f32) -> V2 {
    let mut acc = 0.0;
    for w in path.windows(2) {
        let d = dist(w[0], w[1]);
        if acc + d >= s && d > 0.0 {
            return lerp(w[0], w[1], (s - acc) / d);
        }
        acc += d;
    }
    *path.last().expect("caminho vazio")
}

/// Prefixo do caminho com comprimento `len` (o último ponto é interpolado).
pub fn prefix_by_length(path: &[V2], len: f32) -> Vec<V2> {
    let mut out = Vec::new();
    let Some(&first) = path.first() else {
        return out;
    };
    out.push(first);
    let mut acc = 0.0;
    for w in path.windows(2) {
        let d = dist(w[0], w[1]);
        if acc + d >= len {
            if d > 0.0 && len > acc {
                out.push(lerp(w[0], w[1], (len - acc) / d));
            }
            return out;
        }
        acc += d;
        out.push(w[1]);
    }
    out
}

/// Reamostra o caminho em `n` pontos igualmente espaçados (n ≥ 2).
pub fn resample_uniform(path: &[V2], n: usize) -> Vec<V2> {
    let total = polyline_length(path);
    (0..n)
        .map(|i| point_at(path, total * i as f32 / (n - 1) as f32))
        .collect()
}

/// Mantém só a fração `frac` (0..=1) do desenho, medida em comprimento de arco ao longo
/// dos traços na ordem em que foram desenhados. Simula "o desenho até agora".
///
/// Traços com um único ponto contam com comprimento 0 (são mantidos se alcançados).
pub fn truncate_strokes(strokes: &[Stroke], frac: f32) -> Vec<Stroke> {
    let to_v = |s: &Stroke| s.iter().map(|p| (p.x, p.y)).collect::<Vec<V2>>();
    let total: f32 = strokes.iter().map(|s| polyline_length(&to_v(s))).sum();
    let mut budget = total * frac.clamp(0.0, 1.0);
    let mut out = Vec::new();
    for s in strokes {
        if s.is_empty() {
            continue;
        }
        let v = to_v(s);
        let len = polyline_length(&v);
        if len <= budget {
            out.push(s.clone());
            budget -= len;
        } else {
            let part = prefix_by_length(&v, budget);
            out.push(part.into_iter().map(|(x, y)| Point { x, y }).collect());
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_point_prefix_resample() {
        let p = vec![(0.0, 0.0), (3.0, 0.0), (3.0, 4.0)];
        assert_eq!(polyline_length(&p), 7.0);
        assert_eq!(point_at(&p, 5.0), (3.0, 2.0));
        assert_eq!(point_at(&p, 100.0), (3.0, 4.0));
        let pre = prefix_by_length(&p, 4.0);
        assert_eq!(pre, vec![(0.0, 0.0), (3.0, 0.0), (3.0, 1.0)]);
        assert_eq!(prefix_by_length(&p, 3.0), vec![(0.0, 0.0), (3.0, 0.0)]);
        assert_eq!(prefix_by_length(&p, 50.0), p);
        assert!(prefix_by_length(&[], 1.0).is_empty());
        let r = resample_uniform(&p, 8);
        assert_eq!(r.len(), 8);
        assert_eq!(r[0], (0.0, 0.0));
        assert!(dist(r[7], (3.0, 4.0)) < 1e-5);
    }

    #[test]
    fn truncate_across_strokes() {
        let pt = |x: f32, y: f32| Point { x, y };
        let strokes = vec![
            vec![pt(0.0, 0.0), pt(10.0, 0.0)],
            vec![],
            vec![pt(0.0, 5.0), pt(10.0, 5.0)],
        ];
        let half = truncate_strokes(&strokes, 0.5);
        assert_eq!(half.len(), 2);
        assert_eq!(half[0].len(), 2);
        assert_eq!(half[1], vec![pt(0.0, 5.0)]);
        let q = truncate_strokes(&strokes, 0.25);
        assert_eq!(q, vec![vec![pt(0.0, 0.0), pt(5.0, 0.0)]]);
        assert_eq!(truncate_strokes(&strokes, 1.0).len(), 2);
    }
}
