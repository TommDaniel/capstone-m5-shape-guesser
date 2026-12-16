//! Lousa com várias formas: separa os traços em **grupos** (uma forma cada), descarta
//! riscos soltos e classifica cada grupo com o [`classify`] de sempre.
//!
//! Por que existe: o modelo foi treinado com **uma** forma por imagem. Se a lousa tem um
//! quadrado e um círculo, o `rasterize` junta tudo numa imagem só e o modelo vê um desenho
//! que nunca viu (no teste de estresse, três formas viravam sempre "triangle"). Um risco
//! pequeno longe do desenho também estraga tudo: ele estica a bbox, e a forma de verdade é
//! encolhida num canto da grade 28×28 (acurácia caía para 47%). Em vez de retreinar,
//! entregamos ao modelo o que ele sabe ler: uma forma por vez.
//!
//! Regras (docs/CONTRACTS.md, "v2"):
//! - **Agrupamento** por *union-find*: os traços `i` e `j` vão para o mesmo grupo se as
//!   bboxes dos dois estão a no máximo `GROUP_GAP × max(lado maior de i, lado maior
//!   de j) + 1e-3` de distância (em x e em y). É transitivo (A toca B, B toca C ⇒ A, B, C juntos).
//!   A folga é relativa ao tamanho do traço: assim um traço quebrado (pinça que abriu por
//!   um instante) continua na mesma forma em qualquer escala.
//! - **Grupo atual** (`current`): o que contém o último traço não vazio — é o que o usuário
//!   está desenhando agora.
//! - **Ruído**: um grupo que não é o atual é descartado se o seu lado maior é menor que
//!   `NOISE_FRACTION ×` o lado maior do maior grupo, ou se tem menos de `MIN_POINTS` pontos.
//!   O grupo atual nunca é descartado: toda forma começa pequena.

use serde::Serialize;

use crate::preprocess::MIN_POINTS;
use crate::{Model, Point, Prediction, Stroke, classify};

/// Folga de agrupamento, como fração do lado maior do maior dos dois traços.
pub const GROUP_GAP: f32 = 0.15;
/// Um grupo (não atual) menor que esta fração do maior grupo é tratado como ruído.
pub const NOISE_FRACTION: f32 = 0.2;
/// Folga absoluta: pontos isolados (bbox de lado 0) no mesmo lugar ainda se juntam.
const ABS_GAP: f32 = 1e-3;

/// Caixa alinhada aos eixos, no mesmo sistema de coordenadas dos pontos recebidos.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl BBox {
    /// Bbox dos pontos finitos do traço (`None` se não houver nenhum).
    pub fn of(points: &[Point]) -> Option<BBox> {
        let mut finite = points.iter().filter(|p| p.x.is_finite() && p.y.is_finite());
        let first = finite.next()?;
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (first.x, first.y, first.x, first.y);
        for p in finite {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        Some(BBox {
            x: min_x,
            y: min_y,
            width: max_x - min_x,
            height: max_y - min_y,
        })
    }

    pub fn longest_side(&self) -> f32 {
        self.width.max(self.height)
    }

    /// Menor caixa que contém as duas.
    pub fn union(&self, other: &BBox) -> BBox {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        BBox {
            x,
            y,
            width: (self.x + self.width).max(other.x + other.width) - x,
            height: (self.y + self.height).max(other.y + other.height) - y,
        }
    }

    /// A distância entre as duas caixas (em x e em y) é no máximo `margin`?
    fn near(&self, other: &BBox, margin: f32) -> bool {
        let reach = margin;
        self.x <= other.x + other.width + reach
            && other.x <= self.x + self.width + reach
            && self.y <= other.y + other.height + reach
            && other.y <= self.y + self.height + reach
    }
}

/// Uma forma na lousa: os traços que a compõem (índices na entrada) e onde ela está.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ShapeGroup {
    /// Índices (crescentes) dos traços em `strokes`.
    pub strokes: Vec<usize>,
    pub bbox: BBox,
    /// Total de pontos dos traços do grupo.
    pub points: usize,
    /// `true` no grupo do último traço não vazio (o que está sendo desenhado).
    pub current: bool,
}

/// Um grupo e o palpite do modelo para ele (`None` = pouca tinta).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BoardGuess {
    pub group: ShapeGroup,
    pub prediction: Option<Prediction>,
}

/// Agrupa os traços em formas e descarta o ruído. Ordem: pelo 1º traço de cada grupo.
///
/// Traços sem nenhum ponto finito não entram em grupo algum.
pub fn group_strokes(strokes: &[Stroke]) -> Vec<ShapeGroup> {
    let boxes: Vec<Option<BBox>> = strokes.iter().map(|s| BBox::of(s)).collect();
    let mut parent: Vec<usize> = (0..strokes.len()).collect();
    for (i, a) in boxes.iter().enumerate() {
        let Some(a) = a else { continue };
        for (j, b) in boxes.iter().enumerate().skip(i + 1) {
            let Some(b) = b else { continue };
            let margin = GROUP_GAP * a.longest_side().max(b.longest_side()) + ABS_GAP;
            if a.near(b, margin) {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                parent[ri.max(rj)] = ri.min(rj);
            }
        }
    }

    let last = boxes.iter().rposition(Option::is_some);
    let mut groups: Vec<(usize, ShapeGroup)> = Vec::new();
    for (i, bbox) in boxes.iter().enumerate() {
        let Some(bbox) = bbox else { continue };
        let root = find(&mut parent, i);
        let current = Some(i) == last;
        match groups.iter_mut().find(|(r, _)| *r == root) {
            Some((_, g)) => {
                g.strokes.push(i);
                g.bbox = g.bbox.union(bbox);
                g.points += strokes[i].len();
                g.current |= current;
            }
            None => groups.push((
                root,
                ShapeGroup {
                    strokes: vec![i],
                    bbox: *bbox,
                    points: strokes[i].len(),
                    current,
                },
            )),
        }
    }

    let largest = groups.iter().map(|(_, g)| g.bbox.longest_side()).fold(0.0, f32::max);
    groups
        .into_iter()
        .map(|(_, g)| g)
        .filter(|g| g.current || (g.bbox.longest_side() >= NOISE_FRACTION * largest && g.points >= MIN_POINTS))
        .collect()
}

/// Agrupa ([`group_strokes`]) e classifica cada forma separadamente com [`classify`].
pub fn classify_board(model: &Model, strokes: &[Stroke]) -> Vec<BoardGuess> {
    group_strokes(strokes)
        .into_iter()
        .map(|group| {
            let own: Vec<Stroke> = group.strokes.iter().map(|&i| strokes[i].clone()).collect();
            BoardGuess {
                prediction: classify(model, &own),
                group,
            }
        })
        .collect()
}

/// Raiz do conjunto de `i` (com compressão de caminho).
fn find(parent: &mut [usize], i: usize) -> usize {
    let mut root = i;
    while parent[root] != root {
        root = parent[root];
    }
    let mut node = i;
    while parent[node] != root {
        let next = parent[node];
        parent[node] = root;
        node = next;
    }
    root
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;

    fn pt(x: f32, y: f32) -> Point {
        Point { x, y }
    }

    /// Contorno fechado de um polígono regular (ou círculo, com muitos lados).
    fn outline(cx: f32, cy: f32, r: f32, sides: usize, n: usize, phase: f32) -> Stroke {
        let verts: Vec<(f32, f32)> = (0..sides)
            .map(|k| {
                let a = phase + std::f32::consts::TAU * k as f32 / sides as f32;
                (cx + r * a.cos(), cy + r * a.sin())
            })
            .collect();
        let per = n / sides;
        let mut s = Vec::new();
        for k in 0..sides {
            let (a, b) = (verts[k], verts[(k + 1) % sides]);
            for j in 0..per {
                let t = j as f32 / per as f32;
                s.push(pt(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
            }
        }
        s.push(s[0]);
        s
    }

    fn circle(cx: f32, cy: f32, r: f32) -> Stroke {
        outline(cx, cy, r, 60, 60, 0.0)
    }

    fn square(cx: f32, cy: f32, r: f32) -> Stroke {
        outline(cx, cy, r, 4, 60, std::f32::consts::FRAC_PI_4)
    }

    fn triangle(cx: f32, cy: f32, r: f32) -> Stroke {
        outline(cx, cy, r, 3, 60, -std::f32::consts::FRAC_PI_2)
    }

    fn line(x0: f32, y0: f32, x1: f32, y1: f32) -> Stroke {
        (0..=10)
            .map(|i| {
                let t = i as f32 / 10.0;
                pt(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
            })
            .collect()
    }

    fn model() -> Model {
        Model::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/model.json")).expect("models/model.json")
    }

    #[test]
    fn bbox_helpers() {
        assert_eq!(BBox::of(&[]), None);
        assert_eq!(BBox::of(&[pt(f32::NAN, 0.0)]), None);
        let b = BBox::of(&[pt(1.0, 5.0), pt(f32::INFINITY, 0.0), pt(4.0, 3.0)]).unwrap();
        assert_eq!(
            b,
            BBox {
                x: 1.0,
                y: 3.0,
                width: 3.0,
                height: 2.0
            }
        );
        assert_eq!(b.longest_side(), 3.0);
        let u = b.union(&BBox {
            x: -1.0,
            y: 4.0,
            width: 1.0,
            height: 10.0,
        });
        assert_eq!(
            u,
            BBox {
                x: -1.0,
                y: 3.0,
                width: 5.0,
                height: 11.0
            }
        );
        // Separadas por 10 na horizontal: juntam com margem 10, não com 9.9.
        let far = BBox {
            x: 14.0,
            y: 3.0,
            width: 1.0,
            height: 1.0,
        };
        assert!(b.near(&far, 10.0) && far.near(&b, 10.0));
        assert!(!b.near(&far, 9.9));
    }

    #[test]
    fn degenerate_inputs() {
        assert!(group_strokes(&[]).is_empty());
        assert!(group_strokes(&[vec![], vec![pt(f32::NAN, 1.0)]]).is_empty());
        // Um ponto só: vira o grupo atual (nunca descartado), mesmo com 1 ponto.
        let g = group_strokes(&[vec![pt(3.0, 4.0)]]);
        assert_eq!(g.len(), 1);
        assert!(g[0].current);
        assert_eq!((g[0].strokes.clone(), g[0].points), (vec![0], 1));
        // Pontos repetidos no mesmo lugar se juntam pela folga absoluta.
        let g = group_strokes(&[vec![pt(3.0, 4.0)], vec![pt(3.0, 4.0)], vec![]]);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].strokes, vec![0, 1]);
        assert!(g[0].current);
    }

    #[test]
    fn touching_strokes_merge_and_transitively() {
        // Três lados de um quadrado desenhados separadamente: cada um toca o próximo.
        let strokes = vec![
            line(0.0, 0.0, 100.0, 0.0),
            line(100.0, 0.0, 100.0, 100.0),
            line(100.0, 100.0, 0.0, 100.0),
        ];
        let g = group_strokes(&strokes);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].strokes, vec![0, 1, 2]);
        assert_eq!(g[0].points, 33);
        assert_eq!(
            g[0].bbox,
            BBox {
                x: 0.0,
                y: 0.0,
                width: 100.0,
                height: 100.0
            }
        );

        // Transitivo: A e C estão longe um do outro, mas B (desenhado por último) liga os dois.
        let a = line(0.0, 0.0, 100.0, 0.0);
        let c = line(0.0, 200.0, 100.0, 200.0);
        let b = line(50.0, 0.0, 50.0, 200.0);
        assert_eq!(group_strokes(&[a.clone(), c.clone()]).len(), 2);
        let g = group_strokes(&[a, c, b]);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].strokes, vec![0, 1, 2]);

        // Pequena falha (pinça abriu): a 12 px com lado 100 → 0.15 × 100 = 15 de alcance, junta.
        let g = group_strokes(&[line(0.0, 0.0, 100.0, 0.0), line(112.0, 0.0, 212.0, 0.0)]);
        assert_eq!(g.len(), 1);
        // A 20 px, não.
        let g = group_strokes(&[line(0.0, 0.0, 100.0, 0.0), line(120.0, 0.0, 220.0, 0.0)]);
        assert_eq!(g.len(), 2);
    }

    #[test]
    fn stray_dot_is_dropped_but_current_is_kept() {
        let shape = square(200.0, 200.0, 100.0);
        let dot = vec![pt(200.0, 420.0), pt(204.0, 423.0)];
        let g = group_strokes(&[dot.clone(), shape.clone()]);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].strokes, vec![1]);
        assert!(g[0].current);

        // O mesmo risco desenhado por último é o grupo atual: fica (a forma começa pequena).
        let g = group_strokes(&[shape.clone(), dot.clone()]);
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].current, g[1].current), (false, true));
        assert_eq!(g[1].strokes, vec![1]);

        // Risco pequeno mas com muitos pontos: descartado pelo tamanho (< 20% do maior).
        let scribble: Stroke = (0..20).map(|i| pt(200.0 + (i % 5) as f32, 420.0)).collect();
        assert_eq!(group_strokes(&[scribble, shape.clone()]).len(), 1);
        // Linha longa com 2 pontos: descartada por ter menos de MIN_POINTS.
        let long_two = vec![pt(0.0, 500.0), pt(300.0, 500.0)];
        assert_eq!(group_strokes(&[long_two, shape.clone()]).len(), 1);
        // Forma menor, mas acima de 20% do maior grupo: fica.
        let g = group_strokes(&[square(500.0, 200.0, 30.0), shape]);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].strokes, vec![0]);
    }

    #[test]
    fn groups_are_ordered_by_their_first_stroke() {
        let left = line(0.0, 0.0, 100.0, 0.0);
        let right = line(400.0, 0.0, 500.0, 0.0);
        // 0: esquerda, 1: direita, 2: esquerda de novo (por último → current).
        let g = group_strokes(&[left.clone(), right, line(0.0, 10.0, 100.0, 10.0)]);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].strokes, vec![0, 2]);
        assert!(g[0].current);
        assert_eq!(g[1].strokes, vec![1]);
        assert!(!g[1].current);
        // Traço vazio no fim não muda quem é o current.
        let g = group_strokes(&[left, line(400.0, 0.0, 500.0, 0.0), vec![]]);
        assert_eq!((g[0].current, g[1].current), (false, true));
    }

    #[test]
    fn three_shapes_on_one_board_get_three_labels() {
        let m = model();
        let strokes = vec![
            square(110.0, 240.0, 70.0),
            triangle(320.0, 240.0, 70.0),
            circle(530.0, 240.0, 60.0),
        ];
        // A v1 vê as três numa imagem só; a v2 separa.
        let board = classify_board(&m, &strokes);
        let labels: Vec<Shape> = board.iter().map(|b| b.prediction.as_ref().unwrap().label).collect();
        assert_eq!(labels, vec![Shape::Square, Shape::Triangle, Shape::Circle]);
        let current: Vec<bool> = board.iter().map(|b| b.group.current).collect();
        assert_eq!(current, vec![false, false, true]);
        for (i, b) in board.iter().enumerate() {
            assert_eq!(b.group.strokes, vec![i]);
            assert_eq!(b.group.points, strokes[i].len());
        }
        // Cada grupo é classificado exatamente como se estivesse sozinho na lousa.
        assert_eq!(board[1].prediction, classify(&m, &strokes[1..2]));
    }

    #[test]
    fn current_with_little_ink_has_no_prediction() {
        let m = model();
        let board = classify_board(
            &m,
            &[circle(200.0, 200.0, 80.0), vec![pt(600.0, 50.0), pt(601.0, 51.0)]],
        );
        assert_eq!(board.len(), 2);
        assert_eq!(board[0].prediction.as_ref().unwrap().label, Shape::Circle);
        assert!(board[1].group.current);
        assert_eq!(board[1].prediction, None);
        assert!(classify_board(&m, &[]).is_empty());
    }
}
