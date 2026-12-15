//! Gráficos SVG escritos à mão (sem bibliotecas): curva de aprendizado e matriz de confusão.
//!
//! Paleta: azul (#257de0) = treino, laranja (#f47230) = validação — slots categóricos
//! validados para daltonismo; matriz de confusão em rampa sequencial de um só matiz (azul).

use super::trainer::EpochStats;
use crate::Shape;
use crate::utils::xml_escape;

const TRAIN_COLOR: &str = "#257de0";
const VAL_COLOR: &str = "#f47230";
const TEXT: &str = "#191919";
const TEXT_2: &str = "#666666";
const GRID_LINE: &str = "#e6e6e6";

/// Um painel de linhas (uma métrica, treino × validação).
struct Panel<'a> {
    title: &'a str,
    train: Vec<f32>,
    val: Vec<f32>,
    /// Formata os valores dos rótulos.
    percent: bool,
}

/// `learning_curve.svg`: dois painéis lado a lado (perda | acurácia), mesma escala de
/// épocas, linha tracejada na melhor época (checkpoint restaurado).
pub fn learning_curve_svg(history: &[EpochStats], best_epoch: usize) -> String {
    let panels = [
        Panel {
            title: "Perda (entropia cruzada)",
            train: history.iter().map(|h| h.train_loss).collect(),
            val: history.iter().map(|h| h.val_loss).collect(),
            percent: false,
        },
        Panel {
            title: "Acurácia",
            train: history.iter().map(|h| h.train_acc).collect(),
            val: history.iter().map(|h| h.val_acc).collect(),
            percent: true,
        },
    ];
    let (pw, ph) = (470.0f32, 300.0f32);
    let width = pw * 2.0 + 20.0;
    let height = ph + 70.0;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" font-family=\"system-ui, sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n<text x=\"16\" y=\"22\" font-size=\"15\" fill=\"{TEXT}\">Curva de aprendizado — melhor época {best_epoch} (checkpoint restaurado)</text>\n"
    );
    // Legenda.
    svg += &format!(
        "<g transform=\"translate(16,40)\"><rect width=\"14\" height=\"3\" y=\"-4\" fill=\"{TRAIN_COLOR}\" rx=\"1\"/><text x=\"20\" fill=\"{TEXT}\">treino</text><rect x=\"80\" width=\"14\" height=\"3\" y=\"-4\" fill=\"{VAL_COLOR}\" rx=\"1\"/><text x=\"100\" fill=\"{TEXT}\">validação</text><text x=\"190\" fill=\"{TEXT_2}\">(métricas de treino medidas nos dados aumentados da época)</text></g>\n"
    );
    for (i, p) in panels.iter().enumerate() {
        svg += &panel_svg(p, 10.0 + i as f32 * (pw + 10.0), 56.0, pw, ph, best_epoch);
    }
    svg + "</svg>\n"
}

fn panel_svg(p: &Panel, x0: f32, y0: f32, w: f32, h: f32, best_epoch: usize) -> String {
    let (ml, mr, mt, mb) = (52.0f32, 104.0f32, 24.0f32, 34.0f32);
    let (iw, ih) = (w - ml - mr, h - mt - mb);
    let n = p.train.len().max(1);
    let all = p.train.iter().chain(&p.val).copied();
    let (mut lo, mut hi) = all.fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
    if p.percent {
        hi = hi.min(1.0).max(lo + 1e-3);
        lo = (lo - 0.02).max(0.0);
    } else {
        lo = 0.0;
        hi = if hi > 0.0 { hi * 1.08 } else { 1.0 };
    }
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        hi = lo + 1.0;
    }
    let sx = |e: usize| {
        x0 + ml
            + if n > 1 {
                (e - 1) as f32 / (n - 1) as f32 * iw
            } else {
                iw / 2.0
            }
    };
    let sy = |v: f32| y0 + mt + ih - (v - lo) / (hi - lo) * ih;
    let fmt = |v: f32| {
        if p.percent {
            format!("{:.1}%", v * 100.0)
        } else {
            format!("{v:.3}")
        }
    };
    let mut s = format!(
        "<text x=\"{}\" y=\"{}\" fill=\"{TEXT}\" font-size=\"13\">{}</text>\n",
        x0 + ml,
        y0 + 14.0,
        xml_escape(p.title)
    );
    // Grade e eixo y (5 linhas).
    for k in 0..=4 {
        let v = lo + (hi - lo) * k as f32 / 4.0;
        let y = sy(v);
        s += &format!(
            "<line x1=\"{}\" x2=\"{}\" y1=\"{y:.1}\" y2=\"{y:.1}\" stroke=\"{GRID_LINE}\"/><text x=\"{}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"{TEXT_2}\">{}</text>\n",
            x0 + ml,
            x0 + ml + iw,
            x0 + ml - 6.0,
            y + 4.0,
            fmt(v)
        );
    }
    // Eixo x (épocas).
    let ticks = n.min(8);
    for k in 0..ticks {
        let e = 1 + if ticks > 1 { k * (n - 1) / (ticks - 1) } else { 0 };
        s += &format!(
            "<text x=\"{:.1}\" y=\"{}\" text-anchor=\"middle\" fill=\"{TEXT_2}\">{e}</text>\n",
            sx(e),
            y0 + mt + ih + 16.0
        );
    }
    s += &format!(
        "<text x=\"{:.1}\" y=\"{}\" text-anchor=\"middle\" fill=\"{TEXT_2}\">época</text>\n",
        x0 + ml + iw / 2.0,
        y0 + h - 4.0
    );
    // Melhor época.
    if best_epoch >= 1 && best_epoch <= n {
        let x = sx(best_epoch);
        s += &format!(
            "<line x1=\"{x:.1}\" x2=\"{x:.1}\" y1=\"{}\" y2=\"{}\" stroke=\"{TEXT_2}\" stroke-dasharray=\"4 3\"/>\n",
            y0 + mt,
            y0 + mt + ih
        );
    }
    // Séries + rótulos diretos no fim da linha.
    let series = [("treino", &p.train, TRAIN_COLOR), ("validação", &p.val, VAL_COLOR)];
    let mut end_labels: Vec<(f32, String)> = Vec::new();
    for (name, values, color) in series {
        if values.is_empty() {
            continue;
        }
        let pts: Vec<String> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| format!("{:.1},{:.1}", sx(i + 1), sy(v)))
            .collect();
        s += &format!(
            "<polyline points=\"{}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2\" stroke-linejoin=\"round\" stroke-linecap=\"round\"/>\n",
            pts.join(" ")
        );
        for (i, &v) in values.iter().enumerate() {
            s += &format!(
                "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"6\" fill=\"transparent\"><title>{name} — época {}: {}</title></circle>\n",
                sx(i + 1),
                sy(v),
                i + 1,
                fmt(v)
            );
        }
        let last = *values.last().expect("não vazio");
        end_labels.push((sy(last), format!("{name} {}", fmt(last))));
    }
    // Evita sobreposição dos dois rótulos finais.
    if end_labels.len() == 2 && (end_labels[0].0 - end_labels[1].0).abs() < 14.0 {
        let mid = (end_labels[0].0 + end_labels[1].0) / 2.0;
        let up = if end_labels[0].0 <= end_labels[1].0 { 0 } else { 1 };
        end_labels[up].0 = mid - 7.0;
        end_labels[1 - up].0 = mid + 7.0;
    }
    for (y, text) in end_labels {
        s += &format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"{TEXT}\" font-size=\"11\">{}</text>\n",
            x0 + ml + iw + 6.0,
            y + 4.0,
            xml_escape(&text)
        );
    }
    s
}

/// Interpola na rampa sequencial azul (claro → escuro) para `t ∈ [0,1]`.
fn ramp(t: f32) -> String {
    let a = (0xf0u8, 0xf6u8, 0xfeu8);
    let b = (0x0bu8, 0x3fu8, 0x8au8);
    let mix = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t.clamp(0.0, 1.0)).round() as u8;
    format!("#{:02x}{:02x}{:02x}", mix(a.0, b.0), mix(a.1, b.1), mix(a.2, b.2))
}

/// `confusion_matrix.svg`: linhas = classe real, colunas = prevista; cor = % da linha.
pub fn confusion_matrix_svg(cm: &[[usize; 3]; 3], title: &str) -> String {
    let cell = 110.0f32;
    let (left, top) = (110.0f32, 80.0f32);
    let width = left + 3.0 * cell + 30.0;
    let height = top + 3.0 * cell + 50.0;
    let mut s = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" font-family=\"system-ui, sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n<text x=\"16\" y=\"24\" font-size=\"15\" fill=\"{TEXT}\">{}</text>\n<text x=\"{}\" y=\"52\" text-anchor=\"middle\" fill=\"{TEXT_2}\">previsto</text>\n<text x=\"20\" y=\"{}\" fill=\"{TEXT_2}\" transform=\"rotate(-90 20 {})\" text-anchor=\"middle\">real</text>\n",
        xml_escape(title),
        left + 1.5 * cell,
        top + 1.5 * cell,
        top + 1.5 * cell
    );
    for (j, sh) in Shape::ALL.iter().enumerate() {
        s += &format!(
            "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" fill=\"{TEXT}\">{}</text>\n",
            left + (j as f32 + 0.5) * cell,
            top - 8.0,
            sh.as_str()
        );
        s += &format!(
            "<text x=\"{}\" y=\"{}\" text-anchor=\"end\" fill=\"{TEXT}\">{}</text>\n",
            left - 8.0,
            top + (j as f32 + 0.5) * cell + 4.0,
            sh.as_str()
        );
    }
    for (i, row) in cm.iter().enumerate() {
        let total: usize = row.iter().sum();
        for (j, &v) in row.iter().enumerate() {
            let frac = if total == 0 { 0.0 } else { v as f32 / total as f32 };
            let (x, y) = (left + j as f32 * cell, top + i as f32 * cell);
            let ink = if frac > 0.5 { "#ffffff" } else { TEXT };
            s += &format!(
                "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" rx=\"4\" fill=\"{}\"><title>real {} → previsto {}: {v} ({:.1}%)</title></rect>\n<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" font-size=\"18\" fill=\"{ink}\">{v}</text>\n<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" fill=\"{ink}\">{:.1}%</text>\n",
                x + 1.0,
                y + 1.0,
                cell - 2.0,
                cell - 2.0,
                ramp(frac),
                Shape::ALL[i].as_str(),
                Shape::ALL[j].as_str(),
                frac * 100.0,
                x + cell / 2.0,
                y + cell / 2.0,
                x + cell / 2.0,
                y + cell / 2.0 + 20.0,
                frac * 100.0
            );
        }
    }
    s += &format!(
        "<text x=\"16\" y=\"{}\" fill=\"{TEXT_2}\">Cor e % = fração da linha (recall por classe real).</text>\n",
        height - 16.0
    );
    s + "</svg>\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hist(n: usize) -> Vec<EpochStats> {
        (1..=n)
            .map(|e| EpochStats {
                epoch: e,
                train_loss: 1.0 / e as f32,
                train_acc: 1.0 - 0.5 / e as f32,
                val_loss: 1.1 / e as f32,
                val_acc: 1.0 - 0.55 / e as f32,
                lr: 0.001,
                millis: 1,
            })
            .collect()
    }

    #[test]
    fn learning_curve_is_svg() {
        for n in [1, 2, 12] {
            let svg = learning_curve_svg(&hist(n), n);
            assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
            assert!(svg.contains("validação") && svg.contains("<polyline"));
            assert!(!svg.contains("NaN"));
        }
        // Histórico vazio e valores constantes não quebram.
        assert!(learning_curve_svg(&[], 0).contains("</svg>"));
        let mut flat = hist(3);
        flat.iter_mut().for_each(|h| {
            h.train_loss = 0.0;
            h.val_loss = 0.0;
            h.train_acc = 1.0;
            h.val_acc = 1.0;
        });
        let svg = learning_curve_svg(&flat, 2);
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
    }

    #[test]
    fn confusion_svg() {
        let svg = confusion_matrix_svg(&[[9, 1, 0], [0, 10, 0], [0, 0, 0]], "Teste <x>");
        assert!(svg.contains("Teste &lt;x&gt;"));
        assert!(svg.contains("90.0%"));
        assert_eq!(svg.matches("<rect x=").count(), 9);
        assert_eq!(ramp(0.0), "#f0f6fe");
        assert_eq!(ramp(1.0), "#0b3f8a");
    }
}
