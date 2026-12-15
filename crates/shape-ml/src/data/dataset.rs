//! Dataset em disco: geração dos splits, `manifest.json`, prévias SVG e carregamento.
//!
//! Arquivos gerados em `data/`:
//! - `train.json`, `val.json`, `test.json` — amostras (traços + rótulo + completion);
//!   grandes e reproduzíveis pela seed ⇒ ficam no `.gitignore`.
//! - `manifest.json` — versionado: seed, tamanhos, parâmetros do gerador, contagem por
//!   classe e checksum de cada split (prova de que a geração é determinística).
//! - `samples/*.svg` — prévias pequenas para humanos (por classe e por completion).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::geometry::generator::{GeneratorParams, Sample, generate_sample};
use crate::Shape;
use crate::core::matrix::Matrix;
use crate::preprocess::{GRID, INPUT_SIZE, rasterize};
use crate::utils::rng::{Rng, derive_seed};
use crate::utils::{fnv1a_hex, xml_escape};

/// Versão do formato dos arquivos de dataset/manifest.
pub const DATASET_FORMAT_VERSION: u32 = 1;
/// Versão do gerador (mude quando o algoritmo do gerador mudar).
pub const GENERATOR_VERSION: &str = "1.0.0";

/// Os três splits e o "fluxo" de seed de cada um (seeds distintas e derivadas).
pub const SPLITS: [(&str, u64); 3] = [("train", 1), ("val", 2), ("test", 3)];

/// Um split em disco.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetFile {
    pub format_version: u32,
    pub split: String,
    pub seed: u64,
    pub samples: Vec<Sample>,
}

/// Configuração de `generate`.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateConfig {
    pub seed: u64,
    pub train_size: usize,
    pub val_size: usize,
    pub test_size: usize,
    pub params: GeneratorParams,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        GenerateConfig {
            seed: 42,
            train_size: 12_000,
            val_size: 2_000,
            test_size: 2_000,
            params: GeneratorParams::default(),
        }
    }
}

/// Resumo de um split no manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SplitInfo {
    pub file: String,
    pub seed: u64,
    pub size: usize,
    pub class_counts: BTreeMap<String, usize>,
    pub complete_samples: usize,
    pub mean_completion: f32,
    pub checksum_fnv1a64: String,
}

/// `data/manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Manifest {
    pub format_version: u32,
    pub generator_version: String,
    pub seed: u64,
    pub classes: Vec<String>,
    pub splits: BTreeMap<String, SplitInfo>,
    pub generator_params: GeneratorParams,
    pub preprocessing: crate::model::PreprocessingParams,
}

/// Gera `n` amostras balanceadas (classe = i mod 3). Cada amostra tem seu próprio PRNG
/// derivado de (seed do split, índice) — independente da ordem e fácil de reproduzir.
pub fn generate_split(n: usize, seed: u64, params: &GeneratorParams) -> Vec<Sample> {
    (0..n)
        .map(|i| {
            let mut rng = Rng::new(derive_seed(seed, i as u64));
            generate_sample(Shape::ALL[i % 3], &mut rng, params, None)
        })
        .collect()
}

/// Gera os três splits + manifest + prévias em `out_dir`.
pub fn generate_all(cfg: &GenerateConfig, out_dir: &Path) -> std::io::Result<Manifest> {
    fs::create_dir_all(out_dir)?;
    let mut splits = BTreeMap::new();
    for (name, stream) in SPLITS {
        let size = match name {
            "train" => cfg.train_size,
            "val" => cfg.val_size,
            _ => cfg.test_size,
        };
        let seed = derive_seed(cfg.seed, stream);
        let samples = generate_split(size, seed, &cfg.params);
        let file = DatasetFile {
            format_version: DATASET_FORMAT_VERSION,
            split: name.to_string(),
            seed,
            samples,
        };
        let json = serde_json::to_string(&file).map_err(std::io::Error::other)?;
        let file_name = format!("{name}.json");
        fs::write(out_dir.join(&file_name), &json)?;
        splits.insert(name.to_string(), split_info(&file, &file_name, json.as_bytes()));
    }
    let manifest = Manifest {
        format_version: DATASET_FORMAT_VERSION,
        generator_version: GENERATOR_VERSION.to_string(),
        seed: cfg.seed,
        classes: Shape::ALL.iter().map(|s| s.as_str().to_string()).collect(),
        splits,
        generator_params: cfg.params.clone(),
        preprocessing: crate::model::PreprocessingParams::current(),
    };
    let json = serde_json::to_string_pretty(&manifest).map_err(std::io::Error::other)?;
    fs::write(out_dir.join("manifest.json"), json + "\n")?;
    fs::write(out_dir.join(".gitignore"), "train.json\nval.json\ntest.json\n")?;
    write_previews(cfg, &out_dir.join("samples"))?;
    Ok(manifest)
}

fn split_info(file: &DatasetFile, name: &str, bytes: &[u8]) -> SplitInfo {
    let mut class_counts = BTreeMap::new();
    for s in Shape::ALL {
        class_counts.insert(s.as_str().to_string(), 0);
    }
    for s in &file.samples {
        *class_counts.get_mut(s.label.as_str()).expect("classe") += 1;
    }
    let n = file.samples.len().max(1) as f32;
    SplitInfo {
        file: name.to_string(),
        seed: file.seed,
        size: file.samples.len(),
        class_counts,
        complete_samples: file.samples.iter().filter(|s| s.completion >= 1.0).count(),
        mean_completion: ((file.samples.iter().map(|s| s.completion).sum::<f32>() / n) * 1000.0).round() / 1000.0,
        checksum_fnv1a64: fnv1a_hex(bytes),
    }
}

/// Lê um split do disco.
pub fn load_split(path: &Path) -> Result<DatasetFile, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Caminho de um split dentro do diretório de dados.
pub fn split_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.json"))
}

/// Rasteriza todas as amostras: matriz `[n, 784]` + rótulos (índices de classe).
pub fn to_matrix(samples: &[Sample]) -> (Matrix, Vec<usize>) {
    let mut data = Vec::with_capacity(samples.len() * INPUT_SIZE);
    for s in samples {
        data.extend(rasterize(&s.strokes));
    }
    let labels = samples.iter().map(|s| s.label.index()).collect();
    (Matrix::from_vec(samples.len(), INPUT_SIZE, data), labels)
}

// ---------------------------------------------------------------------------
// Prévias SVG
// ---------------------------------------------------------------------------

/// Frações mostradas nas prévias.
pub const PREVIEW_COMPLETIONS: [f32; 4] = [0.3, 0.5, 0.75, 1.0];
const PREVIEW_PER_CELL: usize = 2;

/// Amostras das prévias: para cada classe × completion, `PREVIEW_PER_CELL` exemplos.
pub fn preview_samples(cfg: &GenerateConfig) -> Vec<Sample> {
    let mut rng = Rng::new(derive_seed(cfg.seed, 99));
    let mut out = Vec::new();
    for shape in Shape::ALL {
        for &c in &PREVIEW_COMPLETIONS {
            for _ in 0..PREVIEW_PER_CELL {
                out.push(generate_sample(shape, &mut rng, &cfg.params, Some(c)));
            }
        }
    }
    out
}

/// Escreve `strokes.svg` (traços como gerados) e `rasters.svg` (entrada 28×28 do modelo).
pub fn write_previews(cfg: &GenerateConfig, dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let samples = preview_samples(cfg);
    fs::write(dir.join("strokes.svg"), preview_svg(&samples, false))?;
    fs::write(dir.join("rasters.svg"), preview_svg(&samples, true))?;
    Ok(())
}

/// Grade: linhas = classes, colunas = completion × exemplos.
pub fn preview_svg(samples: &[Sample], raster: bool) -> String {
    let cell = 96.0f32;
    let cols = PREVIEW_COMPLETIONS.len() * PREVIEW_PER_CELL;
    let (left, top) = (80.0f32, 46.0f32);
    let width = left + cols as f32 * cell + 10.0;
    let height = top + 3.0 * cell + 10.0;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" font-family=\"system-ui, sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n<text x=\"{left}\" y=\"16\" fill=\"#191919\" font-size=\"13\">{}</text>\n",
        if raster {
            "Entrada do modelo (rasterize 28×28) — colunas: fração desenhada"
        } else {
            "Traços sintéticos (pixels de canvas) — colunas: fração desenhada"
        }
    );
    for (k, &c) in PREVIEW_COMPLETIONS.iter().enumerate() {
        let x = left + (k * PREVIEW_PER_CELL) as f32 * cell + cell;
        svg += &format!(
            "<text x=\"{x}\" y=\"36\" text-anchor=\"middle\" fill=\"#666666\">{:.0}%</text>\n",
            c * 100.0
        );
    }
    for (i, s) in samples.iter().enumerate() {
        let row = s.label.index();
        let col = i % cols;
        let (x0, y0) = (left + col as f32 * cell, top + row as f32 * cell);
        if col == 0 {
            svg += &format!(
                "<text x=\"8\" y=\"{}\" fill=\"#191919\">{}</text>\n",
                y0 + cell / 2.0,
                xml_escape(s.label.as_str())
            );
        }
        svg += &format!(
            "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"#dddddd\"/>\n",
            x0 + 2.0,
            y0 + 2.0,
            cell - 4.0,
            cell - 4.0
        );
        if raster {
            let img = rasterize(&s.strokes);
            let px = (cell - 8.0) / GRID as f32;
            for (idx, &v) in img.iter().enumerate() {
                if v > 0.02 {
                    svg += &format!(
                        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{px:.2}\" height=\"{px:.2}\" fill=\"#191919\" fill-opacity=\"{v:.2}\"/>\n",
                        x0 + 4.0 + (idx % GRID) as f32 * px,
                        y0 + 4.0 + (idx / GRID) as f32 * px
                    );
                }
            }
        } else {
            svg += &strokes_svg(&s.strokes, x0 + 6.0, y0 + 6.0, cell - 12.0);
        }
    }
    svg + "</svg>\n"
}

/// Desenha traços encaixados num quadrado (x0, y0, lado), preservando proporção.
fn strokes_svg(strokes: &[crate::Stroke], x0: f32, y0: f32, side: f32) -> String {
    let pts = strokes.iter().flatten();
    let (mut ax, mut ay, mut bx, mut by) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in pts {
        ax = ax.min(p.x);
        ay = ay.min(p.y);
        bx = bx.max(p.x);
        by = by.max(p.y);
    }
    let scale = side / (bx - ax).max(by - ay).max(1e-6);
    let (ox, oy) = (
        x0 + (side - (bx - ax) * scale) / 2.0,
        y0 + (side - (by - ay) * scale) / 2.0,
    );
    let colors = ["#257de0", "#f47230"];
    let mut out = String::new();
    for (k, s) in strokes.iter().enumerate() {
        let d: Vec<String> = s
            .iter()
            .map(|p| format!("{:.1},{:.1}", ox + (p.x - ax) * scale, oy + (p.y - ay) * scale))
            .collect();
        out += &format!(
            "<polyline points=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"2\" stroke-linejoin=\"round\" stroke-linecap=\"round\"/>\n",
            d.join(" "),
            colors[k % 2]
        );
        if let Some(p) = s.first() {
            out += &format!(
                "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3\" fill=\"{}\"/>\n",
                ox + (p.x - ax) * scale,
                oy + (p.y - ay) * scale,
                colors[k % 2]
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> GenerateConfig {
        GenerateConfig {
            seed: 7,
            train_size: 30,
            val_size: 9,
            test_size: 12,
            params: GeneratorParams::default(),
        }
    }

    pub(crate) fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("shape_ml_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn split_is_class_balanced() {
        let s = generate_split(31, 1, &GeneratorParams::default());
        let counts: Vec<usize> = Shape::ALL
            .iter()
            .map(|sh| s.iter().filter(|x| x.label == *sh).count())
            .collect();
        assert_eq!(counts, vec![11, 10, 10]);
    }

    #[test]
    fn generate_all_writes_files_and_is_deterministic() {
        let cfg = tiny_cfg();
        let d1 = temp_dir("gen1");
        let d2 = temp_dir("gen2");
        let m1 = generate_all(&cfg, &d1).unwrap();
        let m2 = generate_all(&cfg, &d2).unwrap();
        assert_eq!(m1, m2);
        assert_eq!(
            fs::read(d1.join("train.json")).unwrap(),
            fs::read(d2.join("train.json")).unwrap()
        );
        assert_eq!(m1.splits["train"].size, 30);
        assert_eq!(m1.splits["val"].class_counts["circle"], 3);
        // Seeds distintas por split.
        assert_ne!(m1.splits["train"].seed, m1.splits["test"].seed);
        assert!(d1.join("samples/strokes.svg").exists());
        assert!(d1.join("samples/rasters.svg").exists());
        assert!(d1.join(".gitignore").exists());
        let back = load_split(&split_path(&d1, "test")).unwrap();
        assert_eq!(back.samples.len(), 12);
        let (x, y) = to_matrix(&back.samples);
        assert_eq!((x.rows, x.cols, y.len()), (12, INPUT_SIZE, 12));
        // Outra seed ⇒ checksum diferente.
        let mut other = cfg.clone();
        other.seed = 8;
        let m3 = generate_all(&other, &d2).unwrap();
        assert_ne!(m3.splits["train"].checksum_fnv1a64, m1.splits["train"].checksum_fnv1a64);
        fs::remove_dir_all(&d1).ok();
        fs::remove_dir_all(&d2).ok();
    }

    #[test]
    fn load_errors() {
        assert!(load_split(Path::new("/nao/existe.json")).is_err());
        let d = temp_dir("bad");
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("x.json"), "{").unwrap();
        assert!(load_split(&d.join("x.json")).is_err());
        fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn default_config() {
        let c = GenerateConfig::default();
        assert_eq!(
            (c.seed, c.train_size, c.val_size, c.test_size),
            (42, 12_000, 2_000, 2_000)
        );
        assert_eq!(preview_samples(&c).len(), 24);
    }
}
