# Contratos entre módulos

Fonte de verdade para as interfaces entre as partes do sistema. Mudou um contrato? Atualize este arquivo.

## Visão geral do fluxo

```
webcam ─► MediaPipe HandLandmarker (browser) ─► detector de pinça (polegar+indicador)
       ─► lousa (canvas) acumula traços [[{x,y}...]...]
       ─► POST /api/predict (throttle ~120 ms, enquanto desenha)
       ─► Laravel for Rust handler ─► shape_ml::classify
              └─ preprocess::rasterize (bbox → centraliza → 28×28) ─► MLP from-scratch ─► softmax
       ─► JSON {label, confidence, probabilities} ─► UI (palpite + barras de probabilidade)
```

O pré-processamento vive **só** no Rust (`shape_ml::preprocess`) e é o mesmo código usado
para gerar o dataset de treino → sem training/serving skew.

## Layout do repositório

| Caminho | Dono | Conteúdo |
|---|---|---|
| `crates/shape-ml/` | ML | Núcleo ML do zero: tensor/matemática, camadas, loss, otimizador, pré-processamento, gerador de dataset, treino, avaliação, CLI `shape-ml` |
| `data/` | ML | `manifest.json` versionado (seeds, tamanhos, checksums); splits `train/val/test.json` gerados (gitignored) |
| `models/` | ML | `model.json` (pesos), `metrics.json`, `training_log.csv`, `learning_curve.svg`, `confusion_matrix.svg` — versionados |
| `src/`, `tests/`, `Cargo.toml` raiz | Backend | App Laravel for Rust: rotas, handlers, página Inertia, testes HTTP |
| `resources/js/`, `resources/css/`, `package.json`, `vite.config.ts`, `tsconfig.json` | Frontend | React + TS + Tailwind (Inertia), tracking de mão, lousa, UI do palpite, testes unitários |
| `e2e/`, `playwright.config.ts` | E2E | Testes Playwright |
| `README.md`, `PLAN.md`, `PROMPT.md`, `ARCHITECTURE.html`, `docs/` | Docs | Documentação |

## Crate `shape-ml` (API pública — assinaturas fixas)

```rust
pub enum Shape { Circle, Square, Triangle }        // serde: "circle" | "square" | "triangle"
impl Shape { pub const ALL: [Shape; 3]; pub fn as_str(self) -> &'static str }
pub struct Point { pub x: f32, pub y: f32 }
pub type Stroke = Vec<Point>;
pub struct Prediction { pub label: Shape, pub probabilities: [f32; 3] } // ordem de Shape::ALL
impl Prediction { pub fn confidence(&self) -> f32 }
pub mod preprocess { pub const GRID: usize = 28; pub const INPUT_SIZE: usize; pub const MIN_POINTS: usize; pub fn rasterize(&[Stroke]) -> Vec<f32> }
pub struct Model;  impl Model { pub fn from_json(&str) -> Result<Model, ModelError>; pub fn load(path) -> Result<Model, ModelError>; pub fn predict(&self, &[f32]) -> [f32; 3] }
pub fn classify(&Model, &[Stroke]) -> Option<Prediction>   // None se pontos < MIN_POINTS
```

Mais módulos públicos podem ser adicionados (ex.: `dataset`, `train`, `nn`), mas os acima não mudam de assinatura.

CLI (binário `shape-ml`, reprodutível por seed):

```
cargo run -p shape-ml --release -- generate --seed 42 --out data/
cargo run -p shape-ml --release -- train    --data data/ --seed 42 --out models/
cargo run -p shape-ml --release -- evaluate --model models/model.json --data data/test.json
# experimentos (paralelos nas threads da CPU; cada treino continua determinístico)
cargo run -p shape-ml --release -- tune     --data data/ --trials 30 --seed 42 --out models/tuning/
cargo run -p shape-ml --release -- seeds    --data data/ --seeds 1,2,3,4,5 --out models/seeds/
cargo run -p shape-ml --release -- ablate   --data data/ --seeds 42,1,2,3,4 --out models/ablation/multiseed/
```

## HTTP API (Laravel for Rust)

Modelo carregado uma vez (lazy, serviço `Classifier` registrado com `#[singleton]` no container) do caminho em `SHAPE_MODEL_PATH`
(padrão: `models/model.json` relativo à raiz do projeto).

### `POST /api/predict`

Request:
```json
{ "strokes": [ [ {"x": 120.5, "y": 80.0}, {"x": 121.0, "y": 82.3} ], [ ... ] ] }
```
Regras: `strokes` obrigatório, 1–64 traços; cada ponto com `x`,`y` numéricos finitos; total ≤ 4096 pontos; traços vazios ignorados.
Coordenadas em qualquer escala (o front manda pixels do canvas); o Rust normaliza.

Response 200 (palpite):
```json
{
  "label": "circle",
  "confidence": 0.91,
  "probabilities": { "circle": 0.91, "square": 0.06, "triangle": 0.03 },
  "points": 57,
  "latency_ms": 0.42
}
```
Response 200 (pouca tinta, `points < MIN_POINTS`): `label: null`, `confidence: 0`, `probabilities` todas `0`.
Response 422: erro de validação (formato padrão do Laravel for Rust).

### `GET /api/model`

Metadados do modelo para a UI e documentação (lidos de `models/metrics.json`):
```json
{
  "classes": ["circle", "square", "triangle"],
  "architecture": "MLP 784-256-64-3 (ReLU, softmax)",
  "parameters": 217603,
  "test_accuracy": 0.963,
  "val_accuracy": 0.9675,
  "complete_accuracy": 1.0,
  "by_completion": { "0.2-0.4": 0.8711, "0.4-0.6": 0.9516, "0.6-0.8": 0.9703, "0.8-1.0": 1.0 },
  "early_guess": { "mean_completion": 0.2224, "median_completion": 0.2, "...": "..." },
  "config": { "hidden": [256, 64], "learning_rate": 0.00196, "batch_size": 32, "dropout": 0.2, "...": "..." },
  "tuning": { "best_trial": 17, "selection_metric": "best_val_loss", "...": "..." },
  "trained_at": "2026-12-15T20:27:31Z",
  "seed": 42
}
```
(Trecho do `models/metrics.json` real; `"..."` indica campos omitidos aqui. `metrics.json` é produzido pelo treino com as métricas **no nível raiz**; o endpoint repassa o arquivo mesclado com `classes`.
503 `{"error":"metrics_unavailable"}` se não existir.)

### `GET /` — página Inertia `ShapeGuesser`

Props: `{ model: <mesmo JSON de GET /api/model> | null }`.

## Frontend

- Página: `resources/js/pages/ShapeGuesser.tsx`. Dois canvas lado a lado: **esquerda** webcam espelhada + landmarks;
  **direita** lousa branca. Painel de palpite com label, confiança e barras por classe.
- Pinça: `d(thumb_tip=4, index_tip=8) / d(wrist=0, middle_mcp=9)`; fecha < 0.35, abre > 0.50 (histerese);
  cursor = ponto médio polegar/indicador, x espelhado, suavizado (One Euro filter).
- Fallback: mouse/touch/caneta também desenham na lousa (acessibilidade + testes).
- Inferência em tempo real: enquanto desenha, POST throttled (~120 ms) com todos os traços + o traço em andamento;
  requisições antigas canceladas (AbortController); ao soltar, uma última predição.
- Costura de teste: `?tracker=fake` troca o MediaPipe por um `FakeHandTracker` controlado por
  `window.__fakeHand.emit(landmarks | null)` (21 pontos `{x,y,z}` normalizados 0–1). Usado no E2E.
- `data-testid` estáveis: `webcam-canvas`, `board-canvas`, `prediction-label`, `prediction-confidence`,
  `prob-circle`, `prob-square`, `prob-triangle`, `clear-button`, `tracker-status`, `pinch-indicator`.

## Qualidade

- Cobertura ≥ 90% (linhas) em cada parte: Rust via `cargo llvm-cov`, TS via Vitest + coverage v8.
- `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `npm run types:check`, `npm run check`.
- E2E: Playwright (Chromium) contra o app real (`cargo run -- serve` + assets buildados).
