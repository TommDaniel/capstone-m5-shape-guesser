# Backend (Laravel for Rust)

App web em `laravel-rust` 0.3 (Axum + Tokio). O backend serve a página Inertia, recebe os traços
desenhados e chama o classificador `shape-ml`. Contrato entre módulos: [`CONTRACTS.md`](CONTRACTS.md).

## Arquivos

| Caminho | Papel |
|---|---|
| `src/app.rs` | Configuração: rotas (`web`, `api`, `/up`), middleware Inertia, migrations |
| `src/routes/web.rs`, `src/routes/api.rs` | Rotas (`api.rs` recebe o prefixo `/api` automaticamente) |
| `src/http/handlers/shape_guesser.rs` | `GET /` → página Inertia `ShapeGuesser` |
| `src/http/handlers/predictions.rs` | `POST /api/predict`: entrada tipada, regras de validação, resposta `Guess` |
| `src/http/handlers/model.rs` | `GET /api/model` |
| `src/services/classifier.rs` | Serviço `Classifier` (singleton do container): carrega modelo e métricas; `classify` e `classify_board` |
| `src/config/services.rs` | Seção de configuração `ShapeModel` (`SHAPE_MODEL_PATH`) |
| `tests/*.rs` | Testes HTTP (`#[laravel::test]`) e testes diretos do serviço |

## Como o modelo é carregado

- `SHAPE_MODEL_PATH` (padrão `models/model.json`) é lido pela seção `config::services::ShapeModel`.
  Caminhos relativos são resolvidos a partir de `APP_BASE_PATH` (por padrão, o diretório onde o
  app é iniciado — a raiz do projeto ao usar `cargo run`). Caminhos absolutos são usados como estão.
- `metrics.json` é lido do **mesmo diretório** do modelo.
- O `Classifier` é registrado com `#[singleton]` no container do Laravel: é construído **uma única
  vez, de forma preguiçosa**, na primeira requisição que o injeta (`Inject<Classifier>`). A leitura
  dos arquivos roda em `spawn_blocking` para não travar o runtime durante o parse do JSON de pesos.
- Falhas de carregamento não derrubam o app: o erro é guardado e logado (`warn`), e os endpoints
  respondem `503`. Para recarregar o modelo, reinicie o processo.
- Nos testes, o caminho é trocado por teste com `with_env("SHAPE_MODEL_PATH", ...)` (veja
  `tests/predictions.rs`), e `Classifier::load(path)` é testado diretamente (`tests/classifier.rs`).

### Por que não `spawn_blocking` na inferência?

A inferência (rasterizar 28×28 + MLP 784-256-64-3) custa bem menos de 1 ms de CPU (medido: `latency_ms`
mediano de 0,042 ms num Ryzen 5 5600X) — menos do que
o próprio custo de despachar para o pool de threads bloqueantes. Rodá-la direto no handler é mais
rápido e não prejudica a latência das demais requisições. Se o modelo crescer a ponto de levar
vários ms, mova a chamada para `tokio::task::spawn_blocking`.

## Endpoints

Nenhum endpoint exige autenticação. Rotas `/api/*` não têm proteção CSRF nem sessão (grupo `api`
do Laravel) e sempre respondem erros em JSON. Envie `Content-Type: application/json`.
Servidor local: `cargo run -- serve` → `http://localhost:8000`.

### `POST /api/predict`

```bash
curl -s -X POST localhost:8000/api/predict \
  -H 'content-type: application/json' -H 'accept: application/json' \
  -d '{"strokes":[[{"x":100,"y":50},{"x":150,"y":100},{"x":100,"y":150},{"x":50,"y":100},{"x":100,"y":50}]]}'
```

Resposta `200`:

```json
{
  "label": "circle",
  "confidence": 0.91,
  "probabilities": { "circle": 0.91, "square": 0.06, "triangle": 0.03 },
  "points": 5,
  "latency_ms": 0.042,
  "shapes": [
    {
      "label": "circle",
      "confidence": 0.91,
      "probabilities": { "circle": 0.91, "square": 0.06, "triangle": 0.03 },
      "bbox": { "x": 50.0, "y": 50.0, "width": 100.0, "height": 100.0 },
      "strokes": [0],
      "points": 5,
      "current": true
    }
  ]
}
```

(Valores ilustrativos de `label`/`probabilities`. Um círculo de 61 pontos real devolve
`confidence` ≈ 1,0 e `latency_ms` entre 0,038 e 0,064 ms nesta máquina.)

A lousa pode ter várias formas e riscos soltos. O handler chama `Classifier::classify_board`
(`shape_ml::segment::classify_board`): os traços são agrupados por proximidade das bboxes, grupos
pequenos que não são o atual são descartados como ruído, e cada grupo é classificado sozinho
(regras em `docs/CONTRACTS.md`, "v2"). Por quê: o modelo foi treinado com uma forma por imagem;
juntar tudo numa imagem só fazia três formas virarem sempre "triangle" e um risco solto derrubava
a acurácia para ~41% (`models/robustness.json`).

- `label`: o rótulo do grupo **atual** (o do último traço não vazio, o que está sendo desenhado):
  `"circle" | "square" | "triangle"`, ou `null` quando esse grupo tem menos de `MIN_POINTS` pontos.
  Nesse caso `confidence` e todas as `probabilities` são `0`.
- `confidence`/`probabilities`: também do grupo atual (as três classes, somam ≈ 1).
- `points`: total de pontos recebidos (após descartar traços vazios), em todos os grupos.
- `latency_ms`: tempo de agrupamento + pré-processamento + inferência, arredondado a 3 casas.
- `shapes`: uma entrada por forma mantida na lousa, na ordem do primeiro traço de cada uma, com
  `label`/`confidence`/`probabilities` próprios (`label: null` se o grupo tem pouca tinta), `bbox`
  (no mesmo sistema de coordenadas do request), `strokes` (índices nos traços **não vazios**
  recebidos), `points` e `current` (exatamente um `true` quando há tinta; `[]` sem tinta).

Cada predição gera uma linha de log `info` "Shape predicted" com `label`, `confidence`, `points`,
`shapes` (quantidade) e `latency_ms`, dentro do span da requisição.

#### Regras de validação

| Regra | Erro em |
|---|---|
| `strokes` obrigatório, lista não vazia | `strokes` |
| no máximo 64 traços | `strokes` |
| no máximo 4096 pontos somando todos os traços | `strokes` |
| cada traço é uma lista de objetos `{x, y}` | `strokes.N` / `strokes.N.M` |
| `x` e `y` obrigatórios, **números JSON** finitos que cabem em `f32` (strings como `"12"` ou `"NaN"`, `null`, booleanos e `1e39` são rejeitados) | `strokes.N.M.x` / `strokes.N.M.y` |

Traços vazios (`[]`) são aceitos e ignorados. Limites são inclusivos (64 traços / 4096 pontos passam).

Resposta `422` (formato padrão do Laravel for Rust):

```json
{
  "message": "The strokes field is required.",
  "errors": { "strokes": ["The strokes field is required."] }
}
```

Com mais de um erro, `message` traz o primeiro e a contagem dos demais
(`"... (and 2 more errors)"`); campos aninhados usam ponto: `"strokes.0.1.y"`.

### `GET /api/model`

```bash
curl -s localhost:8000/api/model
```

Resposta `200`: o conteúdo de `models/metrics.json` com a chave `classes` sobrescrita por
`["circle", "square", "triangle"]` (ordem das saídas do modelo).

### `GET /`

Página Inertia `ShapeGuesser` com a prop `model` = mesmo JSON de `GET /api/model`, ou `null` se
as métricas não estiverem disponíveis. A página sempre renderiza (o front mostra o estado sem modelo).

### `GET /up`

Health check do framework (`200`).

### Códigos de erro

| Status | Corpo | Quando |
|---|---|---|
| `422` | `{ "message", "errors" }` | Entrada inválida em `/api/predict` |
| `503` | `{ "error": "model_unavailable", "message" }` | `/api/predict` sem `model.json` carregável |
| `503` | `{ "error": "metrics_unavailable", "message" }` | `/api/model` sem `metrics.json` (ausente ou não é objeto JSON) |
| `404` | JSON em `/api/*`, página de erro Inertia no resto | Rota inexistente |

A validação roda antes da checagem do modelo: entrada inválida recebe `422` mesmo sem modelo.

## Rodar e testar

```bash
cargo run -- serve                    # http://localhost:8000 (rode `npm run build` antes para os assets)
cargo run -- route:list               # lista as rotas
cargo test                            # todos os testes do app
cargo fmt --check -p shape-guesser
cargo clippy --all-targets -- -D warnings
cargo llvm-cov --package shape-guesser --ignore-filename-regex 'crates/' --summary-only
```

Os testes de caminho feliz usam os artefatos reais em `models/` (gerados pelo treino do
`shape-ml`); os testes de `503` apontam `SHAPE_MODEL_PATH` para um caminho inexistente.
