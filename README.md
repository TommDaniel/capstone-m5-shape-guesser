# Shape Guesser — adivinhe a forma antes de terminar o desenho

> Capstone M5 · Pós-graduação em Engenharia de IA · disciplina **Machine Learning do zero**

Você desenha no ar, fazendo **pinça com o polegar e o indicador** na frente da webcam, e o traço aparece
numa lousa branca ao lado. Enquanto o desenho ainda está pela metade, um classificador **treinado do zero
em Rust puro** — sem PyTorch, TensorFlow, ndarray ou qualquer framework de ML — tenta adivinhar se é um
**círculo**, um **quadrado** ou um **triângulo** e mostra o palpite e as probabilidades das três classes,
atualizados ~8 vezes por segundo. O dataset é sintético e gerado por um gerador de traços com **desenhos
parciais**, por isso o modelo aprende a chutar cedo. Em média ele acerta de forma estável com **21% do
traço**. No teste, a acurácia é de **96,40%** em todas as frações de desenho e de **100%** nas formas completas.

Para uma explicação didática e interativa de todo o sistema (com demos que rodam no navegador), abra
[`ARCHITECTURE.html`](ARCHITECTURE.html) direto no navegador.

<p align="center">
  <img src="data/samples/strokes.svg" alt="Traços sintéticos do dataset por classe e fração desenhada (30/50/75/100%)" width="820">
</p>

---

## Sumário

1. [Critérios de aceitação → onde estão atendidos](#critérios-de-aceitação--onde-estão-atendidos)
2. [Stack](#stack)
3. [Requisitos](#requisitos)
4. [Como rodar](#como-rodar)
5. [Como usar](#como-usar)
6. [Fluxo webcam → lousa → preprocess → predict](#fluxo-webcam--lousa--preprocess--predict)
7. [Dataset](#dataset)
8. [Treino](#treino)
9. [Resultados](#resultados)
10. [Testes e cobertura](#testes-e-cobertura)
11. [Estrutura do repositório](#estrutura-do-repositório)
12. [Limitações honestas](#limitações-honestas)
13. [Referências](#referências)

---

## Critérios de aceitação → onde estão atendidos

| Critério (`PROMPT.md`) | Como foi atendido | Onde |
|---|---|---|
| **Dois canvas** (webcam \| lousa) | Página única. À esquerda, a webcam espelhada com o esqueleto da mão e a área ativa tracejada. À direita, a lousa branca 4:3 (espaço lógico 640×480). | `resources/js/pages/ShapeGuesser.tsx`, `resources/js/lib/render.ts` |
| **Desenho por mão** (pinça) | MediaPipe HandLandmarker fornece 21 landmarks. A pinça é `d(4,8)/d(0,9)` com histerese (fecha < 0,35, abre > 0,50), e o cursor é suavizado por um filtro One Euro. Mouse, toque e caneta funcionam como fallback. | `resources/js/lib/pinch.ts`, `hand-cursor.ts`, `one-euro.ts`, `hooks/useHandInput.ts` |
| **Palpite em tempo real** | Enquanto você desenha, um `POST /api/predict` sai a cada ~120 ms (throttle leading + trailing). A requisição anterior é abortada (`AbortController` + número de sequência), e um palpite final é feito ao soltar a pinça. | `resources/js/hooks/usePrediction.ts`, `lib/throttle.ts`, `lib/predictor.ts` |
| **Probabilidades na UI** | Rótulo, confiança, barras das três classes, latência de ida e volta e latência do modelo. | `components/PredictionPanel.tsx`, `ProbabilityBars.tsx` |
| **Modelo from-scratch** (sem framework de ML) | MLP 784→128→64→3 com matriz, Dense, ReLU, softmax + entropia cruzada, backprop, Adam, init He e PRNG implementados à mão. As únicas dependências do crate são `serde`/`serde_json`. Os gradientes são conferidos por *gradient check* numérico nos testes. | `crates/shape-ml/src/core/`, `crates/shape-ml/Cargo.toml` |
| **Três classes** | `circle`, `square`, `triangle` (`Shape::ALL`, na mesma ordem das saídas da rede). | `crates/shape-ml/src/lib.rs` |
| **Chute com desenho incompleto** | 70% das amostras de treino são parciais (`completion ~ U(0,2, 1)`), e o aumento de dados re-trunca on-the-fly. As métricas são reportadas por faixa de completude e por "palpite precoce". As ambiguidades estão em [Limitações](#limitações-honestas). | `crates/shape-ml/src/data/`, `models/metrics.json` |
| **Treino reproduzível com métricas** | Tudo deriva de uma seed (PCG32 + SplitMix64), o treino é single-thread e o `manifest.json` guarda checksums dos splits. A mesma seed gera `model.json` e `training_log.csv` idênticos byte a byte (`crates/shape-ml/tests/determinism.rs`). | `data/manifest.json`, `models/*` |
| **Dataset com train / validation / test** | Gerador sintético com splits 12.000 / 2.000 / 2.000 e seed própria por split. | `crates/shape-ml/src/data/`, `data/manifest.json` |
| **Modelo + evidência de treino** | `model.json` (pesos), `metrics.json`, `training_log.csv`, `learning_curve.svg` e `confusion_matrix.svg`. | `models/` |
| **Documentação do fluxo** | [Seção abaixo](#fluxo-webcam--lousa--preprocess--predict), `ARCHITECTURE.html` e `docs/CONTRACTS.md`. | — |
| **Qualidade** (cobertura ≥ 90%, E2E) | Os gates de cobertura (Rust e TS) rodam no CI, e há E2E Playwright com tracker falso. | `.github/workflows/ci.yml`, `vite.config.ts`, `e2e/` |

---

## Stack

| Camada | Tecnologia | Papel |
|---|---|---|
| Núcleo de ML | **Rust puro**, crate `crates/shape-ml` | Álgebra, camadas, backprop, Adam, gerador de dados, pré-processamento, treino, métricas, gráficos SVG e CLI `shape-ml`. **Zero frameworks de ML.** |
| Backend | **Laravel for Rust** (`laravel-rust` 0.3, **beta**, sobre Axum + Tokio) | Rotas, validação tipada (`Valid<T>`), `Classifier` singleton no container, página Inertia. |
| Frontend | **React 19 + TypeScript + Tailwind v4**, via **Inertia v3** (toolchain Vite Plus) | Os dois canvas, tracking, pinça, lousa, loop de inferência e painel de palpite. |
| Tracking de mão | **MediaPipe HandLandmarker** (`@mediapipe/tasks-vision` 1.4.0, no navegador) | Fornece **só os 21 landmarks** da mão. |
| Testes | `cargo test` + `cargo llvm-cov`, Vitest + coverage v8, Playwright | Unitários, HTTP, integração da página e E2E. |

> **O MediaPipe não classifica nada.** Ele é um detector de pontos da mão, que transforma o frame da
> câmera em 21 coordenadas (pulso, articulações e pontas dos dedos). A decisão "a pinça está fechada?"
> é uma regra geométrica nossa (`pinch.ts`). O classificador de formas é **o nosso MLP**, treinado do
> zero neste repositório e executado no servidor Rust. Nenhum modelo pré-treinado participa da
> classificação.

---

## Requisitos

- **Rust ≥ 1.99** (edition 2024; `rust-version` no `Cargo.toml`)
- **Node.js 22.18+ ou 24.11+** (`engines` no `package.json`) e npm
- Navegador com webcam (Chrome/Edge/Firefox recentes). Sem câmera, a lousa funciona com mouse/toque.
- **Internet no primeiro uso da câmera**: o WASM e o modelo do MediaPipe vêm de CDN (jsDelivr e Google Storage).
- Opcional: `cargo-llvm-cov` (cobertura Rust) e os browsers do Playwright (`npx playwright install chromium`, para o E2E).

---

## Como rodar

```bash
cp .env.example .env
cargo run -- key:generate      # gera APP_KEY no .env
npm ci
npm run build                  # compila os assets (React/Tailwind) para public/build
cargo run -- serve             # http://127.0.0.1:8000
```

Abra **http://127.0.0.1:8000** e permita o acesso à câmera.

Para desenvolvimento com hot reload, use `npm run dev` no lugar de `npm run build` + `serve`. Ele sobe o
servidor Rust (recompila com `nodemon` quando `src/` muda), o worker de fila e o Vite em paralelo.

O modelo treinado já vem versionado em `models/model.json`, então não é preciso treinar para rodar o app.
O caminho pode ser trocado com `SHAPE_MODEL_PATH` no `.env`.

> O CLI `laravel` é **opcional**. Todo comando do framework funciona como `cargo run -- <comando>`
> (`serve`, `key:generate`, `route:list`, …).

---

## Como usar

| Ação | Como |
|---|---|
| Desenhar com a mão | Junte **polegar e indicador** (pinça fechada) e mova a mão. Para levantar a caneta, afaste os dedos. |
| Desenhar sem câmera | Arraste com **mouse**, **dedo** (touch) ou **caneta** sobre a lousa. |
| Limpar | Tecla **C** ou **Esc**, ou o botão *Limpar lousa* |
| Desfazer o último traço | Tecla **Z** (ou Ctrl/⌘+Z), ou o botão *Desfazer* |
| Modo sem câmera para testes | Abra `http://127.0.0.1:8000/?tracker=fake`. O MediaPipe é trocado por `window.__fakeHand.emit(landmarks)`, usado pelo E2E. |

O retângulo tracejado na imagem da webcam é a **área ativa**. Ela corresponde à lousa inteira, então
não é preciso levar a mão até a borda da câmera. O indicador de pinça mostra o estado (sem mão / aberta /
fechada) e a razão medida.

---

## Fluxo webcam → lousa → preprocess → predict

```mermaid
flowchart LR
    A[Webcam<br/>getUserMedia 640×480] --> B[MediaPipe<br/>HandLandmarker<br/>21 landmarks]
    B --> C[Pinça<br/>d 4,8 / d 0,9<br/>histerese 0,35 / 0,50]
    C --> D[Cursor<br/>ponto médio 4–8<br/>espelho + área ativa<br/>One Euro]
    D --> E[Lousa<br/>traços em 640×480]
    E -->|throttle 120 ms<br/>abort da anterior| F[POST /api/predict]
    F --> G[Valid#lt;NewPrediction#gt;<br/>≤64 traços, ≤4096 pts]
    G --> H[preprocess::rasterize<br/>bbox → centraliza → 28×28]
    H --> I[MLP 784-128-64-3<br/>ReLU]
    I --> J[softmax<br/>3 probabilidades]
    J --> K[UI: palpite +<br/>confiança + barras]
```

O mesmo fluxo, em texto:

```
webcam ─► MediaPipe (21 landmarks/frame) ─► pinça (razão + histerese) ─► cursor (espelho, área ativa, One Euro)
       ─► lousa: traços [[{x,y}…]…] em 640×480 ─► throttle 120 ms ─► POST /api/predict
       ─► Laravel for Rust: Valid<NewPrediction> ─► Classifier (singleton) ─► shape_ml::classify
              └─ preprocess::rasterize (bbox → escala pelo maior lado → centraliza → pincel suave 28×28)
                 └─ MLP 784→128→64→3 ─► softmax ─► {label, confidence, probabilities, latency_ms}
       ─► UI: rótulo + confiança + barras (ao vivo) ─► ao soltar a pinça: palpite final (aria-live)
```

**Passo a passo:**

1. **Webcam.** `getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } })` alimenta um
   `<video>` oculto. O canvas da esquerda desenha o frame espelhado (visão de selfie).
2. **Landmarks.** A cada frame (`requestAnimationFrame`), o `HandLandmarker` (modo `VIDEO`, 1 mão,
   delegate GPU com fallback para CPU) devolve 21 pontos normalizados em 0–1.
3. **Pinça.** `ratio = d(ponta do polegar 4, ponta do indicador 8) / d(pulso 0, MCP do médio 9)`. Dividir
   pelo tamanho da palma torna a medida independente da distância até a câmera. Com **histerese**, a pinça
   *fecha* quando `ratio < 0,35` e só *reabre* quando `ratio > 0,50`. Entre os dois limiares o estado
   anterior se mantém, então o traço não "pisca" quando os dedos tremem perto do limite.
4. **Cursor.** O cursor é o ponto médio entre polegar e indicador, espelhado (`x' = 1 − x`). A área ativa
   recorta 10% de cada borda da câmera e estica o centro para a lousa inteira. Por fim, o cursor é
   suavizado pelo **filtro One Euro** (`minCutoff 1,2 Hz`, `beta 15`), que fica estável com a mão parada
   e responde rápido com a mão em movimento.
5. **Lousa.** Com a pinça fechada, o traço é iniciado ou estendido. Pontos a menos de 1,5 px do anterior
   são descartados. Com a pinça aberta, o traço termina. Se a mão some por mais de **200 ms**, o traço
   também termina; falhas menores não quebram o traço.
6. **Predição ao vivo.** A cada ponto novo, um throttle *leading + trailing* de **120 ms** envia **todos os
   traços mais o traço em andamento**. Cada envio aborta o anterior (`AbortController`) e recebe um número
   de sequência, e respostas atrasadas são descartadas. Ao terminar o traço, a predição sai na hora como
   palpite final.
7. **Backend.** `POST /api/predict` valida o corpo com `Valid<NewPrediction>`: 1–64 traços, ≤ 4096
   pontos e coordenadas numéricas finitas. Entrada inválida recebe `422`. O `Classifier` é um
   **singleton** do container, carregado uma vez na primeira requisição.
8. **Pré-processamento** (`crates/shape-ml/src/preprocess.rs`): calcula a bounding box de todos os pontos,
   escala pelo **maior lado** (preserva a proporção), centraliza numa grade **28×28** com margem de 3 px e
   desenha os segmentos com um pincel suave (intensidade 1 até 0,5 px do traço, caindo a 0 em 1,5 px).
   **É a mesma função usada para gerar o dataset de treino**, o que elimina *training/serving skew*.
9. **MLP + softmax.** 784 → 128 (ReLU) → 64 (ReLU) → 3 → softmax. Com menos de 3 pontos (`MIN_POINTS`)
   não há palpite (`label: null`).
10. **UI.** Mostra o rótulo em pt-BR, a confiança, as barras por classe, a latência de ida e volta (medida
    no navegador) e o `latency_ms` do servidor. O leitor de tela só é avisado do palpite final.

Contratos completos (payloads, códigos de erro): [`docs/CONTRACTS.md`](docs/CONTRACTS.md),
[`docs/BACKEND.md`](docs/BACKEND.md) e [`docs/FRONTEND.md`](docs/FRONTEND.md).

---

## Dataset

Não existe dataset público de "pinça na webcam desenhando formas pela metade". Por isso o dataset é
**gerado**, e o gerador produz **traços** (listas de pontos), não pixels. Com traços dá para truncar o
desenho em qualquer fração (`completion`) e passar pelo mesmo `rasterize` usado em produção.

**Gerador** (`crates/shape-ml/src/data/geometry/generator.rs`):

- **Formas.** Círculos são elipses com proporção 0,8–1,25 e ondulação no raio. Quadrados são retângulos
  irregulares (proporção 0,8–1,25). Triângulos podem ser equiláteros, isósceles ou retângulos, com
  vértices perturbados.
- **Cantos** arredondados (Bézier), com *overshoot* ou vivos.
- **Rotação** de ±30°. Círculos e triângulos recebem rotação livre em 15% das amostras. Quadrados nunca
  passam de ±30°, porque a 45° viram losangos.
- **Ponto inicial e sentido** aleatórios. O fechamento é imperfeito: o traço termina entre 6% antes e
  10% depois do ponto inicial.
- **Desenho parcial.** 30% das amostras são completas. As demais têm `completion ~ U(0,2, 1)`, com o
  caminho truncado por comprimento de arco.
- **Ruído de mão.** Espaçamento irregular dos pontos, tremor gaussiano (0,2–1,2% do tamanho) e oscilação
  lenta (0,5–3%). Em 15% das amostras o traço é quebrado em 2, simulando a pinça que abre sem querer.
- **Escala e posição** aleatórias num canvas virtual de 800×600 (60–420 px), com 30–140 pontos.

**Splits** (balanceados, `classe = i mod 3`, seed base **42**; cada split tem seed própria derivada via
SplitMix64, e cada amostra usa um PRNG derivado de (seed do split, índice)):

| Split | Amostras | circle / square / triangle | Completas | Completion média | Checksum FNV-1a |
|---|---|---|---|---|---|
| train | 12.000 | 4.000 / 4.000 / 4.000 | 3.606 | 0,720 | `435051aa11053d55` |
| val | 2.000 | 667 / 667 / 666 | 593 | 0,725 | `146b8f7598010efe` |
| test | 2.000 | 667 / 667 / 666 | 613 | 0,714 | `d439801fd238a948` |

O `data/manifest.json` é versionado e guarda as seeds, os tamanhos, a contagem por classe, todos os
parâmetros do gerador e do pré-processamento e os checksums. Os arquivos `train/val/test.json` ficam
no `.gitignore` e podem ser regenerados de forma idêntica:

```bash
cargo run -p shape-ml --release -- generate --seed 42 --out data/
# opcionais: --train-size N --val-size N --test-size N
```

O comando também grava as prévias `data/samples/strokes.svg` (traços, acima) e `data/samples/rasters.svg`
(as imagens 28×28 que a rede de fato vê).

**Aumento de dados on-the-fly** (só no treino): a cada época, 80% das amostras recebem uma transformação
afim pequena (rotação ±10°, escala ±12%, cisalhamento ±0,12), e 35% delas são **re-truncadas**, sem
que a completion efetiva caia abaixo de 0,2. Depois disso passam de novo pelo mesmo `rasterize`.
O experimento registrado em `crates/shape-ml/README.md` mostrou que o aumento rende mais do que
triplicar o dataset: 96,40% contra 95,90% com 36 mil amostras sem aumento.

---

## Treino

**Arquitetura:** `28×28 (784) → Dense 784→128 → ReLU → Dense 128→64 → ReLU → Dense 64→3 → softmax`

| Camada | Conta | Parâmetros |
|---|---|---|
| Dense 784→128 | 784·128 + 128 | 100.480 |
| Dense 128→64 | 128·64 + 64 | 8.256 |
| Dense 64→3 | 64·3 + 3 | 195 |
| **Total** | | **108.931** |

| Hiperparâmetro | Valor |
|---|---|
| Inicialização | He normal, `N(0, 2/fan_in)`, biases = 0 |
| Perda | softmax + entropia cruzada combinadas (`∂L/∂z = (p − y)/B`) |
| Otimizador | **Adam** (β1 0,9, β2 0,999, ε 1e-8) + weight decay desacoplado 1e-4 (não aplicado aos biases) |
| Learning rate | 1e-3, multiplicado por 0,95 a cada época |
| Batch | 64, embaralhado a cada época com PRNG semeado |
| Épocas | até 40, com **early stopping** pela perda de validação (paciência 6), restaurando o melhor checkpoint |
| Precisão | `f32`, single-thread (determinístico) |

Nesta execução, o treino parou na época **28** e restaurou a melhor, a **22** (`val_loss` 0,0769).
Levou **8,3 s** em `--release` (`training_seconds: 8.3157`).

**Reprodutibilidade.** Todo o acaso (geração, aumento, embaralhamento, inicialização) vem de um PCG32
com seeds derivadas de `--seed`. Não há paralelismo nem ordem de iteração não determinística. Rodar
de novo com a mesma seed produz `model.json` e `training_log.csv` idênticos byte a byte, e o teste
`crates/shape-ml/tests/determinism.rs` verifica isso numa configuração reduzida.

```bash
cargo run -p shape-ml --release -- generate --seed 42 --out data/
cargo run -p shape-ml --release -- train    --data data/ --seed 42 --out models/
cargo run -p shape-ml --release -- evaluate --model models/model.json --data data/test.json
```

Flags do `train`: `--epochs`, `--batch-size`, `--lr`, `--lr-decay`, `--weight-decay`, `--patience`,
`--hidden 128,64`, `--train-size` e `--augment on|off`. A saída vai para `models/`: `model.json`,
`metrics.json`, `training_log.csv`, `learning_curve.svg` e `confusion_matrix.svg`.

<p align="center">
  <img src="models/learning_curve.svg" alt="Curva de aprendizado: perda e acurácia de treino e validação por época" width="760">
</p>

> As métricas de treino por época são medidas sobre os dados **aumentados**, por isso ficam abaixo das
> de validação. A `train_accuracy` final (97,68%) é medida sobre os dados originais.

---

## Resultados

Todos os números abaixo vêm de [`models/metrics.json`](models/metrics.json) (seed 42, treinado em
2026-12-15).

| Split | Acurácia | Perda |
|---|---|---|
| Treino (dados originais) | 97,68% | 0,0564 |
| Validação | 96,85% | 0,0769 |
| **Teste** (2.000, todas as completions) | **96,40%** | 0,0878 |
| Teste, só formas completas (613) | **100,00%** | — |

**Por fração desenhada (teste):**

| Completion | Acurácia | n |
|---|---|---|
| 0,2–0,4 | 85,71% | 357 |
| 0,4–0,6 | 95,70% | 372 |
| 0,6–0,8 | 98,52% | 337 |
| 0,8–1,0 | 100,00% | 934 |

**Por classe (teste):**

| Classe | Precisão | Recall | F1 | Suporte |
|---|---|---|---|---|
| círculo | 0,9940 | 0,9985 | 0,9963 | 667 |
| quadrado | 0,9474 | 0,9445 | 0,9459 | 667 |
| triângulo | 0,9504 | 0,9489 | 0,9497 | 666 |

**Matriz de confusão (teste; linhas = real, colunas = previsto):**

| real \ previsto | círculo | quadrado | triângulo |
|---|---|---|---|
| **círculo** | 666 | 1 | 0 |
| **quadrado** | 4 | 630 | 33 |
| **triângulo** | 0 | 34 | 632 |

<p align="center">
  <img src="models/confusion_matrix.svg" alt="Matriz de confusão no conjunto de teste" width="420">
</p>

Quase todos os erros (67 de 72) são **quadrado ↔ triângulo** em desenhos muito parciais. O começo dos
dois costuma ser o mesmo: uma linha ou um "L".

**Palpite precoce** (a métrica que mais importa para a UI). Cada uma das 613 formas completas do teste é
"redesenhada" em passos de 5%, com um palpite a cada passo, como a UI faz. A métrica é a menor fração a
partir da qual o palpite fica **correto e não muda mais**:

| | Valor |
|---|---|
| Média | **21,0%** do traço (mediana 15%) |
| Por classe | círculo 16,1% · triângulo 18,5% · quadrado 27,5% |
| Formas sem palpite estável | 0 de 613 |

| Fração desenhada | 10% | 20% | 25% | 30% | 40% | 50% | 60% | 70% | 80% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| Acurácia | 43,4% | 69,2% | 77,3% | 89,1% | 94,9% | 97,2% | 97,4% | 99,0% | 99,8% | 100% |

> Com 10% do traço a acurácia (43%) fica perto do acaso (33%). É o esperado, já que um arco curto e
> um segmento reto quase não carregam informação. O modelo nunca viu desenhos abaixo de 20% no treino.

---

## Testes e cobertura

| Camada | Comando | Meta |
|---|---|---|
| Tudo (Rust) | `cargo test --workspace` | — |
| Núcleo ML | `cargo llvm-cov -p shape-ml --summary-only` | ≥ 90% de linhas (CI: `--fail-under-lines 90`) |
| Backend | `cargo llvm-cov --package shape-guesser --ignore-filename-regex 'crates/' --summary-only` | ≥ 90% de linhas (CI) |
| Frontend | `npm run test:coverage` | linhas/funções/statements ≥ 90%, branches ≥ 85% (`vite.config.ts`) |
| E2E | `npm run test:e2e` (Playwright, Chromium, testes em `e2e/`) | fluxo real com `?tracker=fake` |

Cobertura medida nesta versão (comandos acima, em 2026-12-15):

| Camada | Testes | Linhas | Funções | Regiões / branches |
|---|---|---|---|---|
| `shape-ml` (núcleo ML) | 64 (63 unitários + determinismo) | **99,04%** | 97,80% | 98,23% regiões |
| `shape-guesser` (backend) | 26 (HTTP + serviço) | **95,65%** | 96,15% | 92,83% regiões |
| Frontend (Vitest, 15 arquivos) | 84 | **99,31%** | 98,87% | 97,57% branches |

> Se a cobertura Rust aparecer bem mais baixa que o esperado (~72%), rode `cargo llvm-cov clean --workspace`
> antes: perfis antigos de outras builds contaminam o relatório.

O que os testes cobrem:

- **ML:** *gradient check* numérico de Dense, ReLU e softmax + entropia cruzada; Adam numa função
  convexa; invariância a translação e escala do `rasterize`; entradas degeneradas (ponto único, linha,
  NaN, coordenadas gigantes); gerador e splits; early stopping restaurando o melhor checkpoint;
  determinismo byte a byte; CLI.
- **Backend:** testes HTTP com `#[laravel::test]` cobrindo caminho feliz, `422` com cada regra de
  validação, limites inclusivos, `503` sem modelo/métricas e a página Inertia.
- **Frontend:** lógica pura (pinça, One Euro, throttle, predictor, payload), hooks, componentes, o adaptador
  MediaPipe com mocks e a página inteira com tracker falso, ponteiro, teclado e `fetch` mockado.
- **E2E:** Playwright contra o app real (`cargo run -- serve` + assets buildados), desenhando com
  `window.__fakeHand` e com o mouse.

Também: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
`npm run types:check` e `npm run check`. Tudo isso roda em `.github/workflows/ci.yml`.

---

## Estrutura do repositório

```
capstone5/
├── crates/shape-ml/              # ML do zero (biblioteca + CLI `shape-ml`) — ver crates/shape-ml/README.md
│   ├── src/core/                 # matrix, dense, relu, softmax, loss, adam, init, gradcheck
│   ├── src/data/                 # gerador sintético (geometry/), augment, dataset/splits/manifest
│   ├── src/training/             # trainer (Adam, early stopping), metrics, report (SVG)
│   ├── src/utils/                # PCG32 + Box-Muller, SplitMix64, FNV-1a, ISO-8601
│   ├── src/preprocess.rs         # traços → 28×28 (o mesmo no treino e no serving)
│   ├── src/model.rs              # MLP + formato model.json
│   └── tests/determinism.rs      # mesma seed ⇒ mesmos bytes
├── data/
│   ├── manifest.json             # seeds, tamanhos, parâmetros, checksums (versionado)
│   └── samples/                  # strokes.svg, rasters.svg
├── models/                       # model.json, metrics.json, training_log.csv, *.svg (versionados)
├── src/                          # app Laravel for Rust
│   ├── app.rs                    # rotas, middleware Inertia
│   ├── routes/{web,api}.rs       # GET /, POST /api/predict, GET /api/model
│   ├── http/handlers/            # shape_guesser, predictions (Valid<NewPrediction>), model
│   ├── services/classifier.rs    # Classifier #[singleton]
│   └── config/services.rs        # SHAPE_MODEL_PATH
├── tests/                        # testes HTTP (#[laravel::test]) e do serviço
├── resources/js/
│   ├── pages/ShapeGuesser.tsx    # a página (dois canvas + painel)
│   ├── components/               # BoardCanvas, PredictionPanel, ProbabilityBars, ModelCard, …
│   ├── hooks/                    # useHandTracker, useHandInput, useBoard, usePrediction, …
│   ├── lib/                      # pinch, one-euro, hand-cursor, throttle, predictor, api, render, …
│   └── tracking/                 # MediaPipe, FakeHandTracker (?tracker=fake)
├── e2e/                          # testes Playwright
├── docs/                         # CONTRACTS.md, BACKEND.md, FRONTEND.md
├── ARCHITECTURE.html             # livro-texto interativo do projeto
├── PROMPT.md · PLAN.md · README.md
└── .github/workflows/ci.yml
```

---

## Limitações honestas

- **Só dados sintéticos.** O gerador imita a pinça na webcam (tremor, oscilação, pinça que solta), mas
  não foi calibrado com desenhos reais. A acurácia em uso real deve ficar **abaixo** dos 96,4% do teste
  sintético. Coletar desenhos reais é o próximo passo natural.
- **Desenhos muito parciais são ambíguos por natureza.** Com 20–40% do traço, um quadrado e um triângulo
  são frequentemente a mesma linha ou o mesmo "L" (85,7% de acurácia nessa faixa, e 67 dos 72 erros do
  teste são quadrado ↔ triângulo). Nenhum modelo acerta isso de forma confiável. A confiança exibida
  deve ser lida nesse contexto.
- **Não há classe "outro".** Qualquer rabisco (uma estrela, um "U", uma espiral, texto) recebe um dos
  três rótulos, às vezes com confiança alta, porque o softmax sempre soma 1.
- **Losangos estão fora da distribuição.** Quadrados foram gerados só até ±30°. Um quadrado girado 45°
  pode virar "triângulo".
- **Sem informação temporal.** O MLP vê só a imagem 28×28 acumulada, não a ordem nem a velocidade dos
  pontos. Uma rede sequencial poderia aproveitar isso.
- **Precisa de internet para a câmera.** O WASM e o modelo do MediaPipe vêm de CDN. Offline, só o
  fallback de mouse/toque funciona.
- **Latência de rede.** A inferência roda no servidor. O forward custa menos de 1 ms (`latency_ms`), mas
  cada palpite paga a ida e volta HTTP. Em localhost isso é desprezível, mas num servidor remoto a
  sensação de "tempo real" depende da rede. O throttle de 120 ms e o abort das requisições antigas
  limitam a carga.
- **Laravel for Rust é beta** (`laravel-rust` 0.3). As APIs do framework podem mudar entre versões.
- **Uma seed só.** Todos os números vêm de uma única execução (seed 42). Não medimos a variância entre
  seeds.
- **Uma mão, um usuário.** Só uma mão é rastreada. Câmeras 16:9 são recortadas para 4:3, e nesse caso a
  área ativa tracejada é aproximada.

---

## Referências

- Aurélien Géron. *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3ª ed. O'Reilly,
  2022. MLP, backpropagation, inicialização He, Adam, early stopping, divisão train/val/test e matriz de
  confusão.
- Chip Huyen. *Designing Machine Learning Systems*. O'Reilly, 2022. *Training/serving skew* (o motivo de o
  pré-processamento ser um código só), dados sintéticos e aumento de dados, e avaliação além da
  acurácia (fatias por completude).
- Eli Stevens, Luca Antiga e Thomas Viehmann. *Deep Learning with PyTorch*. Manning, 2020. Referência
  **conceitual** para tensores, loop de treino e camadas. Nenhum código PyTorch é usado aqui.
- Géry Casiez, Nicolas Roussel e Daniel Vogel. "1 € Filter: A Simple Speed-based Low-pass Filter for
  Noisy Input in Interactive Systems". CHI 2012. O filtro One Euro do cursor.
- Diederik P. Kingma e Jimmy Ba. "Adam: A Method for Stochastic Optimization". ICLR 2015.
- Kaiming He et al. "Delving Deep into Rectifiers". ICCV 2015. Inicialização He.
- MediaPipe Hand Landmarker — documentação do Google AI Edge (topologia dos 21 landmarks).
- Laravel for Rust — https://laravel.com/rust/docs

---

Licença: MIT ([`LICENSE.md`](LICENSE.md), herdada do skeleton do Laravel for Rust).
