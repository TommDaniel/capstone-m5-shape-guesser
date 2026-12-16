# Plano de Implementação: Hand Drawing Shape Guesser

## Visão Geral

App web em que a pessoa desenha com a **pinça (polegar + indicador)** na frente da webcam e um
classificador **treinado do zero em Rust** tenta adivinhar — em tempo real, antes do desenho
terminar — se é um **círculo**, **quadrado** ou **triângulo**.

---

## Stack Tecnológica

| Componente | Tecnologia |
|------------|------------|
| Núcleo de ML | Rust puro (crate `shape-ml`) — só `serde`/`serde_json`, **zero frameworks de ML** |
| Backend | Laravel for Rust (`laravel-rust` 0.3 — Axum + Tokio) |
| Frontend | React 19 + TypeScript + Tailwind v4, via Inertia v3 (Vite Plus) |
| Tracking de mão | MediaPipe HandLandmarker (no browser — só fornece landmarks, não classifica) |
| Modelo | MLP 784 → 256 → 64 → 3 (ReLU + Dropout + Softmax), Adam/AdamW, cross-entropy — 217.603 parâmetros, config escolhida por busca aleatória |
| Testes | `cargo test` + `cargo llvm-cov`, Vitest + coverage v8, Playwright E2E |

---

## Estrutura de Arquivos

```
capstone5/
├── crates/shape-ml/            # ML do zero (biblioteca + CLI `shape-ml`)
│   └── src/
│       ├── core/               # matriz, dense, relu, softmax, loss, dropout, adam, sgd, init, gradcheck
│       ├── utils/rng.rs        # PRNG com seed (reprodutibilidade)
│       ├── data/               # gerador sintético de traços + splits
│       ├── preprocess.rs       # traços → grade 28×28 (mesmo código no treino e no serving)
│       ├── model.rs            # MLP + (de)serialização JSON
│       ├── training/           # loop de treino, métricas, relatórios SVG, experimentos (busca/seeds/ablação)
│       └── cli.rs / main.rs    # generate | train | evaluate | tune | seeds | ablate
├── data/manifest.json          # seeds, tamanhos, checksums dos splits
├── models/                     # model.json, metrics.json, training_log.csv, *.svg, tuning/, seeds/, ablation/
├── src/                        # app Laravel for Rust (rotas, handlers, Inertia)
├── tests/                      # testes HTTP (#[laravel::test])
├── resources/js/               # React: página ShapeGuesser, tracking, lousa, UI
├── e2e/                        # Playwright
├── docs/                       # CONTRACTS, BACKEND, FRONTEND
├── PROMPT.md · PLAN.md · README.md · RELATORIO.md · ARCHITECTURE.html
```

---

## Fluxo do Sistema

```
Webcam (getUserMedia)
    ↓
[MediaPipe HandLandmarker] → 21 landmarks por frame
    ↓
[Detector de pinça] → razão d(polegar,indicador)/d(pulso,MCP médio) com histerese
    ↓
[Lousa] → traços [{x,y}...] (cursor suavizado com One Euro filter)
    ↓  POST /api/predict (throttle ~120 ms, desenho parcial)
[Laravel for Rust handler] → validação tipada (Valid<T>)
    ↓
[shape_ml::preprocess] → bbox → centraliza → escala → rasteriza 28×28
    ↓
[MLP 784-256-64-3] → logits → Softmax → probabilidades
    ↓
UI: palpite + confiança + barras por classe (atualiza enquanto desenha)
```

---

## Fases de Implementação

### Fase 0: Fundação
- [x] Scaffold Laravel for Rust (skeleton oficial), SQLite, workspace Cargo
- [x] Contratos entre módulos (`docs/CONTRACTS.md`)
- [x] Repositório GitHub

### Fase 1: Núcleo de ML (Rust, do zero)
- [x] PRNG com seed, inicialização He
- [x] Dense (forward/backward), ReLU, Softmax + Cross-Entropy, Adam
- [x] Gradient check numérico nos testes
- [x] Pré-processamento (rasterização 28×28)
- [x] Gerador sintético com desenhos **parciais** (completion 0.2–1.0) e ruído de "mão trêmula"
- [x] Treino com early stopping, métricas, logs e gráficos SVG
- [x] CLI `generate | train | evaluate`

### Fase 2: Backend (Laravel for Rust)
- [x] `POST /api/predict`, `GET /api/model`, página Inertia `/`
- [x] Validação tipada, modelo carregado uma vez em memória
- [x] Testes HTTP

### Fase 3: Frontend (React + Tailwind)
- [x] Dois canvas (webcam | lousa), tracking de mão, detecção de pinça
- [x] Inferência ao vivo com throttle e cancelamento
- [x] Painel de palpite + probabilidades, fallback com mouse/touch
- [x] Tracker falso para E2E

### Fase 4: Qualidade & Documentação
- [x] Cobertura ≥ 90% (Rust e TS)
- [x] E2E Playwright
- [x] README, ARCHITECTURE.html, evidência de treino

### Fase 5: Experimentos & Relatório
- [x] Dropout invertido (com PRNG próprio, determinístico) e SGD com momento (para comparação)
- [x] Busca aleatória de hiperparâmetros (`tune`): 30 trials + config manual, escolha pela perda de validação, paralela nas 12 threads → MLP 784-256-64-3 (trial 17); a config manual ficou em 4º de 31
- [x] Robustez a seeds (`seeds`): 5 seeds, config final vs. manual (média ± desvio)
- [x] Ablação (`ablate`): remover uma técnica por vez, seed 42 e 5 seeds
- [x] Correção de reprodutibilidade: manifest gravado por versão anterior do gerador → dados, busca, treino, seeds e ablação refeitos; `generate` e `train` conferidos byte a byte
- [x] `RELATORIO.md` (relatório narrativo: o quê / por quê / para quê de cada decisão), README reescrito, números atualizados em ARCHITECTURE.html e docs/

---

## Decisões Técnicas

### Por que o pré-processamento fica no Rust (e não no browser)?
O **mesmo** código rasteriza os traços sintéticos no treino e os traços reais no serving.
Isso elimina *training/serving skew* (Designing Machine Learning Systems, cap. 8).

### Por que traços (e não pixels) no dataset?
Traços permitem **truncar o desenho** em qualquer fração (`completion`), gerando exemplos de
desenho incompleto — exatamente o que a inferência em tempo real enxerga.

### Por que MLP e não CNN?
Entrada pequena (28×28), três classes e dados sintéticos: um MLP chega a alta acurácia,
treina em segundos em Rust puro e tem forward/backward fáceis de explicar e testar.

### Por que inferência no servidor?
A rede é minúscula (< 1 ms por forward; medido ≈ 0,04 ms); o custo dominante é a ida e volta HTTP
local (< 1 ms), compatível com ~8 palpites/segundo. Mantém o modelo em um lugar só.

### Por que busca aleatória (e não em grade)?
Com o mesmo orçamento, testa muito mais valores distintos de cada hiperparâmetro (Bergstra & Bengio,
2012). Escolha só pela validação; o teste fica intocado. Resultado honesto: a config da busca vence na
validação, mas não melhora o teste (a manual fica 0,27 p.p. acima, dentro do ruído); não trocamos
olhando o teste, para não contaminá-lo.

### Por que treinar na CPU e não na GPU?
Modelo pequeno (12 s de treino), sem frameworks (kernels de GPU teriam de ser escritos do zero),
GPU AMD sem CUDA/ROCm oficial, e a ordem não determinística das somas na GPU quebraria a
reprodutibilidade byte a byte. A GPU é usada onde importa: no MediaPipe, no navegador. Os
experimentos usam as 12 threads da CPU em paralelo. Ver `RELATORIO.md` §10.3.

---

## Fase 6 — Feedback do teste com mão real

- [x] Diagnóstico por teste de estresse (`shape-ml robustness`): risco solto 41% e três formas 33% eram a causa do "sempre triângulo"
- [x] `segment`: agrupa traços em formas, descarta ruído e classifica cada forma sozinha (sem retreinar)
- [x] API `shapes` + etiquetas na lousa + lista "Formas na lousa"
- [x] Gesto de mão aberta (1 s) para limpar; anti-flicker da pinça; recorte correto de câmera 16:9
- [x] Testes: ML 94, backend 30, Vitest 115, E2E 41; cobertura ≥ 90% mantida

---

## Métricas de Sucesso

| Métrica | Objetivo | Resultado |
|---------|----------|-----------|
| Acurácia no teste (desenho completo) | ≥ 95% | 100% (613/613); 96,30% em todas as frações |
| Acurácia com desenho parcial | reportada por faixa de completude | 87,11% (0,2–0,4) … 100% (0,8–1,0); palpite estável com 22,2% do traço |
| Latência de predição (servidor) | < 5 ms | ≈ 0,04 ms |
| Robustez a ruído de webcam | ≥ 95% em cada cenário de estresse | risco solto 41% → 100%, três formas 33% → 100% (`models/robustness.json`) |
| Cobertura de testes | ≥ 90% | ML 99,07% · backend 95,61% · frontend 99,31% (linhas) |
| Reprodutibilidade | mesma seed → mesmos pesos | byte a byte (`tests/determinism.rs`; dados e `model.json` reconferidos) |
