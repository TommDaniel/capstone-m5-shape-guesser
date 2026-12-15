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
| Modelo | MLP 784 → 128 → 64 → 3 (ReLU + Softmax), Adam, cross-entropy |
| Testes | `cargo test` + `cargo llvm-cov`, Vitest + coverage v8, Playwright E2E |

---

## Estrutura de Arquivos

```
capstone5/
├── crates/shape-ml/            # ML do zero (biblioteca + CLI `shape-ml`)
│   └── src/
│       ├── core/               # matriz, dense, relu, softmax, loss, adam, init
│       ├── utils/rng.rs        # PRNG com seed (reprodutibilidade)
│       ├── data/               # gerador sintético de traços + splits
│       ├── preprocess.rs       # traços → grade 28×28 (mesmo código no treino e no serving)
│       ├── model.rs            # MLP + (de)serialização JSON
│       ├── training/           # loop de treino, métricas, relatórios SVG
│       └── cli.rs / main.rs    # generate | train | evaluate
├── data/manifest.json          # seeds, tamanhos, checksums dos splits
├── models/                     # model.json, metrics.json, training_log.csv, *.svg
├── src/                        # app Laravel for Rust (rotas, handlers, Inertia)
├── tests/                      # testes HTTP (#[laravel::test])
├── resources/js/               # React: página ShapeGuesser, tracking, lousa, UI
├── e2e/                        # Playwright
├── docs/                       # CONTRACTS, BACKEND, FRONTEND
├── PROMPT.md · PLAN.md · README.md · ARCHITECTURE.html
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
[MLP] → logits → Softmax → probabilidades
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
- [ ] PRNG com seed, inicialização He
- [ ] Dense (forward/backward), ReLU, Softmax + Cross-Entropy, Adam
- [ ] Gradient check numérico nos testes
- [ ] Pré-processamento (rasterização 28×28)
- [ ] Gerador sintético com desenhos **parciais** (completion 0.2–1.0) e ruído de "mão trêmula"
- [ ] Treino com early stopping, métricas, logs e gráficos SVG
- [ ] CLI `generate | train | evaluate`

### Fase 2: Backend (Laravel for Rust)
- [ ] `POST /api/predict`, `GET /api/model`, página Inertia `/`
- [ ] Validação tipada, modelo carregado uma vez em memória
- [ ] Testes HTTP

### Fase 3: Frontend (React + Tailwind)
- [ ] Dois canvas (webcam | lousa), tracking de mão, detecção de pinça
- [ ] Inferência ao vivo com throttle e cancelamento
- [ ] Painel de palpite + probabilidades, fallback com mouse/touch
- [ ] Tracker falso para E2E

### Fase 4: Qualidade & Documentação
- [ ] Cobertura ≥ 90% (Rust e TS)
- [ ] E2E Playwright
- [ ] README, ARCHITECTURE.html, evidência de treino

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
A rede é minúscula (< 1 ms por forward); o custo dominante é a ida e volta HTTP local
(poucos ms), compatível com ~8 palpites/segundo. Mantém o modelo em um lugar só.

---

## Métricas de Sucesso

| Métrica | Objetivo |
|---------|----------|
| Acurácia no teste (desenho completo) | ≥ 95% |
| Acurácia com desenho parcial | reportada por faixa de completude |
| Latência de predição (servidor) | < 5 ms |
| Cobertura de testes | ≥ 90% |
| Reprodutibilidade | mesma seed → mesmos pesos |
