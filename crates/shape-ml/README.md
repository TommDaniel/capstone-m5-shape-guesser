# shape-ml — classificador de formas do zero, em Rust puro

Este crate classifica desenhos feitos à mão (pinça na webcam) em **círculo**, **quadrado** ou
**triângulo**, inclusive **antes de o desenho terminar**. Tudo foi implementado do zero: álgebra,
camadas, backpropagation, otimizador, PRNG, gerador de dados, treino, métricas e gráficos.
O núcleo não usa nenhum framework de ML. As únicas dependências são `serde` e `serde_json`,
para ler e gravar JSON.

## Arquitetura do código

A organização espelha o projeto de referência do curso (`src/core`, `src/training`, `src/cli`, `src/utils`):

```
src/
├── lib.rs               API pública: Shape, Point, Stroke, Prediction, classify
├── preprocess.rs        traços → imagem 28×28 (MESMO código no treino e na API)
├── model.rs             MLP + formato model.json + validação (ModelError)
├── core/
│   ├── matrix.rs        "tensor" 2D row-major
│   ├── dense.rs         Y = X·W + b   (forward + backward à mão)
│   ├── relu.rs          max(0, x)     (forward + backward com máscara)
│   ├── softmax.rs       softmax estável (subtrai o máximo)
│   ├── loss.rs          softmax + entropia cruzada combinadas: ∂L/∂z = (p − y)/B
│   ├── adam.rs          Adam com correção de viés + weight decay desacoplado
│   └── init.rs          inicialização He: N(0, 2/fan_in)
├── data/
│   ├── geometry/        caminhos (comprimento de arco, truncamento) + generator.rs
│   ├── augment.rs       aumento de dados on-the-fly (por época)
│   └── dataset.rs       splits, manifest.json, prévias SVG
├── training/
│   ├── trainer.rs       mini-batches, Adam, decaimento do LR, early stopping
│   ├── metrics.rs       confusão, P/R/F1, por completion, palpite precoce
│   └── report.rs        learning_curve.svg / confusion_matrix.svg (SVG à mão)
├── utils/               rng.rs (PCG32 + Box-Muller), time.rs (ISO-8601), checksum FNV-1a
├── cli.rs               parsing de argumentos (testável) + comandos
└── main.rs              binário `shape-ml` (só chama cli::main_with_args)
```

## Modelo

```
28×28 (784) ─► Dense 784→128 ─► ReLU ─► Dense 128→64 ─► ReLU ─► Dense 64→3 ─► softmax
```

**Contagem de parâmetros** (pesos + biases):

| Camada | Conta | Parâmetros |
|---|---|---|
| Dense 784→128 | 784·128 + 128 | 100.480 |
| Dense 128→64 | 128·64 + 64 | 8.256 |
| Dense 64→3 | 64·3 + 3 | 195 |
| **Total** | | **108.931** |

O MLP é pequeno de propósito. A entrada é uma imagem 28×28 de traço fino e só existem três
classes, então ~109 mil parâmetros bastam. Uma inferência leva bem menos de 1 ms, o que permite
palpites em tempo real a cada ~120 ms.

## Pré-processamento (sem training/serving skew)

`preprocess::rasterize` é **a mesma função** usada para gerar as entradas de treino e para
servir `POST /api/predict`. O fluxo é:

1. Calcular a bounding box de todos os pontos finitos.
2. Escalar pelo **maior lado**, preservando a proporção. Se a bbox for degenerada (um ponto só),
   a escala é 0 e o desenho vai para o centro, sem divisão por zero. Uma linha reta funciona
   normalmente.
3. Centralizar, com margem de 3 px.
4. Pintar os segmentos com pincel suave: intensidade 1 até 0,5 px do traço, caindo
   linearmente até 0 em 1,5 px. Onde segmentos se sobrepõem, vale o máximo.

O resultado é invariante a translação e escala. Coordenadas em pixels do canvas (y para baixo)
funcionam direto.

## Gerador sintético de dados

O gerador produz **traços**, não pixels. Cada amostra guarda `label`, `completion` e `strokes`.
O objetivo é imitar o desenho tremido de pinça na webcam:

- **Formas**: círculos são elipses com proporção 0,8–1,25 e ondulação de baixa frequência no
  raio. Quadrados são retângulos levemente irregulares, com proporção 0,8–1,25. Triângulos
  podem ser equiláteros, isósceles ou retângulos, com vértices perturbados.
- **Cantos**: arredondados (Bézier), com *overshoot* (passam do vértice) ou vivos.
- **Rotação**: ±30°. Círculos e triângulos recebem rotação livre em 15% das amostras.
  Quadrados nunca passam de ±30°: um quadrado a 45° é um **losango**, que tratamos como fora
  da distribuição (ver limitações).
- **Ponto inicial e sentido** aleatórios. Polígonos começam num vértice em 70% das amostras.
- **Fechamento imperfeito**: o traço termina entre 6% antes e 10% depois do ponto inicial.
- **Desenho parcial**: 30% das amostras são completas. As demais têm `completion ~ U(0,2, 1)`,
  com o caminho truncado por comprimento de arco. É isso que ensina o modelo a chutar cedo.
- **Ruído de mão**: espaçamento irregular dos pontos (velocidade variável com jitter
  log-normal), tremor gaussiano por ponto (0,2–1,2% do tamanho) e oscilação lenta (0,5–3%).
- **Pinça solta**: 15% das amostras são quebradas em 2 traços, perdendo alguns pontos e com
  pequeno deslocamento entre eles.
- **Escala e posição** aleatórias num canvas virtual de 800×600 (tamanho de 60 a 420 px).

**Splits**: treino 12.000 / validação 2.000 / teste 2.000, balanceados (classe = i mod 3).
Cada split tem seed própria, derivada da seed base via SplitMix64. Cada amostra usa um PRNG
derivado de (seed do split, índice).

`generate` grava em `data/`:

- `train.json`, `val.json` e `test.json`, que ficam no gitignore e são reproduzíveis pela seed;
- `manifest.json`, versionado: seed, tamanhos, contagem por classe, parâmetros do gerador e
  checksum FNV-1a de cada split;
- `samples/strokes.svg` e `samples/rasters.svg`, com prévias por classe e por completion
  (30/50/75/100%).

**Aumento de dados on-the-fly**: a cada época, 80% das amostras de treino recebem uma
transformação afim pequena (rotação ±10°, escala x/y ±12%, cisalhamento ±0,12). Em 35% delas o
desenho também é **truncado de novo**, sem que a completion efetiva caia abaixo de 0,2. Depois
disso, as amostras são rasterizadas de novo pelo mesmo `rasterize`. Num experimento, isso rendeu
mais que triplicar o dataset (36 mil amostras sem aumento):

| Configuração | Teste | 0,2–0,4 | Palpite precoce |
|---|---|---|---|
| 12k amostras, sem aumento | 94,70% | 78,7% | 26,7% |
| 36k amostras, sem aumento | 95,90% | 83,5% | 24,0% |
| **12k amostras + aumento (final)** | **96,40%** | **85,7%** | **21,0%** |

## Treino

| Hiperparâmetro | Valor |
|---|---|
| Inicialização | He normal (biases = 0) |
| Perda | softmax + entropia cruzada (gradiente combinado, estável) |
| Otimizador | Adam (β1 0,9, β2 0,999, ε 1e-8), weight decay desacoplado 1e-4 (sem decay nos biases) |
| Learning rate | 1e-3, multiplicado por 0,95 a cada época |
| Batch | 64, embaralhado a cada época (PRNG com seed) |
| Épocas | até 40, com early stopping (paciência 6) pela perda de validação; restaura o melhor checkpoint |
| Precisão | f32, single-thread (determinístico) |

O treino leva **~8 s** em release (28 épocas, ~0,3 s cada). Rodar de novo com a mesma seed gera
`model.json` e `training_log.csv` **idênticos byte a byte**. O teste `tests/determinism.rs`
prova isso numa configuração minúscula.

As métricas de treino exibidas por época são medidas nos dados **aumentados**, por isso ficam
abaixo das de validação. O `train_accuracy` do `metrics.json` (97,68%) é medido nos dados
originais.

## Como reproduzir

Na raiz do repositório:

```bash
cargo run -p shape-ml --release -- generate --seed 42 --out data/
cargo run -p shape-ml --release -- train    --data data/ --seed 42 --out models/
cargo run -p shape-ml --release -- evaluate --model models/model.json --data data/test.json
```

Flags extras:

- `generate`: `--train-size`, `--val-size`, `--test-size`
- `train`: `--epochs`, `--batch-size`, `--lr`, `--lr-decay`, `--weight-decay`, `--patience`,
  `--hidden 128,64`, `--train-size`, `--augment on|off`
- `evaluate`: `--out arquivo.json`

O `train` grava em `models/` os arquivos `model.json`, `metrics.json`, `training_log.csv`,
`learning_curve.svg` e `confusion_matrix.svg`.

Para checar qualidade e cobertura:

```bash
cargo test -p shape-ml
cargo clippy -p shape-ml --all-targets -- -D warnings
cargo llvm-cov -p shape-ml --summary-only     # ~99% de linhas
```

## Resultados (seed 42, teste com 2.000 amostras)

| Métrica | Valor |
|---|---|
| Acurácia no teste (todas as completions) | **96,40%** (loss 0,0878) |
| Acurácia em formas completas | **100,0%** (613/613) |
| Treino / validação | 97,68% / 96,85% |

| Completion | Acurácia | n |
|---|---|---|
| 0,2–0,4 | 85,71% | 357 |
| 0,4–0,6 | 95,70% | 372 |
| 0,6–0,8 | 98,52% | 337 |
| 0,8–1,0 | 100,0% | 934 |

| Classe | Precisão | Recall | F1 |
|---|---|---|---|
| circle | 0,994 | 0,999 | 0,996 |
| square | 0,947 | 0,945 | 0,946 |
| triangle | 0,950 | 0,949 | 0,950 |

**Palpite precoce.** Cada forma completa do teste é "redesenhada" em passos de 5%, e o modelo
faz uma predição a cada passo, como a UI faz. Medimos a menor fração a partir da qual o palpite
fica correto **e não muda mais**:

- média de **21,0%** do traço (mediana 15%);
- por classe: círculo 16%, triângulo 19%, quadrado 27%;
- 0 de 613 formas sem palpite estável.

Acurácia ao longo do desenho: 69% com 20% do traço, 89% com 30%, 97% com 50% e 100% com 100%.

Quase todos os erros são quadrado ↔ triângulo em desenhos muito parciais: o início de um
quadrado e o de um triângulo são, ambos, um "L" ou uma linha reta.

## Limitações (honestas)

- **Só dados sintéticos.** O gerador tenta imitar a pinça na webcam, mas não foi calibrado com
  desenhos reais. A acurácia em uso real deve ser menor que a do teste sintético.
- **Desenhos muito parciais são ambíguos por natureza.** Com 20–30% do traço, um quadrado ou um
  triângulo costuma ser apenas uma linha reta. Nenhum modelo acerta isso de forma confiável, e
  os 85,7% da faixa 0,2–0,4 refletem essa ambiguidade. A confiança exibida na UI deve ser lida
  nesse contexto.
- **Losangos.** Quadrados foram gerados só até ±30°. Um quadrado a 45° (losango) está fora da
  distribuição e pode ser confundido com triângulo.
- **Formas abertas e outras formas.** Existem só três classes e não há uma classe "outro":
  qualquer rabisco recebe um dos três rótulos. Formas abertas (um "U", uma espiral) e
  polígonos com mais lados também caem numa das três.
- **Sem informação temporal.** O MLP vê apenas a imagem final 28×28, não a ordem nem a
  velocidade dos pontos.
- **Escala de avaliação.** Os números vêm de um único seed (42). Não medimos variância entre
  seeds.
