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
│   ├── dropout.rs       dropout invertido (máscara do PRNG com seed; identidade na inferência)
│   ├── adam.rs          Adam com correção de viés + weight decay desacoplado
│   ├── sgd.rs           SGD com momento (só para a ablação)
│   └── init.rs          inicialização He: N(0, 2/fan_in) (+ Xavier, só para a ablação)
├── data/
│   ├── geometry/        caminhos (comprimento de arco, truncamento) + generator.rs
│   ├── augment.rs       aumento de dados on-the-fly (por época)
│   └── dataset.rs       splits, manifest.json, prévias SVG
├── training/
│   ├── trainer.rs       mini-batches, Adam/SGD, dropout, decaimento do LR, early stopping
│   ├── experiments.rs   busca aleatória, robustez a seeds, ablação (std::thread)
│   ├── metrics.rs       confusão, P/R/F1, por completion, palpite precoce
│   ├── report.rs        learning_curve.svg / confusion_matrix.svg (SVG à mão)
│   └── robustness.rs    teste de robustez v1 × v2 (gerador "à mão" independente)
├── segment.rs           lousa com várias formas: agrupa traços, descarta riscos soltos
├── utils/               rng.rs (PCG32 + Box-Muller), time.rs (ISO-8601), checksum FNV-1a
├── cli.rs               parsing de argumentos (testável) + comandos generate/train/evaluate/tune/seeds/ablate/robustness
└── main.rs              binário `shape-ml` (só chama cli::main_with_args)
```

## Modelo

```
28×28 (784) ─► Dense 784→256 ─► ReLU ─► Dropout 0,2 ─► Dense 256→64 ─► ReLU ─► Dropout 0,2 ─► Dense 64→3 ─► softmax
```

O dropout só age no treino (na inferência é a identidade, veja [Dropout](#dropout)).

**Contagem de parâmetros** (pesos + biases):

| Camada | Conta | Parâmetros |
|---|---|---|
| Dense 784→256 | 784·256 + 256 | 200.960 |
| Dense 256→64 | 256·64 + 64 | 16.448 |
| Dense 64→3 | 64·3 + 3 | 195 |
| **Total** | | **217.603** |

A arquitetura (largura 256 na 1ª camada oculta) **foi escolhida pela busca de hiperparâmetros**,
não à mão. A versão anterior, feita à mão, era 784-128-64-3 (108.931 parâmetros). O MLP continua
pequeno: entrada 28×28 de traço fino, só três classes. Uma inferência leva bem menos de 1 ms, o
que permite palpites em tempo real a cada ~120 ms.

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
| **12k amostras + aumento** | **96,40%** | **85,7%** | **21,0%** |

(Experimento histórico, feito com a config manual 128-64 e com a versão anterior do dataset,
antes da busca. A ablação abaixo é a medida atual, com a config final e o dataset atual.)

## Treino

Config final = **melhor trial da busca aleatória** (trial 17, ver abaixo):

| Hiperparâmetro | Valor | Origem |
|---|---|---|
| Camadas ocultas | 256, 64 | busca |
| Inicialização | He normal (biases = 0) | fixo (ver ablação) |
| Perda | softmax + entropia cruzada (gradiente combinado, estável) | fixo |
| Otimizador | Adam (β1 0,9, β2 0,999, ε 1e-8) | fixo (ver ablação) |
| Learning rate | 0,00196, multiplicado por 0,95 a cada época | busca |
| Weight decay | 0,000818, desacoplado (AdamW), sem decay nos biases | busca |
| Dropout | 0,2 depois de cada ReLU oculta | busca |
| Batch | 32, embaralhado a cada época (PRNG com seed) | busca |
| Épocas | até 40, early stopping (paciência 6) pela perda de validação; restaura o melhor checkpoint | fixo |
| Aumento de dados | on-the-fly (ver acima) | fixo (ver ablação) |
| Precisão | f32, single-thread por treino (determinístico) | — |

O treino leva **~12 s** em release (26 épocas, ~0,47 s cada; early stopping com melhor época 20). Rodar de novo com a mesma seed gera
`model.json` e `training_log.csv` **idênticos byte a byte**, inclusive com dropout, porque a
máscara vem de um PRNG com seed própria. O teste `tests/determinism.rs` prova isso numa
configuração minúscula.

As métricas de treino exibidas por época são medidas nos dados **aumentados e com dropout**, por
isso ficam abaixo das de validação. O `train_accuracy` do `metrics.json` (97,28%) é medido nos
dados originais, sem dropout.

O `metrics.json` grava a config completa (`config`) e uma referência à busca (`tuning`: trial
escolhido, critério e `config_matches_best: true`). Os campos antigos (`test_accuracy`,
`by_completion`, `early_guess`, `architecture`, `parameters`, `hyperparameters` etc.) seguem com os
mesmos nomes e formatos.

## Dropout

Implementado em `core/dropout.rs` como **dropout invertido** (Srivastava et al., 2014):

- **No treino**, cada ativação oculta (depois da ReLU) é zerada com probabilidade `p` e as que
  sobram são multiplicadas por `1/(1−p)`. O valor esperado não muda: `E[m·x/(1−p)] = x`.
- **Na inferência**, a camada é a identidade. Por isso nada novo vai para o `model.json`, e
  arquivos antigos (sem dropout) continuam carregando sem mudança.
- **Backward**: `dX = dY ⊙ máscara`. O gradiente só passa pelas unidades mantidas.
- A máscara vem de um PRNG com seed (fluxo próprio, `derive_seed(seed, 13)`). Com `p = 0` o
  PRNG nem é consultado, e o treino fica idêntico bit a bit ao de antes de existir dropout.

Testes: inferência = identidade; a fração zerada ≈ `p` e os mantidos valem exatamente `1/(1−p)`;
checagem numérica do gradiente (diferenças finitas) do modelo inteiro com **máscara fixa**,
conferindo que unidades descartadas recebem gradiente zero.

A intuição: o dropout impede que neurônios dependam sempre dos mesmos vizinhos (co-adaptação). É
como treinar um ensemble de sub-redes que compartilham pesos.

## Busca de hiperparâmetros

`shape-ml tune` faz **busca aleatória** (random search).

**Por que aleatória e não em grade** (Bergstra & Bengio, 2012, *Random Search for Hyper-Parameter
Optimization*, JMLR 13). Com o mesmo orçamento de N treinos, uma grade testa poucos valores
distintos de cada hiperparâmetro: uma grade 3×3×3 gasta 27 treinos e vê só 3 learning rates. A
busca aleatória vê **N valores distintos** de cada um. Como, em geral, só 1 ou 2 hiperparâmetros
importam de verdade, a busca aleatória explora muito melhor as dimensões que importam e não
desperdiça treinos variando as que não importam. Ela também aceita distribuições contínuas
(log-uniforme), o que uma grade não faz.

**Espaço de busca:**

| Hiperparâmetro | Distribuição |
|---|---|
| learning rate | log-uniforme em [3e-4, 3e-3] (3 algarismos significativos) |
| camadas ocultas | escolha em {[64,32], [128,64], [256,128], [128], [256,64]} |
| weight decay | 0 com prob. 0,2; senão log-uniforme em [1e-5, 1e-3] |
| dropout | escolha em {0, 0,1, 0,2, 0,3} |
| batch | escolha em {32, 64, 128} |
| decaimento do LR por época | escolha em {0,9, 0,95, 1,0} |
| fixos | até 40 épocas, paciência 6, Adam, He, aumento de dados ligado, seed de treino 42 |

**Método:**

- **30 trials sorteados + trial 0** = a config feita à mão, como referência, nas mesmas
  condições. As 31 configs são sorteadas de um único PRNG (seed 42) **antes** de qualquer thread
  começar, e cada trial usa a mesma seed de treino. Assim as diferenças vêm só dos
  hiperparâmetros, e o resultado de cada trial independe da ordem das threads (há um teste que
  roda os mesmos trials com 1 e com 3 threads e compara).
- Rodam em paralelo com `std::thread::scope` (uma fila com contador atômico; cada trial é
  single-thread). Os 31 treinos levaram **54 s** de relógio num Ryzen 5 5600X (6 núcleos / 12 threads),
  com 12 threads; a soma dos tempos dos trials é ≈ 552 s. Por isso não foi
  preciso encurtar as épocas: a busca usa o mesmo orçamento do treino final (40 épocas, paciência 6).
- **Pontuação só na validação.** O `tune` nem carrega o `test.json`. Se a config fosse escolhida
  pelo teste, o teste viraria parte do ajuste e a acurácia reportada ficaria otimista. O teste
  fica intocado até o fim para continuar sendo uma estimativa **sem viés**.
- **Critério de seleção: menor perda de validação** (do checkpoint restaurado). Com 2.000
  amostras de validação, a acurácia anda em degraus de 0,05 p.p. e vários trials empatam. A perda
  é contínua, mais estável e é o mesmo critério do early stopping. O `summary.json` também traz
  o melhor por acurácia (trial 26), para transparência.

**Top 5 (por perda de validação)**, de `models/tuning/summary.json`:

| # | Trial | Ocultas | LR | Weight decay | Dropout | Batch | Decaim. | Épocas (melhor) | Val loss | Val acc | Val 0,2–0,4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **17** | 256-64 | 0,00196 | 8,18e-4 | 0,2 | 32 | 0,95 | 26 (20) | **0,0719** | 96,75% | 86,75% |
| 2 | 21 | 256-128 | 0,00104 | 7,68e-4 | 0,2 | 32 | 0,95 | 38 (32) | 0,0731 | 96,75% | 87,38% |
| 3 | 11 | 256-64 | 0,00125 | 6,51e-4 | 0,3 | 32 | 0,95 | 28 (22) | 0,0744 | 96,90% | 87,38% |
| 4 | 0 (manual) | 128-64 | 0,001 | 1e-4 | 0 | 64 | 0,95 | 28 (22) | 0,0749 | 96,70% | 86,75% |
| 5 | 19 | 256-64 | 0,000393 | 3,65e-5 | 0 | 64 | 1,0 | 37 (31) | 0,0754 | 96,55% | 86,75% |

![busca](../../models/tuning/search.svg)

O que a busca mostrou:

- **Largura importa.** Todos os 4 trials sorteados do top 5 têm 256 unidades na 1ª camada oculta.
- **Batch 32, dropout 0,2–0,3 e weight decay ~7e-4** aparecem juntos nos 3 primeiros.
- O **learning rate** não tem um ótimo nítido entre 3e-4 e 3e-3 (painel B do gráfico): o Adam é
  robusto a ele nessa faixa.
- As diferenças entre os trials são **pequenas**, da mesma ordem que o ruído entre seeds (ver
  abaixo). A própria config manual ficou em **4º de 31**: ela já era uma boa escolha.

**Config escolhida vs. a feita à mão** (seed 42, mesmo dataset):

| | Manual (128-64, lr 1e-3, wd 1e-4, sem dropout, batch 64) | Busca (trial 17) |
|---|---|---|
| Parâmetros | 108.931 | 217.603 |
| Val loss | 0,0749 | **0,0719** (−4%) |
| Val acc | 96,70% | **96,75%** |
| Teste acc | **96,60%** | 96,30% |
| Teste 0,2–0,4 | 86,27% | **87,11%** |
| Palpite precoce (média) | **21,2%** | 22,2% |
| Épocas (melhor) | 28 (22) | 26 (20) |

**Sendo honesto.** Pela regra definida antes da busca (escolher pela validação), a config da busca
vence, e isso se confirma em 5 seeds novas que a busca não usou: perda de validação 0,0737 contra
0,0779 e acurácia de validação 96,84% contra 96,59%. Por isso ela foi mantida como padrão. **No
teste, porém, a config manual é um pouco melhor**: 96,60% contra 96,30% na seed 42 e 96,62% ±
0,20 contra 96,35% ± 0,13 nas 5 seeds (−0,27 p.p., ≈ 5 amostras em 2.000).

Esse descompasso entre validação e teste é menor que o erro amostral de cada conjunto de 2.000
amostras (≈ ±0,8 p.p.); o desvio entre seeds não captura esse erro. Ele também é coerente com um
leve **sobreajuste à validação**, porque a validação é usada duas vezes: no early stopping e na
escolha entre 31 configs. A conclusão defensável é que a busca **não trouxe ganho mensurável no
teste**: as duas configs são equivalentes dentro do ruído. Não trocamos a config com base no teste,
porque isso seria exatamente o vazamento que o protocolo evita.

## Robustez a seeds

`shape-ml seeds` treina a config final com 5 seeds de treino diferentes. A seed muda a
inicialização, o embaralhamento, o aumento de dados e o dropout; os dados ficam os mesmos.
Resultado: média ± desvio-padrão amostral (n − 1), em `models/seeds/`:

| Config | Teste acc | Teste 0,2–0,4 | Teste 0,4–0,6 | Teste 0,6–0,8 | Palpite precoce | Val acc | Val loss | Épocas |
|---|---|---|---|---|---|---|---|---|
| **Final (busca)** | 96,35% ± 0,13 | 86,78% ± 0,64 | 95,22% ± 0,35 | 97,63% ± 0,56 | 21,4% ± 0,4 | **96,84% ± 0,14** | **0,0737 ± 0,0033** | 30 ± 7 |
| Manual (comparação) | **96,62% ± 0,20** | 86,89% ± 1,24 | 95,97% ± 0,38 | 98,28% ± 0,57 | 21,6% ± 0,5 | 96,59% ± 0,21 | 0,0779 ± 0,0032 | 28 ± 9 |

(seeds 1, 2, 3, 4, 5; a faixa 0,8–1,0 é 100% em todas as execuções; a comparação manual está em
`models/seeds/hand_picked/`.)

Leitura:

- A acurácia de teste varia **±0,1 a 0,2 p.p.** só por trocar a seed. Diferenças menores que isso
  entre configs, inclusive na ablação, **não são significativas**.
- A config da busca é **melhor na validação** e um pouco **mais estável** (desvio de 0,13 contra
  0,20 no teste, e metade na faixa 0,2–0,4). No teste ela fica 0,27 p.p. abaixo da manual (ver a
  discussão acima).
- O modelo publicado (seed 42, 96,30%) está dentro da faixa esperada para essa config.

## Ablação

`shape-ml ablate` treina a config final **removendo uma técnica de cada vez**, com os mesmos dados.
No SGD usamos lr 0,01 com momento 0,9, o valor clássico, sem ajuste fino. "Sem early stopping"
treina as 40 épocas e usa os pesos finais. O teste aparece só para reportar; nenhuma decisão é
tomada com ele.

**Seed 42** (`models/ablation/results.csv`, 22 s):

| Variante | Épocas | Val loss | Val acc | Val 0,2–0,4 | Teste acc | Teste 0,2–0,4 | Palpite precoce |
|---|---|---|---|---|---|---|---|
| **final** | 26 | 0,0718 | 96,75% | 86,75% | 96,30% | 87,11% | 22,2% |
| sem aumento de dados | 14 | 0,1145 | 95,60% | 82,65% | 95,05% | 82,91% | 26,3% |
| sem dropout | 27 | 0,0697 | 96,75% | 86,75% | 96,60% | 87,39% | 21,4% |
| sem weight decay | 35 | 0,0708 | 96,80% | 87,38% | 96,35% | 86,83% | 20,7% |
| sem decaimento do LR | 18 | 0,0864 | 96,25% | 85,80% | 96,45% | 87,11% | 22,2% |
| sem early stopping | 40 | 0,0712 | 97,15% | 88,64% | 96,60% | 86,55% | 20,6% |
| SGD + momento (no lugar do Adam) | 40 | 0,0733 | 96,95% | 88,01% | 96,60% | 87,11% | 21,4% |
| Xavier (no lugar de He) | 28 | 0,0718 | 96,85% | 87,38% | 96,50% | 87,39% | 20,6% |

Numa seed só, as diferenças de ±0,3 p.p. não dizem nada: "sem dropout", por exemplo, tem a menor
perda de validação aqui (0,0697), mas na média de 5 seeds fica acima da final (0,0733 contra 0,0723). Por isso a tabela que vale é a seguinte.

**Média de 5 seeds** (42, 1, 2, 3, 4; `models/ablation/multiseed/results.csv`):

| Variante | Épocas | Val loss | Val acc | Val 0,2–0,4 | Teste acc | Teste 0,2–0,4 | Palpite precoce | Δ val acc | Δ teste acc |
|---|---|---|---|---|---|---|---|---|---|
| **final** | 30 | 0,0723 | 96,84% ± 0,13 | 87,0% | 96,35% ± 0,12 | 86,8% | 21,5% | — | — |
| sem aumento de dados | 13 | 0,1149 | 95,43% ± 0,45 | 82,2% | 95,01% ± 0,36 | 82,0% | 26,2% | **−1,41** | **−1,34** |
| sem decaimento do LR | 25 | 0,0802 | 96,60% ± 0,30 | 86,3% | 96,12% ± 0,22 | 85,5% | 22,2% | −0,24 | −0,23 |
| SGD + momento (no lugar do Adam) | 38 | 0,0779 | 96,84% ± 0,14 | 87,3% | 96,51% ± 0,13 | 86,8% | 21,6% | 0,00 | +0,16 |
| sem dropout | 30 | 0,0733 | 96,74% ± 0,16 | 87,1% | 96,60% ± 0,26 | 87,1% | 21,1% | −0,10 | +0,25 |
| sem weight decay | 31 | 0,0743 | 96,81% ± 0,22 | 87,0% | 96,43% ± 0,38 | 86,8% | 21,2% | −0,03 | +0,08 |
| Xavier (no lugar de He) | 33 | 0,0720 | 96,94% ± 0,17 | 87,6% | 96,48% ± 0,07 | 86,7% | 20,8% | +0,10 | +0,13 |
| sem early stopping | 40 | 0,0710 | 96,95% ± 0,23 | 87,9% | 96,63% ± 0,28 | 87,4% | 20,7% | +0,11 | +0,28 |

(Δ em pontos percentuais vs. a final. Os 40 treinos levaram 95 s com 12 threads num Ryzen 5 5600X.
As linhas da seed 42 dentro dessa execução são **idênticas** às da tabela de seed única, o que
confirma que o paralelismo não afeta o resultado.)

**Por que cada técnica está (ou não precisava estar) lá:**

- **Aumento de dados: essencial.** É de longe a maior contribuição: −1,4 p.p. de acurácia, perda
  de validação 59% maior, −4,8 p.p. na faixa difícil 0,2–0,4 e palpite precoce ~5 p.p. mais
  tardio. Sem ele o modelo decora o treino em ~7 épocas e o early stopping para cedo (13 épocas).
- **Decaimento do LR: ajuda.** Com LR constante, a perda de validação piora 11% e a acurácia cai
  ~0,2 p.p. Passos menores no fim deixam o modelo assentar num mínimo melhor.
- **Adam vs. SGD com momento:** a acurácia empata (o SGD fica até 0,16 p.p. acima no teste), mas
  o SGD tem perda de validação 8% maior e precisa de mais épocas (38 contra 30). Ou seja, o Adam
  converge mais rápido e dá probabilidades mais bem calibradas, mas, com o lr clássico, o SGD com
  momento chega à mesma acurácia nesse problema.
- **He vs. Xavier: neutro.** Com só 2 camadas ocultas, o encolhimento das ativações que o Xavier
  causa com ReLU é pequeno. O efeito do He cresceria numa rede mais profunda.
- **Dropout, weight decay e early stopping: neutros aqui (dentro do ruído).** Tirá-los muda a
  acurácia em menos de um ou dois desvios-padrão. Sem dropout ou sem weight decay a perda de
  validação piora um pouco (+1% e +3%), mas o teste até melhora alguns décimos. Leitura honesta: o
  **aumento de dados já faz a regularização** de que esse problema precisa. A busca escolheu
  dropout 0,2 e weight decay 8e-4 pela perda de validação, mas a ablação multi-seed não mostra
  ganho de acurácia vindo deles. Mantivemos a config da busca porque esse foi o protocolo definido
  antes (critério: validação); removê-los seria igualmente defensável. O early stopping não
  melhora a acurácia (treinar as 40 épocas fica +0,1 a +0,3 p.p.), mas economiza ~25% das épocas
  e protege contra sobreajuste se algo mudar.

## Robustez: várias formas e riscos soltos (`segment`)

O modelo foi treinado com **uma** forma por imagem. Na webcam, a lousa pode ter um risco solto
(a pinça fechou sem querer) ou várias formas. Como o `rasterize` encaixa **tudo** na grade 28×28,
um risco longe encolhe a forma num canto, e três formas viram um desenho que o modelo nunca viu.
A correção é no pipeline, sem retreinar: `segment::classify_board` agrupa os traços por
proximidade das bboxes (union-find, folga de 15% do lado maior), descarta grupos pequenos
(< 20% do maior grupo ou < 3 pontos) que não sejam o atual e classifica cada grupo sozinho.

`shape-ml robustness --model models/model.json --out models/robustness.json` mede isso com um
gerador "à mão" **independente** do de treino (seed 7, 100 desenhos por classe e cenário) e grava
`models/robustness.json` e `models/robustness.svg`:

| Cenário | v1 `classify` | v2 `classify_board` |
|---|---|---|
| limpo, poucos pontos, câmera 16:9, overshoot, 50% desenhado | 100% | 100% |
| traço quebrado em 4 | 100% | 99,7% |
| tremor 6 px | 98,3% | 98,3% |
| ganchos | 99,7% | 99,7% |
| risco solto | 41,0% | 100% |
| três formas na lousa (formas rotuladas certo) | 33,3% | 100% |
| três formas na lousa (forma atual) | 45,0% | 100% |

Nos cenários de uma forma só a v2 é praticamente idêntica à v1 (mesmo `classify`). A folga de
agrupamento é um compromisso: com 2 × 15% (as duas caixas expandidas) riscos soltos próximos
grudavam na forma (risco solto 90%); com 15% de distância máxima entre as caixas o risco solto vai
a 100% e o custo é 1 traço quebrado em 300 virar um grupo à parte (99,7%).

## Como reproduzir

Na raiz do repositório (tempos num Ryzen 5 5600X, 6 núcleos / 12 threads, release):

```bash
cargo run -p shape-ml --release -- generate --seed 42 --out data/
# 1) busca aleatória (≈55 s): 30 trials + config manual, pontuada só na validação
cargo run -p shape-ml --release -- tune     --data data/ --trials 30 --seed 42 --out models/tuning/
# 2) treino final com a melhor config (já é o padrão do `train`; ≈12 s)
cargo run -p shape-ml --release -- train    --data data/ --seed 42 --out models/
cargo run -p shape-ml --release -- evaluate --model models/model.json --data data/test.json
# 3) robustez a seeds (≈20 s) — e a config manual para comparação (≈12 s)
cargo run -p shape-ml --release -- seeds    --data data/ --seeds 1,2,3,4,5 --out models/seeds/
cargo run -p shape-ml --release -- seeds    --data data/ --seeds 1,2,3,4,5 --out models/seeds/hand_picked/ \
    --hidden 128,64 --lr 0.001 --weight-decay 0.0001 --dropout 0 --batch-size 64
# 4) ablação: seed 42 (≈22 s) e 5 seeds (≈95 s)
cargo run -p shape-ml --release -- ablate   --data data/ --seed 42 --out models/ablation/
cargo run -p shape-ml --release -- ablate   --data data/ --seeds 42,1,2,3,4 --out models/ablation/multiseed/
# 5) robustez v1 × v2 (sem treino; ≈1 s)
cargo run -p shape-ml --release -- robustness --model models/model.json --out models/robustness.json
```

O `train` explícito equivalente ao padrão (é o que o `tune` imprime como "Reproduzir"):

```bash
cargo run -p shape-ml --release -- train --data data/ --seed 42 --out models/ --hidden 256,64 \
    --lr 0.00196 --lr-decay 0.95 --weight-decay 0.000818 --dropout 0.2 --batch-size 32 --epochs 40 --patience 6
```

Flags:

- `generate`: `--train-size`, `--val-size`, `--test-size`
- flags de treino (aceitas por `train`, `tune`, `seeds`, `ablate`): `--epochs`, `--batch-size`,
  `--lr`, `--lr-decay`, `--weight-decay`, `--dropout`, `--patience`, `--hidden 256,64`,
  `--augment on|off`, `--early-stopping on|off`, `--train-size`
- `train`: `--tuning arquivo.json` (padrão: `<out>/tuning/summary.json`, se existir)
- `tune`: `--trials`, `--seed`, `--threads` (base = config manual + flags de treino)
- `seeds`: `--seeds 1,2,3`, `--threads` (base = config final + flags)
- `ablate`: `--seed` ou `--seeds`, `--threads`
- `evaluate`: `--out arquivo.json`
- `robustness`: `--model`, `--out arquivo.json` (o `.svg` vai ao lado), `--seed` (7), `--samples` (100)

Artefatos:

- `train` grava em `models/`: `model.json`, `metrics.json`, `training_log.csv`,
  `learning_curve.svg`, `confusion_matrix.svg`;
- `tune` grava em `models/tuning/`: `trials.csv` (um trial por linha, com todos os
  hiperparâmetros, épocas, melhor val loss, val acc, val acc 0,2–0,4, segundos e parâmetros),
  `summary.json` (melhor config, ranking completo, espaço de busca, seed, tempo total) e
  `search.svg`;
- `seeds` grava `seeds.csv` e `summary.json`;
- `ablate` grava `results.csv` e `summary.json` (com várias seeds, também `runs.csv`).

Para checar qualidade e cobertura:

```bash
cargo test -p shape-ml                                  # ~8 s em debug (configs minúsculas)
cargo clippy -p shape-ml --all-targets -- -D warnings
cargo llvm-cov -p shape-ml --summary-only               # ~99% de linhas
```

## Resultados (seed 42, teste com 2.000 amostras)

| Métrica | Valor |
|---|---|
| Acurácia no teste (todas as completions) | **96,30%** (loss 0,0952) |
| Média em 5 seeds (mesma config) | 96,35% ± 0,13 |
| Acurácia em formas completas | **100,0%** (613/613) |
| Treino / validação | 97,28% / 96,75% |

| Completion | Acurácia | n |
|---|---|---|
| 0,2–0,4 | 87,11% | 357 |
| 0,4–0,6 | 95,16% | 372 |
| 0,6–0,8 | 97,03% | 337 |
| 0,8–1,0 | 100,0% | 934 |

| Classe | Precisão | Recall | F1 |
|---|---|---|---|
| circle | 0,994 | 0,999 | 0,996 |
| square | 0,936 | 0,957 | 0,946 |
| triangle | 0,960 | 0,934 | 0,947 |

Matriz de confusão (linhas = real, colunas = previsto; circle, square, triangle):
`[[666, 1, 0], [3, 638, 26], [1, 43, 622]]`.

**Palpite precoce.** Cada forma completa do teste é "redesenhada" em passos de 5%, e o modelo
faz uma predição a cada passo, como a UI faz. Medimos a menor fração a partir da qual o palpite
fica correto **e não muda mais**:

- média de **22,2%** do traço (mediana 20%);
- por classe: círculo 16%, triângulo 22%, quadrado 28%;
- 0 de 613 formas sem palpite estável.

Acurácia ao longo do desenho: 68% com 20% do traço, 87% com 30%, 96% com 50% e 100% com 90%.

Quase todos os erros são quadrado ↔ triângulo em desenhos muito parciais: o início de um
quadrado e o de um triângulo são, ambos, um "L" ou uma linha reta.

## Limitações (honestas)

- **Só dados sintéticos.** O gerador tenta imitar a pinça na webcam, mas não foi calibrado com
  desenhos reais. A acurácia em uso real deve ser menor que a do teste sintético.
- **Desenhos muito parciais são ambíguos por natureza.** Com 20–30% do traço, um quadrado ou um
  triângulo costuma ser apenas uma linha reta. Nenhum modelo acerta isso de forma confiável, e
  os ~87% da faixa 0,2–0,4 refletem essa ambiguidade. A confiança exibida na UI deve ser lida
  nesse contexto.
- **Losangos.** Quadrados foram gerados só até ±30°. Um quadrado a 45° (losango) está fora da
  distribuição e pode ser confundido com triângulo.
- **Formas abertas e outras formas.** Existem só três classes e não há uma classe "outro":
  qualquer rabisco recebe um dos três rótulos. Formas abertas (um "U", uma espiral) e
  polígonos com mais lados também caem numa das três.
- **Sem informação temporal.** O MLP vê apenas a imagem final 28×28, não a ordem nem a
  velocidade dos pontos.
- **Variância.** A variância entre seeds de treino foi medida (5 seeds, ±0,13 p.p. no teste),
  mas os **dados** são sempre os mesmos (seed de dados 42) e o teste tem 2.000 amostras: o
  intervalo de confiança binomial de 95% para ~96,3% é de cerca de ±0,8 p.p. Diferenças de
  poucos décimos entre configs não são significativas.
- **Busca sem ganho mensurável no teste.** Foram 30 trials num espaço pequeno, com uma única seed
  de treino por trial. O vencedor foi confirmado em 5 seeds novas na validação, mas no teste ficou
  0,27 p.p. abaixo da config manual (dentro do ruído; possível leve sobreajuste à validação, que
  serve tanto ao early stopping quanto à seleção). Uma validação maior, ou validação cruzada,
  reduziria esse risco.
- **Ablação de uma técnica por vez.** Ela não mede interações (ex.: dropout **e** weight
  decay juntos). O SGD usou um lr padrão, sem ajuste próprio.
