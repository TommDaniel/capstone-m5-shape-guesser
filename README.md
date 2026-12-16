# Shape Guesser — adivinhe a forma antes de terminar o desenho

> Capstone M5 · Pós-graduação em Engenharia de IA · disciplina **Machine Learning do zero**

| Documento | Para quê |
|---|---|
| **[`RELATORIO.md`](RELATORIO.md)** | **Relatório técnico completo**: o raciocínio por trás de cada decisão (o quê, por quê, para quê), busca de hiperparâmetros, ablação, resultados, hardware e limitações |
| **[`ARCHITECTURE.html`](ARCHITECTURE.html)** | Livro-texto **interativo** (abra direto no navegador): demos da pinça, do pré-processamento, do softmax, do throttle e dos gráficos de treino |
| Este `README.md` | Porta de entrada: o que é, como rodar, como usar e um resumo de cada parte |

Você desenha no ar, fazendo **pinça com o polegar e o indicador** na frente da webcam, e o traço
aparece numa lousa branca ao lado. Enquanto o desenho ainda está pela metade, um classificador
**treinado do zero em Rust puro** (sem PyTorch, TensorFlow ou qualquer framework de ML) tenta
adivinhar se é um **círculo**, um **quadrado** ou um **triângulo** e mostra o palpite e as
probabilidades, atualizados ~8 vezes por segundo.

**Em números:** acurácia de **96,30%** no teste (desenhos de 20% a 100% completos), **100%** nas
formas completas, e o palpite fica certo e estável, em média, com **22% do traço** desenhado.

<p align="center">
  <img src="data/samples/strokes.svg" alt="Traços sintéticos do dataset por classe e fração desenhada (30/50/75/100%)" width="820">
</p>

---

## Sumário

1. [Critérios de aceitação](#critérios-de-aceitação)
2. [Como rodar](#como-rodar)
3. [Como usar](#como-usar)
4. [Fluxo webcam → lousa → preprocess → predict](#fluxo-webcam--lousa--preprocess--predict)
5. [Dataset](#dataset)
6. [Modelo e treino](#modelo-e-treino)
7. [Resultados](#resultados)
8. [Testes](#testes)
9. [Estrutura do repositório](#estrutura-do-repositório)
10. [Limitações](#limitações)
11. [Referências](#referências)

---

## Critérios de aceitação

| Critério (`PROMPT.md`) | Como foi atendido | Detalhes |
|---|---|---|
| **Dois canvas** (webcam \| lousa) | Página única: webcam espelhada com o esqueleto da mão à esquerda, lousa branca à direita | [Relatório §3](RELATORIO.md#3-arquitetura-do-sistema) · `resources/js/pages/ShapeGuesser.tsx` |
| **Desenho por mão** (pinça) | MediaPipe dá os 21 pontos da mão; uma regra nossa (distância entre os dedos ÷ tamanho da palma, com dois limiares) decide se a pinça está fechada | [Relatório §3.2](RELATORIO.md#32-componentes-um-a-um) · `resources/js/lib/pinch.ts` |
| **Palpite em tempo real** | Enquanto você desenha, o desenho parcial vai para o servidor a cada 120 ms; o palpite e as barras se atualizam ao vivo | [Relatório §3.2](RELATORIO.md#32-componentes-um-a-um) · `resources/js/hooks/usePrediction.ts` |
| **Modelo from-scratch** (sem framework de ML) | Rede neural (MLP 784-256-64-3) com álgebra, camadas, backpropagation, Adam e gerador de números aleatórios escritos à mão; o crate só depende de `serde`/`serde_json` (JSON) | [Relatório §5](RELATORIO.md#5-o-modelo-e-as-técnicas-de-treino) · `crates/shape-ml/` |
| **Três classes; chute com desenho incompleto** | 70% dos desenhos de treino são incompletos; medimos a acurácia por fração desenhada e o "palpite precoce" | [Relatório §4](RELATORIO.md#4-dataset) e [§9](RELATORIO.md#9-resultados) |
| **Limitações honestas** | Ambiguidade quadrado ↔ triângulo no começo, dados só sintéticos, sem classe "outro", validação com mão real pendente | [Relatório §12](RELATORIO.md#12-limitações-honestas) |
| **Treino reproduzível com métricas** | Todo o acaso vem de seeds; mesma seed ⇒ mesmo `model.json` byte a byte (testado automaticamente) | [Relatório §4.5](RELATORIO.md#45-seeds-checksums-e-reprodutibilidade) · `models/` |
| **Dataset (ou gerador) com train / validation / test** | Gerador sintético de traços; splits 12.000 / 2.000 / 2.000 | [Relatório §4](RELATORIO.md#4-dataset) · `data/manifest.json` |
| **Modelo + evidência de treino** | `model.json`, `metrics.json`, `training_log.csv`, gráficos, busca de hiperparâmetros, seeds e ablação | `models/` · [Relatório §6–9](RELATORIO.md#6-busca-de-hiperparâmetros) |
| **Documentação do fluxo** | [Seção abaixo](#fluxo-webcam--lousa--preprocess--predict), `ARCHITECTURE.html`, `docs/CONTRACTS.md` | — |

---

## Como rodar

**Requisitos:** Rust ≥ 1.99, Node.js 22.18+ (ou 24.11+) com npm, navegador com webcam (sem câmera, a
lousa funciona com mouse/toque) e **internet no primeiro uso da câmera** (o MediaPipe vem de CDN).

```bash
cp .env.example .env
cargo run -- key:generate      # gera APP_KEY no .env
npm ci
npm run build                  # compila o front (React/Tailwind) para public/build
cargo run -- serve             # http://127.0.0.1:8000
```

Abra **http://127.0.0.1:8000** e permita o acesso à câmera. O modelo treinado já vem em
`models/model.json`; não é preciso treinar para usar o app. Para desenvolvimento com recarga
automática, use `npm run dev` no lugar de `build` + `serve`.

**Para reproduzir o dataset e o treino** (≈ 0,2 s e ≈ 12 s num Ryzen 5 5600X); a mesma seed
reproduz `data/manifest.json` e `models/model.json` byte a byte:

```bash
cargo run -p shape-ml --release -- generate --seed 42 --out data/
cargo run -p shape-ml --release -- train    --data data/ --seed 42 --out models/
cargo run -p shape-ml --release -- evaluate --model models/model.json --data data/test.json
```

Os comandos da busca de hiperparâmetros (`tune`), das seeds (`seeds`) e da ablação (`ablate`) estão
em [`crates/shape-ml/README.md`](crates/shape-ml/README.md#como-reproduzir).

---

## Como usar

| Ação | Como |
|---|---|
| Desenhar com a mão | Junte **polegar e indicador** (pinça fechada) e mova a mão. Para "levantar a caneta", afaste os dedos |
| Desenhar sem câmera | Arraste com **mouse**, **dedo** ou **caneta** sobre a lousa |
| Limpar | **Mão aberta** (5 dedos esticados e afastados) por 1 s, tecla **C** ou **Esc**, ou o botão *Limpar lousa* |
| Desfazer o último traço | Tecla **Z** (ou Ctrl/⌘+Z), ou o botão *Desfazer* |
| Modo de teste sem câmera | `http://127.0.0.1:8000/?tracker=fake`: a mão é simulada por `window.__fakeHand` (usado nos testes automáticos) |

**Várias formas de uma vez:** desenhe formas separadas na lousa e cada uma ganha a própria etiqueta
("Círculo 97%"). O painel mostra a forma que você está desenhando agora e a lista "Formas na lousa".
Riscos pequenos e soltos (a pinça fechando sem querer) são ignorados. Por que isso foi necessário:
[Relatório §12.3](RELATORIO.md#123-teste-com-mão-real-diagnóstico-e-correções-16122026).

O retângulo tracejado na webcam é a **área ativa**: ele corresponde à lousa inteira, para você
alcançar as bordas sem levar a mão até a borda da câmera.

---

## Fluxo webcam → lousa → preprocess → predict

```mermaid
flowchart LR
    A[Webcam<br/>640×480] --> B[MediaPipe<br/>21 pontos da mão]
    B --> C[Pinça<br/>razão + histerese<br/>0,35 / 0,50]
    C --> D[Cursor<br/>espelho + área ativa<br/>filtro One Euro]
    D --> E[Lousa<br/>traços em 640×480]
    E -->|a cada 120 ms<br/>cancela o anterior| F[POST /api/predict]
    F --> G[Validação<br/>≤ 64 traços, ≤ 4096 pts]
    G --> H[preprocess::rasterize<br/>→ imagem 28×28]
    H --> I[MLP 784-256-64-3<br/>ReLU]
    I --> J[softmax<br/>3 probabilidades]
    J --> K[UI: palpite +<br/>confiança + barras]
```

O que acontece em cada passo, e **por quê**:

1. **Webcam → MediaPipe.** Um modelo pré-treinado do Google encontra os 21 pontos da mão em cada
   frame. Ele **só** localiza os dedos; não classifica nada. Detectar mãos do zero seria outro
   projeto, e o enunciado exige do zero o **classificador**.
2. **Pinça.** Distância polegar–indicador ÷ tamanho da palma: dividir pela palma faz a medida valer
   perto ou longe da câmera. Dois limiares (fecha < 0,35, abre > 0,50) evitam que o traço "pisque"
   quando os dedos tremem perto do limite, como um termostato.
3. **Cursor.** Ponto médio entre os dedos, espelhado (como uma selfie) e suavizado pelo **filtro One
   Euro**, que tira a tremedeira com a mão parada sem atrasar o traço com a mão rápida.
4. **Lousa.** Com a pinça fechada, o traço cresce; aberta, termina. Se a mão some por mais de 200 ms,
   o traço termina.
5. **Envio a cada 120 ms.** Um *throttle* limita os envios a ~8 por segundo (bastante para parecer
   contínuo), e cada envio cancela o anterior para que respostas atrasadas não "voltem no tempo".
6. **Servidor (Laravel for Rust).** Valida a entrada (`422` se inválida) e chama o modelo **no mesmo
   processo**, sem um serviço Python separado.
7. **Pré-processamento.** Enquadra o desenho, escala, centraliza e pinta numa imagem 28×28. É
   **a mesma função** usada para gerar os dados de treino, o que evita o erro clássico de o modelo
   ver dados preparados de um jeito no treino e de outro em produção (*training/serving skew*).
8. **MLP + softmax.** A rede devolve três probabilidades que somam 1, e a UI mostra o palpite, a
   confiança, as barras e as latências.

Explicação completa, com alternativas consideradas: [Relatório §3](RELATORIO.md#3-arquitetura-do-sistema).
Contratos da API: [`docs/CONTRACTS.md`](docs/CONTRACTS.md), [`docs/BACKEND.md`](docs/BACKEND.md) e
[`docs/FRONTEND.md`](docs/FRONTEND.md).

---

## Dataset

Não existe dataset público de "forma desenhada com a pinça, pela metade". Por isso escrevemos um
**gerador sintético de traços** (listas de pontos, como a lousa produz). Com traços, dá para cortar o
desenho em qualquer fração e passar pelo mesmo pré-processamento do servidor.

- **Desenhos incompletos:** 70% das amostras são cortadas entre 20% e 100% do traço. É isso que
  ensina o modelo a chutar cedo.
- **Mão trêmula:** ruído em cada ponto, oscilação lenta, espaçamento irregular, cantos arredondados
  ou passando do ponto, e traços quebrados em 15% das amostras (a pinça que abre sem querer).
- **Rotação até ±30°:** quadrados nunca passam disso, porque a 45° viram losangos.
- **Três conjuntos balanceados**, cada um com um papel: **treino** (12.000, o modelo aprende),
  **validação** (2.000, nós decidimos: quando parar, qual configuração usar) e **teste** (2.000, só
  medimos no fim, uma vez).
- **Reprodutível:** tudo deriva da seed 42. O `data/manifest.json` guarda seeds, parâmetros e o
  *checksum* (impressão digital) de cada arquivo; regenerar dá os mesmos bytes. Os 24 MB de dados
  não são versionados porque o gerador os recria em ~0,2 s. (Na revisão encontramos um manifest
  gravado por uma versão anterior do gerador; regeneramos dados, busca, treino e experimentos, e
  agora tudo confere byte a byte. Detalhes no [Relatório §4.5](RELATORIO.md#45-seeds-checksums-e-reprodutibilidade).)

Por que cada decisão: [Relatório §4](RELATORIO.md#4-dataset).

---

## Modelo e treino

**Rede:** `imagem 28×28 (784) → 256 neurônios → 64 neurônios → 3 saídas → softmax`, com ativação ReLU
e **217.603 parâmetros** (pesos aprendidos). Um MLP basta para entrada pequena e três classes, treina
em segundos e é simples de escrever e testar do zero.

| Técnica | Para que serve, em uma frase | O experimento mostrou |
|---|---|---|
| **Aumento de dados** (variações a cada época) | O modelo nunca vê o mesmo desenho duas vezes e não consegue decorá-lo | **Essencial:** sem ele, −1,3 p.p. no teste e palpite precoce de 21,5% → 26,2% |
| **Decaimento do learning rate** (×0,95 por época) | Passos grandes no início, pequenos no fim para "assentar" | Ajuda: −0,2 p.p. sem ele |
| **Adam** | Ajusta o tamanho do passo de cada peso automaticamente | Mesma acurácia do SGD, mas perda 8% menor e menos épocas |
| **Inicialização He** | Pesos iniciais na escala certa para ReLU | Neutro vs. Xavier (rede rasa) |
| **Dropout 0,2, weight decay, early stopping** | Regularização: frear o modelo para não decorar o treino | Neutros aqui: o aumento de dados já regulariza |
| **Backpropagation conferido por *gradient check*** | Prova numérica de que os gradientes escritos à mão estão certos | Testado em cada camada |
| **Seeds (PRNG PCG32 próprio)** | Mesma seed ⇒ mesmo resultado, byte a byte | Testado automaticamente |

**Como a configuração foi escolhida.** Em vez de escolher à mão, fizemos uma **busca aleatória** de
31 configurações (a manual antiga incluída), escolhendo pela **perda de validação**, nunca pelo teste.
A vencedora (camadas 256-64, lr 0,00196, lote 32, dropout 0,2, weight decay 8,18e-4) vence na
validação, também em 5 seeds novas (perda 0,0737 contra 0,0779). **No teste, porém, não há ganho
mensurável:** a config manual (que ficou em 4º de 31 na busca) fica 0,27 p.p. acima (96,62% contra
96,35% na média de 5 seeds), dentro do ruído de ±0,8 p.p. Não trocamos de config olhando o teste,
porque isso contaminaria a única medida honesta que temos ([Relatório §7.3](RELATORIO.md#73-interpretação)).

O treino final leva **12 s** na CPU (26 épocas; o early stopping parou na melhor época, a 20). Por que não usamos a GPU para treinar (e onde ela é
usada: no MediaPipe, no navegador): [Relatório §10.3](RELATORIO.md#103-por-que-treinamos-na-cpu-e-onde-a-gpu-entra).

Cartões detalhados de cada técnica: [Relatório §5](RELATORIO.md#5-o-modelo-e-as-técnicas-de-treino);
busca: [§6](RELATORIO.md#6-busca-de-hiperparâmetros); seeds: [§7](RELATORIO.md#7-robustez-com-várias-seeds);
ablação: [§8](RELATORIO.md#8-ablação-por-que-cada-técnica-está-aqui).

<p align="center">
  <img src="models/learning_curve.svg" alt="Curva de aprendizado: perda e acurácia de treino e validação por época" width="760">
</p>

---

## Resultados

Fonte: [`models/metrics.json`](models/metrics.json) (seed 42; teste com 2.000 desenhos, intervalo de
confiança de 95% ≈ ±0,8 p.p.).

| Métrica | Valor |
|---|---|
| Acurácia no teste (todas as frações desenhadas) | **96,30%** |
| Acurácia em formas completas | **100%** (613/613) |
| Acurácia com 20–40% / 40–60% / 60–80% / 80–100% do traço | 87,11% / 95,16% / 97,03% / 100% |
| Palpite correto e estável a partir de (média / mediana) | **22,2%** / 20% do traço |
| Treino / validação | 97,28% / 96,75% |
| Média em 5 seeds de treino | 96,35% ± 0,13 |
| Latência do modelo no servidor | ≈ 0,04 ms por palpite |

| real \ previsto | círculo | quadrado | triângulo |
|---|---|---|---|
| **círculo** | 666 | 1 | 0 |
| **quadrado** | 3 | 638 | 26 |
| **triângulo** | 1 | 43 | 622 |

Dos 74 erros, 69 são **quadrado ↔ triângulo** em desenhos muito parciais: o começo dos dois costuma
ser a mesma linha ou o mesmo "L". Explicação de cada métrica: [Relatório §9](RELATORIO.md#9-resultados).

---

## Testes

| Camada | Comando | Testes | Cobertura de linhas |
|---|---|---|---|
| Núcleo de ML | `cargo llvm-cov -p shape-ml --summary-only` | 94 | **99,07%** |
| Backend (HTTP) | `cargo llvm-cov --package shape-guesser --ignore-filename-regex 'crates/' --summary-only` | 30 | **95,61%** |
| Frontend | `npm run test:coverage` | 115 | **99,31%** |
| Ponta a ponta | `npm run test:e2e` (Playwright, Chromium, mão simulada) | 41 | — |

Medido em 16/12/2026 (rode `cargo llvm-cov clean --workspace` antes, para não misturar perfis
antigos). Também: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
`npm run types:check` e `npm run check`, todos no CI (`.github/workflows/ci.yml`). Por que cada tipo
de teste existe: [Relatório §11](RELATORIO.md#11-qualidade-e-testes).

---

## Estrutura do repositório

```
capstone5/
├── crates/shape-ml/          # ML do zero: matriz, camadas, Adam, gerador, pré-processamento,
│                             # treino, busca, ablação, CLI `shape-ml` (ver crates/shape-ml/README.md)
├── data/                     # manifest.json (seeds, parâmetros, checksums) e samples/*.svg
├── models/                   # model.json, metrics.json, training_log.csv, gráficos SVG
│   ├── tuning/               # busca de hiperparâmetros (trials.csv, summary.json, search.svg)
│   ├── seeds/                # robustez a seeds (+ hand_picked/ para comparação)
│   ├── ablation/             # ablação (seed 42 e multiseed/)
│   └── robustness.{json,svg} # teste de estresse v1 vs v2 (riscos soltos, várias formas)
├── src/                      # app Laravel for Rust (rotas, handlers, serviço Classifier)
├── tests/                    # testes HTTP do backend
├── resources/js/             # React: página, componentes, hooks, lib (pinça, One Euro, throttle…), tracking
├── e2e/                      # testes Playwright
├── docs/                     # CONTRACTS.md, BACKEND.md, FRONTEND.md
├── RELATORIO.md              # relatório técnico completo
├── ARCHITECTURE.html         # livro-texto interativo
└── PROMPT.md · PLAN.md · README.md
```

---

## Limitações

Resumo (lista completa e roteiro de teste manual em [Relatório §12](RELATORIO.md#12-limitações-honestas)):

- **A pinça foi validada com uma mão simulada** e com a câmera falsa do Chromium; o teste com uma mão
  real é o passo final de validação, a fazer pelo aluno.
- **Só dados sintéticos:** em uso real, espere acurácia menor que a do teste. O teste com mão real
  revelou riscos soltos e várias formas na lousa como causa dos erros; isso foi corrigido no
  pipeline, com evidência no teste de estresse `shape-ml robustness` ([Relatório §12.3](RELATORIO.md#123-teste-com-mão-real-diagnóstico-e-correções-16122026)).
- **Formas encostadas viram uma só** (o agrupamento usa uma folga de 15% do tamanho).
- **Quadrado ↔ triângulo** são ambíguos com 20–40% do traço.
- **Sem classe "outro":** qualquer rabisco recebe um dos três rótulos.
- **Losangos** (quadrado a 45°) estão fora da distribuição de treino.
- **MediaPipe precisa de internet** (CDN) no primeiro uso; **Laravel for Rust é beta**.
- **Teste com 2.000 desenhos:** diferenças menores que ±0,8 p.p. não são significativas; a busca de
  hiperparâmetros venceu na validação, mas não melhorou o teste.

---

## Referências

Géron, *Hands-On Machine Learning* (2022) · Huyen, *Designing Machine Learning Systems* (2022) ·
Stevens, Antiga & Viehmann, *Deep Learning with PyTorch* (2020, só como referência conceitual) ·
Kingma & Ba, Adam (2014) · Loshchilov & Hutter, AdamW (2019) · He et al., inicialização He (2015) ·
Srivastava et al., Dropout (2014) · Bergstra & Bengio, Random Search (2012) · Casiez et al., One Euro
Filter (2012). Lista completa no [Relatório §14](RELATORIO.md#14-referências).

---

Licença: MIT ([`LICENSE.md`](LICENSE.md), herdada do skeleton do Laravel for Rust).
