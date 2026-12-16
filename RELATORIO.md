# Relatório técnico — Shape Guesser

> Capstone M5 · Pós-graduação em Engenharia de IA · disciplina **Machine Learning do zero**
>
> Este relatório conta a história do projeto e, principalmente, o **raciocínio**: para cada peça,
> o que ela é, **por que** foi escolhida, **para que** serve e quais alternativas consideramos.
> O [`README.md`](README.md) é a porta de entrada (como rodar e usar); o
> [`ARCHITECTURE.html`](ARCHITECTURE.html) é a versão interativa (abra no navegador). Todos os
> números deste relatório vêm dos arquivos do repositório (`models/`, `data/manifest.json`) ou de
> medições feitas na máquina descrita na [seção 10](#10-hardware-e-desempenho).

## Sumário

1. [Resumo](#1-resumo)
2. [O problema e como pensamos nele](#2-o-problema-e-como-pensamos-nele)
3. [Arquitetura do sistema](#3-arquitetura-do-sistema)
4. [Dataset](#4-dataset)
5. [O modelo e as técnicas de treino](#5-o-modelo-e-as-técnicas-de-treino)
6. [Busca de hiperparâmetros](#6-busca-de-hiperparâmetros)
7. [Robustez com várias seeds](#7-robustez-com-várias-seeds)
8. [Ablação: por que cada técnica está aqui](#8-ablação-por-que-cada-técnica-está-aqui)
9. [Resultados](#9-resultados)
10. [Hardware e desempenho](#10-hardware-e-desempenho)
11. [Qualidade e testes](#11-qualidade-e-testes)
12. [Limitações honestas](#12-limitações-honestas) (inclui **12.3 Teste com mão real: diagnóstico e correções**)
13. [Próximos passos](#13-próximos-passos)
14. [Referências](#14-referências)

---

## 1. Resumo

**O problema.** A pessoa desenha no ar, fazendo uma **pinça** com o polegar e o indicador na frente
da webcam, e o traço aparece numa lousa branca. Enquanto o desenho **ainda está pela metade**, um
classificador treinado do zero precisa adivinhar se é um **círculo**, um **quadrado** ou um
**triângulo** e mostrar o palpite com as probabilidades, continuamente.

**A solução, em uma frase por peça.**

| Peça | O que fizemos | Por quê |
|---|---|---|
| Rastreamento da mão | MediaPipe HandLandmarker no navegador devolve 21 pontos da mão | É um detector pré-treinado de pontos; o enunciado exige do zero só o **classificador** |
| Pinça | Regra geométrica nossa: distância polegar–indicador dividida pelo tamanho da palma, com dois limiares | Funciona perto ou longe da câmera e não "pisca" |
| Lousa | Traços como listas de pontos `{x, y}` | É o formato que permite simular desenhos incompletos |
| Pré-processamento | Rust: traços → imagem 28×28, **o mesmo código** no treino e no servidor | Evita que o modelo veja dados diferentes em produção |
| Modelo | MLP 784-256-64-3, **217.603 parâmetros**, escrito do zero em Rust puro | Pequeno, rápido (≈ 0,04 ms por palpite) e fácil de explicar e testar |
| Dados | Gerador sintético de **traços**, 70% deles incompletos | Não existe dataset público de "forma desenhada pela metade com a pinça" |
| Treino | Adam, decaimento do LR, aumento de dados, dropout, weight decay, early stopping | Cada técnica foi testada numa **ablação** (seção 8) |
| Escolha da config | **Busca aleatória** de 31 configurações, escolhida pela validação | Tirar a escolha do "achismo" sem contaminar o teste |

**Resultados principais** (conjunto de teste com 2.000 desenhos sintéticos, nunca usado para decidir nada):

| Métrica | Valor |
|---|---|
| Acurácia no teste (desenhos de 20% a 100% completos) | **96,30%** (±0,8 p.p. de intervalo de confiança de 95%) |
| Acurácia em formas completas | **100%** (613 de 613) |
| Acurácia com só 20–40% do traço | 87,11% |
| Palpite precoce: o palpite fica correto e não muda mais a partir de… | **22,2% do traço** em média (mediana 20%) |
| Média em 5 seeds de treino diferentes | 96,35% ± 0,13 |
| Latência do modelo no servidor | ≈ 0,04 ms por palpite |
| Treino completo (26 épocas, parado pelo early stopping; CPU, 1 thread) | 12,3 s |

**O que aprendemos de mais interessante.** O **aumento de dados** é a técnica que mais importa
(tirá-lo custa 1,3–1,4 p.p. de acurácia e atrasa o palpite precoce de 21,5% para 26,2% do traço).
Dropout, weight decay e early stopping, nesse problema, ficaram **dentro do ruído**: o aumento de
dados já regulariza o suficiente. A busca de hiperparâmetros venceu pelo critério combinado antes
(a perda de validação), mas **não trouxe ganho mensurável no teste**: a configuração feita à mão
ficou 0,27 p.p. acima no teste, dentro do ruído. Dizemos isso com todas as letras e explicamos por
que, mesmo assim, não trocamos de configuração olhando o teste (seção 7.3).

**Critérios de aceitação** (`PROMPT.md`):

| Critério | Atendido? | Onde está a evidência |
|---|---|---|
| Dois canvas + desenho por mão + palpite em tempo real | Sim | [Seção 3](#3-arquitetura-do-sistema); E2E em `e2e/hand-drawing.spec.ts` |
| Modelo from-scratch (sem framework de ML no núcleo) | Sim | [Seção 5](#5-o-modelo-e-as-técnicas-de-treino); `crates/shape-ml/Cargo.toml` só tem `serde` e `serde_json` |
| Três classes; chute com desenho incompleto (ou limitações honestas) | Sim, e as limitações estão documentadas | [Seções 4](#4-dataset), [9](#9-resultados) e [12](#12-limitações-honestas) |
| Treino reproduzível com métricas | Sim | [Seções 4.5](#45-seeds-checksums-e-reprodutibilidade) e [9](#9-resultados); `models/` |
| Entregas: app + README, modelo + evidência, dataset (ou gerador) com train/val/test, fluxo documentado | Sim | `README.md`, `models/`, `crates/shape-ml/src/data/`, [seção 3](#3-arquitetura-do-sistema) |

> **A validação final é sua.** O desenho por pinça foi testado com uma **mão simulada** (um
> rastreador falso que injeta pontos no formato do MediaPipe) e com a câmera falsa do Chromium.
> Falta o teste com uma mão de verdade na frente de uma webcam de verdade. Deixamos um roteiro para
> isso na [seção 12.1](#121-validação-com-mão-real-a-fazer-pelo-aluno).

---

## 2. O problema e como pensamos nele

### 2.1 "Adivinhar antes de terminar" muda tudo

Classificar um círculo **completo** é fácil. O enunciado pede outra coisa: o palpite deve aparecer
**enquanto** a pessoa desenha. Isso significa que, na maior parte do tempo, o modelo vai ver
**desenhos incompletos**: um arco, uma linha reta, um "L".

Daí vieram três consequências que guiaram o projeto inteiro:

1. **O modelo precisa ser treinado com desenhos incompletos.** Um modelo treinado só com formas
   completas nunca viu "meio quadrado" e teria de adivinhar sem base. É como ensinar alguém a
   reconhecer músicas tocando sempre a música inteira e depois pedir que adivinhe pelos três
   primeiros segundos.
2. **Precisamos medir a qualidade do palpite ao longo do desenho**, não só no final. Por isso
   criamos a métrica de **palpite precoce** (seção 9.5) e reportamos a acurácia por fração
   desenhada.
3. **Há ambiguidade real e incontornável.** O começo de um quadrado e o de um triângulo podem ser
   exatamente o mesmo traço. Nenhum modelo acerta isso sempre. Em vez de esconder, medimos e
   documentamos.

### 2.2 Por que não usamos um dataset pronto

Procuramos datasets públicos de formas desenhadas à mão (o mais famoso é o *Quick, Draw!* do
Google). Nenhum atende ao caso:

- os desenhos são feitos com **mouse ou dedo na tela**, não com uma pinça no ar, que é bem mais
  trêmula;
- quase todos estão **completos**, e precisaríamos dos traços com a ordem dos pontos para cortá-los;
- o problema tem só três classes geométricas simples, que conseguimos descrever matematicamente.

**Decisão:** escrever um **gerador sintético de traços**. Ele produz listas de pontos (como a lousa
produz) que imitam a mão trêmula, e pode cortar cada desenho em qualquer fração. O enunciado aceita
explicitamente "dataset (ou gerador)". O preço dessa decisão é o **domain gap** (diferença entre os
dados sintéticos e os reais), discutido nas limitações.

### 2.3 Por que traços e não imagens

Se o gerador produzisse imagens prontas, não haveria como saber "qual metade" do desenho foi feita
primeiro. Com **traços** (pontos em ordem), cortar o desenho a 40% é só andar 40% do comprimento do
caminho. Depois, o mesmo código que o servidor usa transforma os traços em imagem. Assim o modelo
treina exatamente com o tipo de entrada que vai receber em produção.

---

## 3. Arquitetura do sistema

### 3.1 O fluxo completo

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe<br/>21 pontos da mão]
    B --> C[Pinça<br/>razão + histerese]
    C --> D[Cursor<br/>espelho + One Euro]
    D --> E[Lousa<br/>traços]
    E -->|a cada 120 ms| F[POST /api/predict]
    F --> G[Validação]
    G --> H[Pré-processamento<br/>28×28]
    H --> I[MLP 784-256-64-3]
    I --> J[Softmax<br/>3 probabilidades]
    J --> K[UI: palpite + barras]
```

Em palavras: a **webcam** manda frames para o **MediaPipe** (no navegador), que devolve 21 pontos da
mão. Uma regra nossa decide se a **pinça** está fechada. Se estiver, o ponto entre os dois dedos
vira um **cursor** suavizado que desenha na **lousa**. A cada 120 ms, os traços são enviados ao
**servidor Rust**, que os **valida**, transforma numa **imagem 28×28**, passa pela **rede neural**
e devolve as três probabilidades. A interface mostra o palpite e as barras.

O navegador cuida do que precisa ser rápido e local (câmera, mão, desenho). O servidor cuida do que
precisa ser **igual ao treino** (pré-processamento e modelo).

### 3.2 Componentes, um a um

Para cada componente: **o que é**, **por que escolhemos**, **para que serve** e **alternativas**.

#### Webcam e os dois canvas

- **O que é:** a página tem dois `<canvas>` lado a lado. À esquerda, a imagem da webcam espelhada
  (como uma selfie), com o esqueleto da mão desenhado por cima. À direita, a lousa branca.
- **Por que espelhar:** sem o espelho, mover a mão para a direita moveria o desenho para a esquerda.
  Todo mundo está acostumado com a câmera frontal do celular funcionando como espelho.
- **Para que serve a "área ativa":** um retângulo tracejado na webcam (10% de margem de cada lado)
  corresponde à lousa inteira. Assim a pessoa alcança as bordas da lousa sem levar a mão até a
  borda da câmera, onde o rastreamento falha.

#### MediaPipe HandLandmarker (só para os pontos da mão)

- **O que é:** um modelo **pré-treinado** do Google que recebe um frame de vídeo e devolve 21
  *landmarks* (pontos-chave) da mão: pulso, articulações e pontas dos dedos, com coordenadas de
  0 a 1.
- **Por que usamos um modelo pronto aqui:** detectar uma mão numa imagem qualquer (iluminações,
  tons de pele, fundos, ângulos) é um problema de visão computacional grande, que exige milhões de
  imagens anotadas e redes convolucionais profundas. Escrever isso do zero seria **outro projeto
  inteiro**. O enunciado pede do zero o **classificador de formas** ("sem framework de ML no
  **núcleo**"), e o núcleo é 100% nosso: o crate `shape-ml` só depende de `serde` e `serde_json`,
  que servem para ler e gravar JSON.
- **O que o MediaPipe NÃO faz:** ele não decide se a pinça está fechada, não desenha e não
  classifica formas. Ele só diz onde estão os dedos. Todo o resto é código nosso.
- **Alternativas:** detectar a mão por cor de pele (frágil com iluminação e fundo), usar marcador
  colorido no dedo (exige acessório) ou treinar nosso próprio detector (fora do escopo).

#### Detector de pinça: razão normalizada e histerese

- **O que é:** a pinça é medida pela razão

  ```
  razão = distância(ponta do polegar, ponta do indicador) / distância(pulso, base do dedo médio)
  ```

  A pinça **fecha** quando a razão fica abaixo de **0,35** e só **reabre** quando passa de **0,50**.
- **Por que dividir pelo tamanho da palma (invariância à distância):** quando a mão se aproxima da
  câmera, **tudo** fica maior na imagem, inclusive a distância entre os dedos. Se usássemos a
  distância pura, a mesma pinça seria "fechada" longe da câmera e "aberta" perto dela. Dividindo
  pelo tamanho da palma, o resultado não muda com a distância. É como medir a altura de uma pessoa
  numa foto em "cabeças" e não em centímetros: a proporção é a mesma em qualquer zoom.
- **Por que dois limiares (histerese, contra o "pisca-pisca"):** com um limiar único (digamos 0,4),
  quando os dedos tremem em torno de 0,4 o estado alternaria fechado/aberto várias vezes por
  segundo, e o traço sairia picotado. Com dois limiares, entre 0,35 e 0,50 vale o estado anterior.
  É o mesmo princípio do **termostato** do ar-condicionado: ele liga a 24 °C e só desliga a 22 °C,
  senão ficaria ligando e desligando a cada décimo de grau.
- **Alternativas:** um classificador de gestos (outro modelo pré-treinado, desnecessário para uma
  regra tão simples) ou um limiar único (testamos mentalmente o efeito e descartamos pelo motivo
  acima).

#### Cursor suavizado com o filtro One Euro

- **O que é:** o cursor é o ponto médio entre polegar e indicador. Os pontos do MediaPipe tremem um
  pouco de frame para frame, então passamos o cursor pelo **filtro One Euro** (Casiez et al., 2012),
  um filtro passa-baixa **adaptativo**: com a mão parada, ele suaviza muito (tira a tremedeira);
  com a mão rápida, suaviza pouco (não deixa o traço "atrasado").
- **Por que esse filtro:** um filtro de média simples tem um dilema: suavizar muito causa atraso,
  suavizar pouco deixa tremor. O One Euro resolve isso ajustando a suavização pela velocidade. É
  como uma câmera com estabilizador que entende quando você está fazendo um movimento de propósito.
- **Parâmetros:** `minCutoff 1,2 Hz`, `beta 15`, `dCutoff 1 Hz` (ajustados no espaço normalizado
  0–1 da câmera).
- **Para que serve no ML:** um traço menos tremido fica mais parecido com os dados de treino, e o
  modelo erra menos.

#### Lousa e traços

- **O que é:** com a pinça fechada, cada nova posição do cursor estende o traço atual; com a pinça
  aberta, o traço termina. Pontos a menos de 1,5 px do anterior são descartados (não trazem
  informação nova e só aumentam o payload). Se a mão some por mais de **200 ms**, o traço termina;
  falhas mais curtas do rastreamento (comuns) não quebram o traço.
- **Coordenadas:** a lousa usa um espaço lógico fixo de 640×480, independente do tamanho da tela.
- **Alternativa de entrada:** mouse, toque e caneta também desenham. Isso serve para
  acessibilidade, para quem não tem câmera e para os testes.

#### Throttle de 120 ms + cancelamento (abort)

- **O problema que resolve:** a mão gera ~30 pontos por segundo. Se cada ponto disparasse uma
  requisição ao servidor, seriam dezenas de requisições por segundo, a maioria inútil (o palpite
  quase não muda entre dois pontos vizinhos), e as respostas poderiam chegar **fora de ordem**,
  fazendo o palpite "voltar no tempo".
- **O que é o throttle:** limita o envio a **no máximo um a cada 120 ms** (~8 por segundo). É
  *leading + trailing*: o primeiro ponto dispara na hora (resposta imediata) e o último ponto da
  janela também é enviado ao fim dela (nada se perde). É diferente do *debounce*, que esperaria a
  pessoa **parar** de desenhar, o que mataria o "tempo real".
- **O que é o abort:** cada novo envio **cancela** o anterior (`AbortController`) e leva um número
  de sequência. Se uma resposta antiga chegar mesmo assim, é descartada. Ao soltar a pinça, sai um
  envio imediato com o **palpite final**.
- **Por que 120 ms:** ~8 palpites por segundo parecem contínuos ao olho humano e mantêm a carga
  baixa. O custo do servidor por palpite é desprezível (seção 10).

#### Por que a inferência roda no servidor

- **Alternativa considerada:** rodar o modelo no navegador (exportando os pesos para JavaScript).
- **Por que não:** teríamos de reescrever o pré-processamento e a rede em TypeScript, criando
  **duas implementações** que precisariam dar exatamente o mesmo resultado. Qualquer diferença
  sutil (arredondamento, ordem de operações, espessura do pincel) faria o modelo ver em produção
  imagens diferentes das do treino. Além disso, o modelo é minúsculo (≈ 0,04 ms por palpite) e,
  em rede local, a ida e volta HTTP custa menos de 1 ms. O modelo fica num lugar só.
- **Custo aceito:** num servidor remoto, a latência da rede entra na experiência (ver limitações).

#### Pré-processamento em Rust, o mesmo no treino e no serviço

- **O que é:** a função `shape_ml::preprocess::rasterize` transforma traços numa imagem 28×28:
  calcula a caixa que envolve o desenho, escala pelo **maior lado** (preservando a proporção),
  centraliza com margem de 3 px e "pinta" os segmentos com um pincel suave.
- **Por que isso importa:** existe um erro clássico em sistemas de ML chamado **training/serving
  skew** (Chip Huyen, *Designing Machine Learning Systems*, cap. 8): os dados são preparados de um
  jeito no treino e de outro em produção, e o modelo piora sem que nenhum teste acuse. Aqui, a
  **mesma função** gera as imagens do treino e processa os desenhos que chegam ao servidor. Não há
  segunda implementação para divergir.
- **Para que serve cada passo:** a caixa + escala + centralização tornam o modelo indiferente a
  **onde** e **de que tamanho** a forma foi desenhada (um círculo pequeno no canto vira a mesma
  imagem que um círculo grande no meio). O pincel suave evita que um traço fino "suma" entre os
  pixels.

#### Backend: Laravel for Rust; frontend: React com Inertia

- **Laravel for Rust** (`laravel-rust` 0.3, sobre Axum + Tokio) é um framework web em Rust com a
  ergonomia do Laravel: rotas, validação tipada (`Valid<T>`), container de serviços.
  - **Por que:** o núcleo de ML é Rust, então o servidor em Rust chama o modelo **diretamente, no
    mesmo processo**, como uma função comum. Não há um microserviço Python separado, nem conversão
    de formato entre linguagens. A validação tipada rejeita entradas ruins (coordenadas não
    numéricas, desenhos gigantes) antes de chegarem ao modelo, com resposta `422`.
  - **Como o modelo é carregado:** o `Classifier` é um *singleton* (uma única instância, carregada
    na primeira requisição e reaproveitada). Ler os 2,6 MB de pesos a cada requisição seria
    desperdício.
  - **Custo aceito:** o framework está em **beta** (ver limitações).
- **React + TypeScript + Tailwind via Inertia:** React é bom para interfaces que mudam o tempo todo
  (palpite, barras, estado da pinça); TypeScript pega erros de tipo antes de rodar; Tailwind
  agiliza o visual. O **Inertia** liga o backend ao React sem precisar de uma API separada para a
  página: o servidor entrega a página com os dados do modelo como "props".

### 3.3 O contrato da API

`POST /api/predict` recebe `{"strokes": [[{"x":…, "y":…}, …], …]}` (1 a 64 traços, no máximo 4.096
pontos) e devolve `label`, `confidence`, `probabilities` das três classes, `points` e `latency_ms`.
Com menos de 3 pontos, devolve `label: null` (pouca tinta para palpitar). Detalhes em
[`docs/CONTRACTS.md`](docs/CONTRACTS.md) e [`docs/BACKEND.md`](docs/BACKEND.md).

---

## 4. Dataset

### 4.1 O gerador e suas decisões

O gerador (`crates/shape-ml/src/data/geometry/generator.rs`) produz **traços**. Cada decisão abaixo
tenta imitar algo que acontece quando alguém desenha com a pinça na frente da webcam.

| Decisão | O que é | Por que / para que |
|---|---|---|
| **Desenhos parciais** | 30% das amostras são completas; as demais têm `completion` (fração desenhada) sorteada entre 0,2 e 1,0, cortando o caminho pelo comprimento | É o coração do projeto: ensina o modelo a chutar cedo. Abaixo de 20% quase não há informação (um arco curtinho), então não treinamos com isso |
| **Tremor da mão** | Ruído gaussiano em cada ponto (0,2–1,2% do tamanho), oscilação lenta (0,5–3%) e espaçamento irregular entre pontos | A pinça no ar treme muito mais que um mouse. Sem isso, o modelo só conheceria formas "perfeitas" |
| **Rotação ±30°** | Cada forma é girada até 30° para cada lado; círculos e triângulos ganham rotação livre em 15% das amostras | Ninguém desenha perfeitamente alinhado. **Quadrados nunca passam de 30°**, porque um quadrado girado 45° vira um **losango**, que é visualmente outra forma e confundiria o rótulo |
| **Formas variadas** | Círculos são elipses (proporção 0,8–1,25) com ondulação; quadrados são retângulos levemente irregulares; triângulos podem ser equiláteros, isósceles ou retângulos | Ninguém desenha um círculo perfeito. A variedade ensina o "conceito" e não um desenho específico |
| **Cantos** | Arredondados (curva de Bézier), com *overshoot* (passando do vértice) ou vivos | Imita como as pessoas fazem as curvas nos cantos |
| **Início e sentido aleatórios** | Começa em qualquer ponto, horário ou anti-horário; polígonos começam num vértice em 70% das vezes | Cada pessoa começa de um jeito |
| **Fechamento imperfeito** | O traço termina entre 6% antes e 10% depois do ponto inicial | Quase ninguém fecha a forma exatamente onde começou |
| **Traço quebrado** | Em 15% das amostras, o traço é partido em 2, com alguns pontos perdidos | Simula a pinça que abre sem querer no meio do desenho |
| **Escala e posição** | Tamanho de 60 a 420 px num canvas virtual de 800×600, com 30 a 140 pontos | Testa a invariância do pré-processamento |
| **Classes balanceadas** | A classe da amostra *i* é `i mod 3` | Cada classe tem o mesmo peso; a acurácia não fica enviesada por uma classe dominante |

<p align="center">
  <img src="data/samples/strokes.svg" alt="Traços sintéticos por classe e fração desenhada (30/50/75/100%)" width="820">
</p>

<p align="center">
  <img src="data/samples/rasters.svg" alt="As mesmas amostras depois do pré-processamento: imagens 28×28 que a rede vê" width="820">
</p>

### 4.2 Por que três conjuntos (treino, validação e teste)

| Conjunto | Amostras | circle / square / triangle | Completas | Fração média desenhada | Para que serve |
|---|---|---|---|---|---|
| **Treino** | 12.000 | 4.000 / 4.000 / 4.000 | 3.606 | 0,720 | O modelo **aprende** com ele (ajusta os pesos) |
| **Validação** | 2.000 | 667 / 667 / 666 | 593 | 0,725 | **Tomamos decisões** com ele: quando parar o treino, qual configuração escolher |
| **Teste** | 2.000 | 667 / 667 / 666 | 613 | 0,714 | **Só medimos**, uma vez, no fim. Nenhuma decisão é tomada com ele |

A analogia é a de uma prova. O **treino** são os exercícios resolvidos em aula. A **validação** é o
simulado: você usa o resultado para decidir o que estudar mais. O **teste** é a prova final, vista
uma única vez. Se você ajustasse o estudo olhando a prova final, a nota deixaria de medir o que você
sabe. Por isso o comando de busca de hiperparâmetros (`tune`) **nem carrega** o arquivo de teste.

### 4.3 Aumento de dados durante o treino

Além do gerador, a cada **época** (uma passada completa pelos dados de treino), 80% das amostras
recebem uma pequena transformação (rotação ±10°, escala ±12%, cisalhamento ±0,12), e 35% delas são
**cortadas de novo** (sem ficar abaixo de 20% desenhado). Depois passam pelo mesmo `rasterize`. Isso
faz o modelo ver uma versão ligeiramente diferente de cada desenho a cada época. Detalhes e efeito
medido na [seção 5.13](#513-aumento-de-dados-data-augmentation).

### 4.4 Por que os arquivos dos splits não estão no repositório

Os três arquivos (`train.json`, `val.json`, `test.json`) somam **24 MB**. Eles estão no
`data/.gitignore` porque o gerador os recria **em ~0,2 s** a partir da seed (medido, seção 10), e o
enunciado aceita "dataset (ou gerador)". Versionar 24 MB de dados reprodutíveis só pesaria o
repositório. O que **é** versionado é o `data/manifest.json`, a "certidão" do dataset, e as prévias
em `data/samples/`.

```bash
cargo run -p shape-ml --release -- generate --seed 42 --out data/
```

### 4.5 Seeds, checksums e reprodutibilidade

- **Seed:** o computador não sorteia números de verdade; ele usa um **gerador pseudoaleatório**
  (PRNG), uma fórmula que produz uma sequência que *parece* aleatória a partir de um número inicial,
  a **seed**. Mesma seed, mesma sequência, sempre. Usamos o **PCG32**, escrito do zero
  (`utils/rng.rs`).
- **Seeds derivadas:** cada split (e cada "fluxo" de acaso do treino: inicialização, embaralhamento,
  aumento, dropout) recebe uma seed própria derivada da seed base 42 pela função **SplitMix64**, que
  "embaralha" bits. Assim, mudar o tamanho do treino não altera a validação, e cada amostra usa um
  PRNG derivado de (seed do split, índice), independente das outras.
- **Checksum:** é uma "impressão digital" de um arquivo, um número curto calculado a partir de
  todos os bytes. Se um único byte muda, o checksum muda. Usamos o **FNV-1a de 64 bits**, simples e
  sem dependências. O `manifest.json` guarda o checksum de cada split; regenerar os dados e obter o
  mesmo checksum prova que os dados são **os mesmos**, byte a byte. (Não é uma função de segurança
  criptográfica; serve para detectar diferenças, não ataques.)
- **Treino determinístico:** o treino roda em uma thread, com todo o acaso vindo de seeds. Rodar de
  novo com a mesma seed produz `model.json` e `training_log.csv` idênticos byte a byte, e o teste
  `crates/shape-ml/tests/determinism.rs` verifica isso automaticamente numa configuração pequena.

> **Um problema que encontramos e corrigimos.** Ao revisar a documentação, regeneramos os dados e
> os checksums **não bateram** com os do `manifest.json` então versionado. A geração era
> determinística (sempre dava os mesmos bytes), mas o manifest tinha sido gravado por uma versão
> anterior do gerador, antes de uma mudança numa constante, com diferenças abaixo de 0,1 px em
> alguns pontos. A correção foi refazer **tudo** a partir do gerador atual: dados, busca, treino,
> seeds e ablação. Hoje o manifest guarda `daf7d6bbc5feff19` (teste), `405196a3807a22c8` (treino) e
> `35c918579f295f79` (validação). Conferimos que um `generate` novo reproduz o `manifest.json`
> **byte a byte** e que um segundo `train` reproduz o `model.json` byte a byte. É exatamente para
> pegar esse tipo de deriva silenciosa que o checksum existe.

---

## 5. O modelo e as técnicas de treino

Esta seção tem um "cartão" para cada conceito e técnica: **o que é**, **por que usamos**,
**para que serve** e, quando houve experimento, **o que ele mostrou**.

### 5.0 Antes de tudo: overfitting e underfitting

- **Underfitting (subajuste):** o modelo é simples demais ou treinou de menos e não aprende nem os
  exemplos de treino. É o aluno que não estudou.
- **Overfitting (sobreajuste):** o modelo **decora** os exemplos de treino (inclusive o ruído deles)
  e vai mal em exemplos novos. É o aluno que decorou as respostas dos exercícios e trava quando a
  prova muda os números.
- **O sinal:** a perda de treino continua caindo enquanto a de validação para de cair ou sobe.
  Várias técnicas abaixo (aumento de dados, dropout, weight decay, early stopping) existem para
  combater o overfitting. Elas se chamam **regularização**.

### 5.1 Rasterização 28×28

- **O que é:** transformar os traços numa imagem de 28×28 = **784** pixels, com valores de 0
  (branco) a 1 (tinta).
- **Por que 28×28:** é o tamanho clássico do MNIST (dígitos manuscritos), pequeno o suficiente para
  um modelo leve e grande o suficiente para distinguir cantos de curvas.
- **Para que serve:** dá ao modelo uma entrada de **tamanho fixo**, qualquer que seja o número de
  pontos do desenho.

### 5.2 Camada densa e neurônio

- **O que é:** um **neurônio** recebe vários números, multiplica cada um por um **peso**, soma tudo,
  soma um **viés** (bias) e passa o resultado por uma função de ativação. Uma **camada densa** é um
  grupo de neurônios em que cada um vê **todas** as entradas. Em forma de matriz, para um lote de
  exemplos: `Y = X·W + b`.
- **Nosso modelo (MLP, Multilayer Perceptron = perceptron de várias camadas):**

  ```
  784 pixels → Densa 784→256 → ReLU → Dropout 0,2 → Densa 256→64 → ReLU → Dropout 0,2 → Densa 64→3 → Softmax
  ```

  | Camada | Conta | Parâmetros |
  |---|---|---|
  | Densa 784→256 | 784 × 256 pesos + 256 vieses | 200.960 |
  | Densa 256→64 | 256 × 64 + 64 | 16.448 |
  | Densa 64→3 | 64 × 3 + 3 | 195 |
  | **Total** | | **217.603** |

  A primeira camada concentra 92% dos parâmetros, porque cada um dos 784 pixels se liga a cada um
  dos 256 neurônios.
- **Por que um MLP e não uma rede convolucional (CNN):** com entrada pequena, três classes e dados
  limpos, o MLP já chega a 100% nas formas completas, treina em segundos em Rust puro e tem
  forward/backward simples de escrever, explicar e testar do zero. Uma CNN seria o próximo passo se
  os dados reais exigissem (ver próximos passos).
- **Por que 256-64:** escolhido pela **busca de hiperparâmetros** (seção 6), não à mão.

### 5.3 ReLU

- **O que é:** `ReLU(x) = max(0, x)`. Deixa passar valores positivos e zera os negativos.
- **Por que usamos:** sem uma função **não linear** entre as camadas, empilhar camadas densas seria
  equivalente a uma única camada (multiplicar matrizes dá outra matriz). A ReLU é a não linearidade
  mais simples, barata e com gradiente que não "some" para valores positivos.
- **Para que serve:** permite à rede aprender fronteiras de decisão curvas ("tem canto aqui **e**
  não tem curva ali").

### 5.4 Softmax

- **O que é:** transforma os três números de saída da rede (os **logits**, que podem ser qualquer
  valor) em **probabilidades** positivas que somam 1:
  `p_i = e^(z_i) / Σ_j e^(z_j)`.
- **Detalhe de implementação:** subtraímos o maior logit antes de calcular as exponenciais. O
  resultado é o mesmo, mas evita estouro numérico (`e^1000` não cabe num `f32`).
- **Para que serve:** a UI mostra essas probabilidades nas barras. **Atenção:** elas sempre somam 1,
  então mesmo um rabisco que não é nenhuma das formas recebe uma classe (ver limitações).

### 5.5 Entropia cruzada (e por que junto com o softmax)

- **O que é:** a **função de perda** mede o quanto a rede errou num exemplo:
  `L = −ln(p da classe correta)`. Se a rede dá 0,99 para a classe certa, a perda é 0,01. Se dá 0,01,
  a perda é 4,6. Errar com confiança é muito punido.
- **Por que combinada com o softmax:** calculadas juntas, a derivada da perda em relação aos logits
  fica simplesmente `p − y` (probabilidades previstas menos o rótulo em formato *one-hot*),
  dividida pelo tamanho do lote. É uma fórmula elegante, barata e **numericamente estável**:
  calcular separadamente envolveria dividir por probabilidades minúsculas.
- **Para que serve:** é o número que o treino tenta diminuir. Também é o critério do early stopping
  e da busca de hiperparâmetros, porque varia de forma contínua (a acurácia anda em degraus).

### 5.6 Backpropagation

- **O que é:** o algoritmo que calcula, para **cada um** dos 217.603 parâmetros, quanto a perda
  mudaria se aquele parâmetro mudasse um pouquinho (o **gradiente**). Ele aplica a **regra da cadeia**
  de trás para frente: da perda para a última camada, dela para a anterior, e assim por diante,
  reaproveitando os valores guardados na passada para frente (*forward*).
- **Analogia:** numa linha de montagem que entregou um produto com defeito, você volta estação por
  estação perguntando "quanto da culpa é sua?", e cada estação repassa a culpa para as anteriores
  na proporção da sua contribuição.
- **Do zero:** cada camada (`dense.rs`, `relu.rs`, `dropout.rs`, `loss.rs`) tem seu `forward` e seu
  `backward` escritos à mão.

### 5.7 Gradient check: como provamos que o backprop está certo

- **O problema:** um erro de sinal ou de índice no backward não quebra nada visivelmente; o modelo
  só treina pior. É o bug mais traiçoeiro de quem escreve redes do zero.
- **A solução:** comparar o gradiente do backprop com uma estimativa **numérica** independente, por
  diferenças finitas centrais: `(f(w + h) − f(w − h)) / 2h`. É literalmente a definição de derivada,
  calculada "mexendo" em cada peso. Se os dois batem, o backward está certo.
- **Onde:** `core/gradcheck.rs`, usado nos testes de Densa, ReLU, softmax + entropia cruzada e do
  modelo inteiro (inclusive com dropout, usando uma máscara fixa e conferindo que as unidades
  desligadas recebem gradiente zero).

### 5.8 Mini-batch e embaralhamento

- **Mini-batch:** em vez de atualizar os pesos depois de cada exemplo (instável) ou depois de todos
  os 12.000 (lento), atualizamos a cada **lote de 32** exemplos. São 375 atualizações por época.
  O gradiente médio de 32 exemplos é uma boa estimativa da direção certa e ainda tem um pouco de
  ruído, que ajuda a escapar de mínimos ruins.
- **Por que 32:** escolhido pela busca. Lotes menores dão mais passos por época e um ruído com
  efeito levemente regularizador (os 3 melhores trials usaram 32).
- **Embaralhamento:** a ordem dos exemplos é sorteada de novo a cada época (com PRNG de seed fixa).
  Sem isso, a rede veria sempre a mesma sequência e poderia aprender padrões da ordem.

### 5.9 Otimizador: SGD e Adam

- **SGD (descida de gradiente estocástica):** `w ← w − lr · gradiente`. Dá um passo "morro abaixo"
  na direção que mais reduz a perda. Com **momento**, acumula a velocidade dos passos anteriores,
  como uma bola rolando.
- **Adam** (Kingma & Ba, 2014): mantém duas médias móveis por parâmetro, a do gradiente (`m`, a
  direção) e a do gradiente ao quadrado (`v`, o tamanho típico), com correção de viés nos primeiros
  passos:

  ```
  m ← 0,9·m + 0,1·g          v ← 0,999·v + 0,001·g²
  w ← w − lr · m̂ / (√v̂ + 1e-8)
  ```

  Na prática, cada peso ganha um **tamanho de passo próprio**: pesos com gradientes grandes e
  ruidosos andam devagar; pesos com gradientes pequenos e consistentes andam mais.
- **Por que Adam:** funciona bem com o learning rate padrão em uma faixa larga, sem ajuste fino.
- **O que o experimento mostrou** (ablação, 5 seeds): trocar Adam por SGD com momento (lr 0,01,
  momento 0,9, valores clássicos sem ajuste) **empata na acurácia** (0,00 p.p. na validação e
  +0,16 no teste, dentro do ruído). A vantagem do Adam aparece em outro lugar: a perda de validação
  fica 8% menor (probabilidades mais bem calibradas) e ele converge mais rápido (≈ 30 épocas contra
  ≈ 38). Mantivemos o Adam por isso e porque ele dispensa a busca de learning rate específica que o
  SGD costuma exigir; nesse problema, porém, o SGD com momento chega à mesma acurácia.

### 5.10 Inicialização dos pesos: He e Xavier

- **O que é:** os pesos começam sorteados de uma distribuição normal com média 0. A pergunta é
  qual **variância** usar. Pesos grandes demais fazem os sinais explodirem camada a camada;
  pequenos demais fazem os sinais sumirem.
- **He** (He et al., 2015): `N(0, 2 / entradas)`. O "2" compensa a ReLU, que zera metade dos
  valores. **Xavier/Glorot**: `N(0, 2 / (entradas + saídas))`, pensado para ativações simétricas
  como tanh. Os vieses começam em zero.
- **Por que He:** é a recomendada para ReLU.
- **O que o experimento mostrou:** Xavier no lugar de He **empatou** (+0,10 p.p. na validação,
  +0,13 no teste, perda de validação praticamente igual: 0,0720 contra 0,0724), tudo dentro do
  ruído. Com só duas camadas ocultas, o encolhimento dos
  sinais que o Xavier causa com ReLU é pequeno. O efeito do He cresceria numa rede mais profunda.
  Mantivemos o He porque é o correto em teoria e não custa nada.

### 5.11 Learning rate e decaimento

- **Learning rate (taxa de aprendizado):** o tamanho do passo. Grande demais, o treino "pula" o
  mínimo e oscila; pequeno demais, demora e pode empacar.
- **Decaimento:** começamos com **0,00196** e multiplicamos por **0,95** a cada época (na época 26,
  onde este treino parou, o passo é 0,000544, ~3,6 vezes menor). Passos grandes no começo para avançar rápido; passos pequenos
  no fim para "assentar" no fundo do vale. É como estacionar: rápido na rua, devagar na vaga.
- **O que o experimento mostrou:** com learning rate constante, a perda de validação piora **11%** e
  a acurácia cai ~0,2 p.p. na validação e no teste (−0,24 e −0,23). É a segunda técnica mais útil depois do aumento
  de dados.

### 5.12 Weight decay (L2 desacoplado, estilo AdamW)

- **O que é:** a cada passo, cada peso encolhe um pouquinho em direção a zero:
  `w ← w − lr · λ · w`, com `λ = 0,000818`. Os vieses não sofrem decay (prática comum).
- **Por que "desacoplado":** no Adam, somar a penalidade L2 ao gradiente faz ela ser reescalada pela
  normalização do Adam e perder o efeito. Loshchilov & Hutter (AdamW) mostraram que aplicar o
  encolhimento **separado** do gradiente funciona melhor. Foi o que implementamos.
- **Para que serve:** pesos menores dão funções mais "suaves", que generalizam melhor. É uma
  pressão por simplicidade, uma navalha de Occam numérica.
- **O que o experimento mostrou:** **neutro dentro do ruído.** Sem weight decay: −0,03 p.p. na
  validação e +0,08 no teste, diferenças menores que um desvio-padrão (seção 8); a perda de
  validação piora só 3%.

### 5.13 Aumento de dados (data augmentation)

- **O que é:** criar variações dos exemplos de treino **na hora**, a cada época: pequenas rotações,
  escalas, cisalhamentos e novos cortes do desenho (seção 4.3).
- **Por que usamos:** o modelo nunca vê exatamente o mesmo desenho duas vezes, então não consegue
  decorá-lo. Ele é forçado a aprender o que é **essencial** numa forma.
- **O que o experimento mostrou:** é **a técnica mais importante do projeto.** Sem ela, a acurácia
  cai **1,41 p.p.** na validação e **1,34 p.p.** no teste, a perda de validação fica **59% maior**, a
  faixa difícil (20–40% desenhado) cai 4,8 p.p. e o palpite precoce passa de 21,5% para **26,2%**
  do traço. Sem aumento, o modelo decora o treino rapidamente e o early stopping o interrompe em
  ~13 épocas.
- **Registro histórico:** num experimento anterior (config manual 128-64 e a versão anterior do
  dataset, antes da correção descrita na seção 4.5), o aumento rendeu **mais do que triplicar o
  dataset**. Os números não são diretamente comparáveis aos atuais, mas a conclusão é a mesma:

  | Configuração (histórico: 128-64, dataset anterior) | Teste | Faixa 0,2–0,4 | Palpite precoce |
  |---|---|---|---|
  | 12 mil amostras, sem aumento | 94,70% | 78,7% | 26,7% |
  | 36 mil amostras, sem aumento | 95,90% | 83,5% | 24,0% |
  | **12 mil amostras + aumento** | **96,40%** | **85,7%** | **21,0%** |

### 5.14 Dropout

- **O que é** (Srivastava et al., 2014): durante o treino, cada neurônio oculto é **desligado** com
  probabilidade 0,2 a cada exemplo, e os que sobram são multiplicados por `1/(1 − 0,2)` para manter a
  média (dropout "invertido"). Na inferência, nada é desligado.
- **Analogia:** um time que treina sabendo que qualquer jogador pode faltar em qualquer dia aprende
  a não depender de uma única estrela. A rede não pode confiar sempre nos mesmos neurônios.
- **Por que está lá:** foi escolhido pela busca (0,2) com base na perda de validação.
- **O que o experimento mostrou:** **neutro dentro do ruído.** Sem dropout: −0,10 p.p. na validação e
  +0,25 no teste, dentro de um a dois desvios-padrão; a perda de validação piora 1%. O aumento de dados já cumpre esse papel.
- **Determinismo:** a máscara de dropout vem de um PRNG com seed própria, então o treino continua
  reproduzível byte a byte.

### 5.15 Early stopping

- **O que é:** a cada época, medimos a perda na validação. Se ela não melhora por **6 épocas
  seguidas** (a "paciência"), o treino para e os pesos voltam para os da **melhor época**.
- **Para que serve:** parar antes de o modelo começar a decorar o treino, e sempre entregar o melhor
  checkpoint visto.
- **Nesta execução:** o early stopping **disparou**: a melhor época foi a 20 (perda de validação
  0,0719), seis épocas sem melhora vieram em seguida, e o treino parou na 26, restaurando os pesos
  da época 20.
- **O que o experimento mostrou:** **neutro na acurácia.** Treinar as 40 épocas e usar os pesos
  finais dá +0,11 p.p. na validação e +0,28 no teste, dentro do ruído: com aumento de dados e
  dropout, o modelo quase não sobreajusta, então continuar treinando não estraga nada. Mantivemos
  o early stopping como **seguro barato**: economiza ~24% das épocas (30 em média, contra 40) e
  protege contra overfitting se algo mudar.

### 5.16 PRNG com seed (PCG32) e determinismo

- **O que é:** todo o acaso do projeto (gerar dados, sortear pesos, embaralhar, aumentar, dropout)
  vem do PCG32, com seeds derivadas por SplitMix64 (seção 4.5).
- **Por que escrever do zero:** para cumprir o "sem dependências de ML" e para ter controle total.
  Crates como `rand` podem mudar a sequência entre versões; o nosso PCG32 nunca muda.
- **Para que serve:** reprodutibilidade, que é critério de aceitação. Também é o que torna as
  comparações justas: na busca e na ablação, todas as variantes usam os mesmos dados e a mesma seed,
  então as diferenças vêm só da técnica testada.

---

## 6. Busca de hiperparâmetros

### 6.1 Parâmetros e hiperparâmetros

- **Parâmetros** são os 217.603 pesos e vieses que o **treino aprende** sozinho.
- **Hiperparâmetros** são as escolhas **nossas, antes** do treino: tamanho das camadas, learning
  rate, tamanho do lote, dropout etc. O treino não os ajusta.

Na primeira versão, os hiperparâmetros foram escolhidos à mão (784-128-64, lr 0,001, weight decay
1e-4, sem dropout, lote 64). Para tirar a escolha do "achismo", fizemos uma busca sistemática.

### 6.2 Por que busca aleatória e não em grade

A **busca em grade** testa todas as combinações de uma lista de valores. A **busca aleatória**
sorteia combinações. Bergstra & Bengio (2012) mostraram que a aleatória costuma ser melhor com o
mesmo orçamento. O motivo, em termos simples:

- Com 27 treinos, uma grade 3×3×3 testa só **3** valores diferentes de learning rate. A busca
  aleatória testa **27** valores diferentes de **cada** hiperparâmetro.
- Na prática, só 1 ou 2 hiperparâmetros importam muito. A grade desperdiça treinos repetindo os
  mesmos valores do hiperparâmetro importante enquanto varia os irrelevantes; a aleatória explora
  muito melhor a dimensão que importa.
- A aleatória também aceita distribuições contínuas (como log-uniforme para o learning rate).

Imagine procurar o ponto mais fundo de um lago jogando 9 sondas. Em grade 3×3, você só conhece 3
posições em cada direção. Jogando ao acaso, conhece 9 posições diferentes em cada direção.

### 6.3 Espaço de busca e método

| Hiperparâmetro | Valores sorteados |
|---|---|
| Learning rate | log-uniforme entre 0,0003 e 0,003 |
| Camadas ocultas | {64-32, 128-64, 256-128, 128, 256-64} |
| Weight decay | 0 com probabilidade 0,2; senão log-uniforme entre 1e-5 e 1e-3 |
| Dropout | {0; 0,1; 0,2; 0,3} |
| Tamanho do lote | {32, 64, 128} |
| Decaimento do LR por época | {0,9; 0,95; 1,0} |
| Fixos | até 40 épocas, paciência 6, Adam, He, aumento de dados, seed de treino 42 |

- **30 configurações sorteadas + o trial 0**, que é a configuração feita à mão, como referência, nas
  mesmas condições. Total: **31 treinos**.
- Todas as configurações são sorteadas **antes** de começar, de um PRNG com seed 42, e cada treino
  usa a mesma seed de treino. As diferenças vêm só dos hiperparâmetros.
- Os treinos rodam **em paralelo nas 12 threads** da CPU (Ryzen 5 5600X, 6 núcleos / 12 threads;
  cada treino é single-thread). Os 31 levaram **54 s** de relógio; a soma dos tempos dos trials é
  ≈ 552 s. Um teste confirma que rodar com 1 ou 3 threads dá resultados
  idênticos.
- **Critério: menor perda de validação.** Com 2.000 amostras de validação, a acurácia anda em
  degraus de 0,05 p.p. e muitos trials empatam; a perda é contínua e é o mesmo critério do early
  stopping.
- **O teste nunca é usado.** Se escolhêssemos a configuração pelo teste, ele viraria parte do
  ajuste e a acurácia reportada seria otimista (é a "prova final vista antes", da seção 4.2).

### 6.4 Os 5 melhores (e a referência manual)

Fonte: `models/tuning/summary.json` e `trials.csv`.

| Posição | Trial | Camadas | LR | Weight decay | Dropout | Lote | Decaim. | Épocas (melhor) | Perda val. | Acurácia val. | Val. 0,2–0,4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **17** | 256-64 | 0,00196 | 8,18e-4 | 0,2 | 32 | 0,95 | 26 (20) | **0,0719** | 96,75% | 86,75% |
| 2 | 21 | 256-128 | 0,00104 | 7,68e-4 | 0,2 | 32 | 0,95 | 38 (32) | 0,0731 | 96,75% | 87,38% |
| 3 | 11 | 256-64 | 0,00125 | 6,51e-4 | 0,3 | 32 | 0,95 | 28 (22) | 0,0744 | 96,90% | 87,38% |
| 4 | 0 (manual) | 128-64 | 0,001 | 1e-4 | 0 | 64 | 0,95 | 28 (22) | 0,0749 | 96,70% | 86,75% |
| 5 | 19 | 256-64 | 0,000393 | 3,65e-5 | 0 | 64 | 1,0 | 37 (31) | 0,0754 | 96,55% | 86,75% |

<p align="center">
  <img src="models/tuning/search.svg" alt="Resultados da busca aleatória de hiperparâmetros" width="820">
</p>

### 6.5 Interpretação honesta

- **O que pesou:** a **largura da primeira camada** (todos os 4 trials sorteados do top 5 têm 256
  neurônios; os dois piores são os menores modelos, 64-32) e o trio **lote 32 + dropout 0,2–0,3 +
  weight decay ~7e-4**, que aparece junto nos 3 primeiros.
- **O learning rate não tem ótimo nítido** entre 0,0003 e 0,003: o Adam é robusto nessa faixa.
- **As diferenças são pequenas:** a acurácia de validação dos 31 trials vai de 96,15% a 97,15%, a
  mesma ordem do ruído entre seeds (seção 7). A própria **config manual ficou em 4º lugar de 31**:
  ela já era uma boa escolha.
- **O vencedor contra o manual (seed 42):** perda de validação 4% menor (0,0719 contra 0,0749) e
  acurácia de validação praticamente igual (96,75% contra 96,70%).
- **Maldição do vencedor:** o melhor de 31 sorteios tende a ter tido um pouco de sorte. Por isso
  confirmamos com seeds novas, e no teste (seção 7).

---

## 7. Robustez com várias seeds

### 7.1 Por que um único número pode mentir

Treinar de novo com outra seed muda os pesos iniciais, a ordem dos lotes, o aumento de dados e o
dropout. O resultado varia um pouco. Se compararmos duas configurações com uma seed só, a
"vencedora" pode ter só tirado a sorte grande. É como comparar dois jogadores por um único chute a
gol.

### 7.2 Resultado (5 seeds: 1, 2, 3, 4 e 5; mesmos dados)

Média ± desvio-padrão amostral, de `models/seeds/summary.json` e `models/seeds/hand_picked/summary.json`:

| Config | Acurácia teste | Teste 0,2–0,4 | Palpite precoce | Acurácia val. | Perda val. | Épocas |
|---|---|---|---|---|---|---|
| **Final (busca, 256-64)** | 96,35% ± 0,13 | 86,78% ± 0,64 | 21,4% ± 0,4 | **96,84% ± 0,14** | **0,0737 ± 0,0033** | 30 ± 7 |
| Manual (128-64) | **96,62% ± 0,20** | 86,89% ± 1,24 | 21,6% ± 0,5 | 96,59% ± 0,21 | 0,0779 ± 0,0032 | 28 ± 9 |

### 7.3 Interpretação

- Só trocar a seed muda a acurácia de teste em **±0,1 a 0,2 p.p.** Diferenças menores que isso
  **não significam nada**.
- **Na validação, a config da busca vence** nas 5 seeds novas: perda 5% menor (0,0737 contra 0,0779)
  e +0,25 p.p. de acurácia. É o critério que combinamos **antes** da busca, então ela foi mantida.
- **No teste, não há ganho mensurável.** A config manual fica **0,27 p.p. acima** (96,62% contra
  96,35%, ≈ 5 desenhos em 2.000). Isso é menor que o erro amostral de um conjunto de 2.000 desenhos
  (±0,8 p.p.), que o desvio entre seeds não captura, porque os dados são sempre os mesmos.
- **Uma explicação plausível:** um leve **sobreajuste à validação**. A validação foi usada duas
  vezes: no early stopping de cada treino e na escolha entre 31 configurações. Quanto mais
  decisões tomamos com o mesmo conjunto, mais ele deixa de ser "novo" para o modelo.
- **Por que não trocamos para a config manual, já que ela foi melhor no teste?** Porque seria
  escolher pelo teste, exatamente o vazamento que o protocolo existe para evitar. Se trocássemos,
  o 96,62% deixaria de ser uma estimativa honesta (seria "a melhor de duas olhando a prova") e não
  teríamos mais nenhum conjunto intocado para medir o resultado final. A conclusão correta é a
  modesta: **as duas configurações são equivalentes dentro do ruído**; a da busca é um pouco mais
  estável (desvio no teste de 0,13 contra 0,20, e metade na faixa 0,2–0,4).
- O modelo publicado (seed 42, 96,30%) está dentro da faixa esperada para a config.

---

## 8. Ablação: por que cada técnica está aqui

### 8.1 O que é um estudo de ablação

O nome vem da medicina (remover uma parte para ver o que ela fazia). Treinamos a config final
**removendo uma técnica de cada vez**, com os mesmos dados. Se tirar a técnica piora o resultado,
ela estava ajudando; se não muda nada, ela não era necessária **neste problema**. É a resposta
direta à pergunta "por que essa técnica está aqui?". O teste aparece só para reportar; nenhuma
decisão foi tomada com ele.

Variações: no SGD usamos lr 0,01 e momento 0,9 (valores clássicos, sem ajuste); "sem early
stopping" treina as 40 épocas e usa os pesos finais.

### 8.2 Resultados (média de 5 seeds: 42, 1, 2, 3, 4)

Fonte: `models/ablation/multiseed/results.csv`. Δ em pontos percentuais em relação à final.

| Variante | Épocas | Perda val. | Acurácia val. | Val. 0,2–0,4 | Acurácia teste | Teste 0,2–0,4 | Palpite precoce | Δ val. | Δ teste |
|---|---|---|---|---|---|---|---|---|---|
| **Final** | 30 | 0,0724 | 96,84% ± 0,14 | 87,0% | 96,35% ± 0,13 | 86,8% | 21,5% | — | — |
| Sem aumento de dados | 13 | 0,1150 | 95,43% ± 0,45 | 82,2% | 95,01% ± 0,37 | 82,0% | 26,2% | **−1,41** | **−1,34** |
| Sem decaimento do LR | 25 | 0,0803 | 96,60% ± 0,31 | 86,3% | 96,12% ± 0,23 | 85,5% | 22,1% | −0,24 | −0,23 |
| SGD + momento no lugar do Adam | 38 | 0,0780 | 96,84% ± 0,14 | 87,3% | 96,51% ± 0,14 | 86,8% | 21,6% | 0,00 | +0,16 |
| Xavier no lugar de He | 33 | 0,0720 | 96,94% ± 0,18 | 87,6% | 96,48% ± 0,08 | 86,7% | 20,8% | +0,10 | +0,13 |
| Sem dropout | 30 | 0,0733 | 96,74% ± 0,16 | 87,1% | 96,60% ± 0,26 | 87,1% | 21,1% | −0,10 | +0,25 |
| Sem weight decay | 31 | 0,0743 | 96,81% ± 0,22 | 87,0% | 96,43% ± 0,39 | 86,8% | 21,2% | −0,03 | +0,08 |
| Sem early stopping | 40 | 0,0711 | 96,95% ± 0,24 | 87,9% | 96,65% ± 0,28 | 87,4% | 20,7% | +0,11 | +0,28 |

Os 40 treinos levaram 95 s em paralelo (12 threads). A versão de seed única (42) está em
`models/ablation/results.csv`; numa seed só, diferenças de ±0,3 p.p. não dizem nada, por isso a
tabela que vale é esta.

### 8.3 Interpretação

| Técnica | Veredito | Por quê |
|---|---|---|
| Aumento de dados | **Essencial** | Maior efeito de todos, em todas as métricas. Sem ele o modelo decora o treino |
| Decaimento do LR | **Ajuda** | Perda 11% pior e ~0,2 p.p. a menos sem ele |
| Adam (vs. SGD) | Empate na acurácia | Perda de validação 8% menor e convergência mais rápida (30 contra 38 épocas); acurácia igual dentro do ruído |
| He (vs. Xavier) | Neutro | Rede rasa demais para a diferença aparecer |
| Dropout | Neutro | Dentro do ruído |
| Weight decay | Neutro | Dentro do ruído |
| Early stopping | Neutro na acurácia | Economiza ~24% das épocas; fica como seguro barato |

**Por que é plausível que três regularizadores não façam diferença:** regularizar combate o
overfitting. Com aumento de dados, o modelo **quase não sobreajusta**: a acurácia de treino (97,28%,
medida nos dados originais) fica só 0,5 p.p. acima da de validação, e treinar as 40 épocas inteiras
não piora nada. Não adianta pôr um segundo e um
terceiro freio num carro que não está acelerando demais. Uma técnica que não ajudou **é um
resultado válido**: ela nos diz que, aqui, o gargalo não é overfitting, e sim a ambiguidade dos
desenhos muito parciais. Se o modelo crescesse muito ou o aumento fosse removido, esses freios
voltariam a ser importantes.

**Limitação da ablação:** ela remove uma técnica por vez e não mede interações (por exemplo, tirar
dropout **e** weight decay juntos).

---

## 9. Resultados

Todos os números desta seção vêm de [`models/metrics.json`](models/metrics.json) (seed 42).

### 9.1 As métricas, explicadas

| Métrica | O que mede | Pergunta que responde |
|---|---|---|
| **Acurácia** | Acertos ÷ total | "De cada 100 desenhos, quantos o modelo acerta?" |
| **Precisão** (por classe) | Dos que o modelo chamou de "quadrado", quantos eram quadrados | "Quando ele diz quadrado, posso confiar?" |
| **Recall / sensibilidade** (por classe) | Dos quadrados de verdade, quantos ele reconheceu | "Ele deixa quadrados passarem sem perceber?" |
| **F1** | Média harmônica de precisão e recall | Um número só que penaliza quem sacrifica uma pela outra |
| **Matriz de confusão** | Tabela real × previsto | "Ele confunde **o quê** com **o quê**?" |
| **Acurácia por fração desenhada** | Acurácia separada por faixas de completion | "Quão bem ele chuta com o desenho pela metade?" |
| **Palpite precoce** | Ver 9.5 | "A partir de que ponto do desenho o palpite fica certo e para de mudar?" |
| **Perda (entropia cruzada)** | Média de −ln(p da classe certa) | Mede também a **confiança**, não só o acerto |

### 9.2 Visão geral

| Conjunto | Acurácia | Perda |
|---|---|---|
| Treino (dados originais, sem aumento e sem dropout) | 97,28% | 0,0626 |
| Validação | 96,75% | 0,0719 |
| **Teste** (2.000 desenhos, de 20% a 100% completos) | **96,30%** | 0,0952 |
| Teste, só formas completas (613) | **100%** | — |

Treino e validação estão próximos (0,5 p.p.): não há sinal de overfitting.

<p align="center">
  <img src="models/learning_curve.svg" alt="Curva de aprendizado: perda e acurácia de treino e validação por época" width="760">
</p>

> **Por que, na curva, o treino aparece pior que a validação?** As métricas de treino por época são
> medidas nos dados **aumentados e com dropout** (mais difíceis). Nos dados originais, o treino
> fica em 97,28%, acima da validação, como esperado. A linha vertical marca a época 20, a melhor;
> o treino parou seis épocas depois.

### 9.3 Por fração desenhada (teste)

| Fração desenhada | Acurácia | Desenhos |
|---|---|---|
| 20–40% | 87,11% | 357 |
| 40–60% | 95,16% | 372 |
| 60–80% | 97,03% | 337 |
| 80–100% | 100% | 934 |

### 9.4 Por classe e matriz de confusão (teste)

| Classe | Precisão | Recall | F1 | Desenhos |
|---|---|---|---|---|
| Círculo | 0,9940 | 0,9985 | 0,9963 | 667 |
| Quadrado | 0,9355 | 0,9565 | 0,9459 | 667 |
| Triângulo | 0,9599 | 0,9339 | 0,9467 | 666 |

| real \ previsto | Círculo | Quadrado | Triângulo |
|---|---|---|---|
| **Círculo** | 666 | 1 | 0 |
| **Quadrado** | 3 | 638 | 26 |
| **Triângulo** | 1 | 43 | 622 |

<p align="center">
  <img src="models/confusion_matrix.svg" alt="Matriz de confusão no conjunto de teste" width="420">
</p>

Dos 74 erros, **69 são quadrado ↔ triângulo**, quase todos em desenhos muito parciais: o começo dos
dois costuma ser a mesma linha ou o mesmo "L". O círculo quase nunca é confundido, porque curva é
uma pista forte desde o primeiro arco.

### 9.5 Palpite precoce: a métrica que mais importa para a UI

- **Definição:** pegamos cada uma das 613 formas **completas** do teste e a "redesenhamos" em passos
  de 5% (5%, 10%, …, 100%), pedindo um palpite a cada passo, como a UI faz. Para cada forma,
  anotamos a **menor fração a partir da qual o palpite está correto e não muda mais até o fim**.
  Ela mede o momento em que o usuário vê o palpite certo e ele fica.
- **Resultado:** média de **22,2%** do traço (mediana **20%**). Por classe: círculo 16,0%, triângulo
  21,6%, quadrado 28,4%. Nenhuma das 613 formas ficou sem palpite estável.

| Fração desenhada | 10% | 20% | 25% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Acurácia | 41,9% | 68,4% | 76,8% | 87,4% | 93,6% | 96,3% | 96,7% | 98,9% | 99,8% | 100% | 100% |

Com 10% do traço, a acurácia (42%) fica perto do acaso (33%). É o esperado: um arco curto quase não
carrega informação, e o modelo nunca viu desenhos abaixo de 20% no treino.

### 9.6 Quão confiáveis são esses números

Com 2.000 desenhos de teste e acurácia ≈ 96,3%, o **intervalo de confiança de 95%** (aproximação
binomial: `1,96 × √(p(1−p)/n)`) é de **±0,8 p.p.** Ou seja: qualquer configuração que dê entre ~95,5%
e ~97,1% é estatisticamente indistinguível desta. É por isso que tratamos diferenças de décimos como
ruído ao longo deste relatório.

---

## 10. Hardware e desempenho

### 10.1 A máquina

Todos os treinos, testes e medições foram feitos nesta máquina:

| Componente | Especificação |
|---|---|
| CPU | AMD Ryzen 5 5600X (6 núcleos / 12 threads) |
| RAM | 24 GB |
| GPU | AMD Radeon RX 6600 (Navi 23) |
| Armazenamento | SSD NVMe Kingston NV3 1 TB |
| Sistema | Fedora Linux 45 (KDE), kernel 7.3.8 |
| Rust | 1.100.0 |
| Node.js | 22.23.4 |

### 10.2 Tempos medidos

| Operação | Tempo | Observação |
|---|---|---|
| Gerar o dataset (16.000 desenhos, 24 MB) | **0,21 s** | binário release; reproduz o `manifest.json` byte a byte |
| Treino final (26 épocas, early stopping) | **12,3 s** | ≈ 0,47 s por época, 1 thread (`training_seconds` em `metrics.json`) |
| Busca de hiperparâmetros (31 treinos) | **54 s** | 12 threads em paralelo; soma dos tempos dos trials ≈ 552 s (`models/tuning/`) |
| Robustez: 5 seeds | 20 s | 12 threads (`models/seeds/summary.json`); config manual: 12 s |
| Ablação: 8 variantes, seed 42 | 22 s | 12 threads |
| Ablação: 8 variantes × 5 seeds | 95 s | 12 threads |
| Predição no servidor (`latency_ms`) | **0,042 ms** (mediana) | pré-processamento + MLP, círculo de 61 pontos, 20 requisições (mín. 0,038, máx. 0,064 ms) |
| Ida e volta HTTP local (curl → servidor → curl) | 0,68 ms (mediana) | inclui abrir a conexão |
| `cargo test --workspace` (109 testes) | 1,7 s | já compilado, perfil debug |
| `npm test` (Vitest, 115 testes) | ≈ 4 s | |
| Cobertura: `cargo llvm-cov` (ML / backend) e `npm run test:coverage` | 3,5 s / 4,8 s / 3,5 s | |
| E2E Playwright (41 testes) | ≈ 29 s | Chromium, workers em paralelo; assets e binário já compilados (com compilação do zero, ≈ 40 s ou mais) |

### 10.3 Por que treinamos na CPU (e onde a GPU entra)

**A GPU é usada, só que no navegador.** O MediaPipe roda a detecção da mão na **GPU** (delegate GPU,
via WebGL, com fallback para CPU). Essa é, de longe, a parte mais pesada do app: uma rede neural
convolucional processando cada frame da webcam, ~30 vezes por segundo. É exatamente o tipo de
trabalho em que a GPU brilha: muitas operações paralelas sobre imagens, a cada frame.

**Para o nosso treino, a GPU não compensaria.** Os motivos, do mais prático ao mais fundamental:

1. **O modelo é minúsculo.** São ~218 mil parâmetros e imagens de 784 pixels. O treino inteiro leva
   12 s na CPU. Uma GPU brilha quando há **milhões** de operações paralelas por passo; aqui, o custo
   de **copiar** os lotes entre a memória da CPU e a da GPU dominaria o tempo de cálculo. Seria como
   chamar um caminhão de mudança para levar uma mochila.
2. **Sem frameworks de ML, teríamos de escrever os kernels de GPU do zero.** PyTorch e TensorFlow
   trazem prontas as rotinas de GPU (multiplicação de matrizes etc.). Como o enunciado proíbe
   frameworks no núcleo, precisaríamos escrever *compute shaders* de multiplicação de matrizes,
   ReLU, softmax e Adam à mão. É um projeto à parte.
3. **A RX 6600 é AMD.** Não existe CUDA (que é da NVIDIA), e o ROCm (a alternativa da AMD) não
   suporta oficialmente essa placa. Restaria uma API genérica, como Vulkan ou WebGPU, ainda mais
   trabalhosa.
4. **A GPU quebraria a reprodutibilidade byte a byte.** Somas em ponto flutuante dependem da
   ordem: `(a + b) + c` pode diferir de `a + (b + c)` na última casa. Na GPU, milhares de threads
   somam em ordem não determinística, então dois treinos com a mesma seed dariam pesos levemente
   diferentes. Reprodutibilidade é critério de aceitação, e hoje a provamos com um teste
   automatizado.
5. **Na inferência, a GPU não teria o que acelerar.** O palpite custa ~0,04 ms; a latência que o
   usuário sente vem da ida e volta HTTP e do throttle de 120 ms, não do cálculo.

**Onde aproveitamos o hardware, então?** Nas 12 threads da CPU: a busca de hiperparâmetros, a
robustez a seeds e a ablação rodam um treino por thread em paralelo (54 s para 31 treinos, em vez
de ~9 min em sequência). Cada treino continua single-thread e determinístico.

**Quando a GPU valeria a pena:** modelos grandes (milhões ou bilhões de parâmetros), imagens grandes
e redes convolucionais profundas, transformers, ou datasets que não cabem em minutos de CPU. Nesse
cenário, o caminho natural seria um framework com suporte a GPU, fora do escopo de "ML do zero".

---

## 11. Qualidade e testes

### 11.1 A pirâmide de testes

Testes rápidos e numerosos na base, poucos e realistas no topo. Cada camada pega um tipo de erro que
as outras não pegam.

| Camada | Ferramenta | Quantidade | Para que existe |
|---|---|---|---|
| **Unitários de ML** | `cargo test -p shape-ml` | 94 (inclui agrupamento de formas e robustez) | Provar a matemática: gradient check, Adam, invariâncias do `rasterize`, entradas degeneradas (ponto único, NaN, coordenadas gigantes), gerador e splits, early stopping, dropout, busca/ablação com 1 ou várias threads, determinismo byte a byte, CLI |
| **HTTP (backend)** | `cargo test` com `#[laravel::test]` | 30 | Garantir o contrato da API: caminho feliz, `422` para cada regra de validação, limites inclusivos, `503` sem modelo, página Inertia |
| **Componentes e lógica do front** | Vitest (`npm test`) | 115 | Pinça, One Euro, throttle, cancelamento, payload, hooks, componentes, o adaptador do MediaPipe (com mocks) e a página inteira com tracker falso |
| **Ponta a ponta (E2E)** | Playwright (`npm run test:e2e`) | 41 | O app real no Chromium: desenhar com a mão simulada e com o mouse, palpite em tempo real antes de terminar, throttle, perda da mão, erros da API, atalhos, layout mobile |

### 11.2 Cobertura medida (16/12/2026, após as correções da seção 12.3)

Medida após `cargo llvm-cov clean --workspace`:

| Camada | Comando | Linhas | Funções | Regiões / branches |
|---|---|---|---|---|
| `shape-ml` (núcleo de ML) | `cargo llvm-cov -p shape-ml --summary-only` | **99,07%** | — | 98,34% regiões |
| Backend (`shape-guesser`) | `cargo llvm-cov --package shape-guesser --ignore-filename-regex 'crates/' --summary-only` | **95,61%** | 96,55% | 92,71% regiões |
| Frontend | `npm run test:coverage` | **99,31%** | 99,03% | 97,70% branches (99,34% statements) |

A meta era ≥ 90% de linhas em cada camada, e o CI (`.github/workflows/ci.yml`) falha abaixo disso.

**Por que cobertura importa num projeto "do zero":** cada linha de matemática foi escrita à mão. Sem
testes, um erro sutil no backward ou no pré-processamento passaria despercebido e só apareceria como
"o modelo é meio ruim".

### 11.3 O rastreador falso (fake tracker) do E2E

- **O que é:** com `?tracker=fake` na URL, o MediaPipe é trocado por um objeto
  `window.__fakeHand` que **injeta 21 landmarks no mesmo formato do MediaPipe**. Os pontos passam
  exatamente pelo mesmo caminho do rastreador real (pinça, One Euro, lousa, predição).
- **Por que:** um robô de testes não tem mão nem webcam. Sem a costura, não haveria como testar
  automaticamente o fluxo "pinça → desenho → palpite". Com ela, o E2E desenha círculos, quadrados e
  triângulos com uma "mão" programada e verifica o palpite, inclusive antes do fim do traço.
- **Complemento:** um teste usa a **câmera falsa do Chromium** (um vídeo sintético) para garantir
  que o caminho real da câmera inicializa sem quebrar.
- **O que isso NÃO prova:** que uma mão humana de verdade, com a iluminação da sua sala, desenha bem.
  Ver a próxima seção.

---

## 12. Limitações honestas

### 12.1 Validação com mão real (a fazer pelo aluno)

O desenho por pinça foi validado com uma **mão simulada** (rastreador falso injetando landmarks no
formato do MediaPipe) e com a **câmera falsa do Chromium**. Os componentes reais (MediaPipe, pinça,
One Euro) têm testes unitários, mas **o teste manual com uma mão real é o passo final de
validação**. Roteiro sugerido: abrir `http://127.0.0.1:8000`, permitir a câmera, desenhar cada forma
5 vezes com a pinça e anotar abaixo.

| Forma | Tentativas | Acertos (palpite final) | Em que % do traço o palpite ficou certo (estimado) | Observações (luz, distância, tremor, pinça que solta) |
|---|---|---|---|---|
| Círculo | | | | |
| Quadrado | | | | |
| Triângulo | | | | |
| Quadrado girado ~45° (losango, fora da distribuição) | | | | |

### 12.2 Lista de limitações

- **Só dados sintéticos (domain gap).** O gerador imita a pinça (tremor, oscilação, traço quebrado),
  mas não foi calibrado com desenhos reais. Em uso real, espere acurácia **menor** que os 96,30% do
  teste sintético. O teste mede o quanto o modelo aprendeu a distribuição do gerador, não o mundo.
- **Quadrado ↔ triângulo no começo do desenho.** Com 20–40% do traço, os dois costumam ser a mesma
  linha ou o mesmo "L" (87,11% de acurácia nessa faixa; 69 dos 74 erros do teste são essa confusão).
  É ambiguidade real, não defeito do modelo.
- **Não há classe "outro".** Qualquer rabisco (estrela, espiral, letra) recebe um dos três rótulos,
  às vezes com confiança alta, porque o softmax sempre soma 1.
- **Losangos estão fora da distribuição.** Quadrados foram gerados só até ±30°. Um quadrado girado
  45° pode ser chamado de triângulo.
- **Sem informação temporal.** O MLP vê só a imagem acumulada, não a ordem nem a velocidade dos
  pontos.
- **MediaPipe precisa de internet.** O WASM e o modelo vêm de CDN (jsDelivr e Google Storage) no
  primeiro uso. Offline, só mouse/toque funcionam.
- **Latência de rede.** Em localhost a ida e volta é < 1 ms; num servidor remoto, a sensação de tempo
  real depende da rede.
- **Laravel for Rust é beta** (`laravel-rust` 0.3); as APIs podem mudar.
- **Teste com 2.000 desenhos → ±0,8 p.p.** Diferenças de décimos entre configurações não são
  significativas. Os **dados** também são sempre os mesmos (seed 42); só variamos a seed do treino.
- **Busca e ablação limitadas.** 30 trials num espaço pequeno, uma seed por trial; ablação de uma
  técnica por vez, sem interações; SGD sem ajuste próprio de lr.
- **A busca não melhorou o teste.** Ela venceu na validação, mas a config manual ficou 0,27 p.p.
  acima no teste (dentro do ruído; possível leve sobreajuste à validação, seção 7.3).
- **Uma mão, um usuário.** Câmeras 16:9 são recortadas para 4:3 (o cursor usa o mesmo recorte do vídeo
  visível desde a v2).
- **Formas encostadas viram uma só.** O agrupamento (seção 12.3) junta traços a menos de 15% do
  tamanho da forma; duas formas desenhadas quase se tocando são classificadas como um desenho só.
- **Gesto de mão aberta calibrado em landmarks sintéticos.** Os limiares (dedos esticados 1,15×,
  abertura 0,7× a palma) ainda precisam ser conferidos com mãos e câmeras diferentes.

### 12.3 Teste com mão real: diagnóstico e correções (16/12/2026)

**O que o teste real mostrou.** Desenhando com a mão na webcam, o aluno desenhou um quadrado, um
triângulo e um círculo e o app respondeu **"triângulo" para tudo**. Também ficou faltando um jeito
de limpar a lousa sem tirar a mão da frente da câmera.

**Por que não saímos retreinando.** A reação instintiva seria "o modelo é ruim, vamos treinar mais".
Mas o modelo acerta 96–100% no teste sintético; se ele erra na vida real, a primeira pergunta é
**o que chega até ele de diferente**. Retreinar sem saber a causa é chute caro, e pode até piorar.

**Como diagnosticamos: teste de estresse.** Escrevemos um gerador de desenhos "à mão"
**independente** do gerador de treino (outro código, outra seed) e aplicamos, uma de cada vez, as
distorções que uma webcam provoca. É a mesma lógica da ablação (seção 8), só que nas **entradas**
em vez das técnicas. O comando é reproduzível:

```bash
cargo run -p shape-ml --release -- robustness --model models/model.json --out models/robustness.json
```

| Cenário (100 desenhos por classe) | Antes (v1) | Depois (v2) |
|---|---|---|
| Limpo, poucos pontos (16), câmera 16:9, overshoot, 50% desenhado | 100% | 100% |
| Tremor de 6 px | 98,3% | 98,3% |
| Ganchos no início/fim (a pinça fechando) | 99,7% | 99,7% |
| Traço quebrado em 4 (pinça piscando) | 100% | 99,7% |
| **Um risquinho solto longe da forma** | **41,0%** | **100%** |
| **Três formas na mesma lousa** (formas rotuladas certo) | **33,3%** | **100%** |

![Robustez v1 vs v2](models/robustness.svg)

**A causa.** O modelo aguenta bem tremor, ganchos e traço quebrado. O que o derruba são duas
situações em que o **pré-processamento** entrega uma imagem que ele nunca viu:

1. **Risco solto.** O `rasterize` enquadra *todos* os pontos na grade 28×28 (seção 5.1). Um
   "clique" acidental da pinça longe do desenho estica a caixa envolvente, e a forma de verdade
   encolhe para um borrão num canto. Para o modelo, um borrão pequeno parece um triângulo.
2. **Várias formas.** O modelo foi treinado com **uma** forma por imagem. Três formas juntas
   são uma imagem fora da distribuição de treino, e ele respondia sempre "triângulo".

Isso explica exatamente o sintoma do teste real.

**As correções, e por que cada uma.**

| Correção | Onde | Para que serve |
|---|---|---|
| **Agrupamento de traços em formas** (*union-find*): traços cujas caixas ficam a menos de 15% do tamanho do maior deles pertencem à mesma forma | `crates/shape-ml/src/segment.rs` | Cada forma da lousa é classificada **sozinha**, com o mesmo `rasterize` e o mesmo modelo. O palpite principal é o da forma que está sendo desenhada agora |
| **Descarte de ruído**: grupos pequenos (< 20% do maior) ou com < 3 pontos são ignorados, exceto o que está sendo desenhado | `segment.rs` | O risquinho solto não estica mais o enquadramento. A forma atual nunca é descartada, porque ela começa pequena |
| **Anti-flicker da pinça**: traço de mão com menos de 6 px é descartado; se a pinça reabre e fecha em ≤ 150 ms perto do fim do traço, o traço continua | `resources/js/lib/pinch-flicker.ts` | Ataca o ruído na origem, antes de chegar ao servidor |
| **Recorte da câmera 16:9**: o cursor usa o mesmo recorte do vídeo exibido | `resources/js/lib/geometry.ts` | Antes, numa webcam 16:9, a área tracejada não batia com o vídeo e a borda da lousa ficava fora da imagem visível |
| **Gesto "mão aberta" para limpar**: mão espalmada por 1 s, com anel de progresso | `resources/js/lib/palm.ts` | Limpar sem teclado. Pede os 5 dedos esticados e afastados (polegar longe do indicador), então a mão aberta normal entre um traço e outro **não** dispara. O segundo de espera e o anel evitam limpar sem querer |

**Por que corrigir no pipeline e não no modelo.** O problema não era falta de capacidade do modelo
(ele já acerta as formas quando elas chegam limpas), e sim **dados de entrada fora da distribuição**.
Corrigir a entrada resolve a causa e **mantém válidos todos os números das seções 6 a 9**: os pesos
(`models/model.json`) e as métricas são byte a byte os mesmos.

**O compromisso do agrupamento.** A distância de 15% foi escolhida medindo os dois lados:

- Se a folga for **maior** (testamos 2 × 15%), riscos soltos próximos grudam na forma: o risco solto
  fica em 90%.
- Se for **menor**, traços quebrados da mesma forma viram formas separadas.

Com 15%, o risco solto vai a 100% e o custo é 1 traço quebrado em 300 (99,7%). Uma consequência
documentada é que **formas encostadas viram uma só**.

**O que isso ainda não prova.** Os cenários de estresse são **simulações** das distorções que
imaginamos. A medida definitiva continua sendo o roteiro com mão real da seção 12.1. O próximo passo
natural é um modo de coleta: desenhos reais rotulados, usados primeiro para **medir** e só depois,
se necessário, para treinar.

---

## 13. Próximos passos

1. **Coletar desenhos reais** com a pinça (um "modo coleta" na própria app) e medir o domain gap;
   usar esses dados para calibrar o gerador ou para ajuste fino.
2. **Classe "outro"** (ou um limiar de confiança) para rabiscos que não são nenhuma das formas.
3. **Usar a ordem dos pontos:** features de ângulo/curvatura ao longo do traço ou um modelo
   sequencial, que podem resolver parte da ambiguidade quadrado ↔ triângulo.
4. **Uma CNN pequena**, se os dados reais mostrarem que o MLP não basta.
5. **Losangos e mais formas**, ampliando o gerador.
6. **Hospedar o MediaPipe localmente** para funcionar offline.
7. **Um conjunto de validação separado para a busca** (ou validação cruzada), para não usar o mesmo
   conjunto no early stopping e na escolha da configuração.

---

## 14. Referências

- Aurélien Géron. *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3ª ed.
  O'Reilly, 2022. MLP, backpropagation, inicialização, Adam, regularização, early stopping, divisão
  treino/validação/teste e métricas.
- Chip Huyen. *Designing Machine Learning Systems*. O'Reilly, 2022. *Training/serving skew*, dados
  sintéticos e aumento de dados, avaliação por fatias.
- Eli Stevens, Luca Antiga e Thomas Viehmann. *Deep Learning with PyTorch*. Manning, 2020. Referência
  **conceitual** para tensores, laço de treino e camadas; nenhum código PyTorch é usado.
- Diederik P. Kingma e Jimmy Ba. "Adam: A Method for Stochastic Optimization". arXiv 1412.6980, 2014
  (ICLR 2015).
- Ilya Loshchilov e Frank Hutter. "Decoupled Weight Decay Regularization" (AdamW). ICLR 2019.
- Kaiming He, Xiangyu Zhang, Shaoqing Ren e Jian Sun. "Delving Deep into Rectifiers: Surpassing
  Human-Level Performance on ImageNet Classification". ICCV 2015. Inicialização He.
- Xavier Glorot e Yoshua Bengio. "Understanding the difficulty of training deep feedforward neural
  networks". AISTATS 2010. Inicialização Xavier.
- Nitish Srivastava et al. "Dropout: A Simple Way to Prevent Neural Networks from Overfitting".
  JMLR 15, 2014.
- James Bergstra e Yoshua Bengio. "Random Search for Hyper-Parameter Optimization". JMLR 13, 2012.
- Géry Casiez, Nicolas Roussel e Daniel Vogel. "1 € Filter: A Simple Speed-based Low-pass Filter for
  Noisy Input in Interactive Systems". CHI 2012.
- Melissa E. O'Neill. "PCG: A Family of Simple Fast Space-Efficient Statistically Good Algorithms for
  Random Number Generation". 2014.
- MediaPipe Hand Landmarker — documentação do Google AI Edge.
- Laravel for Rust — https://laravel.com/rust/docs
