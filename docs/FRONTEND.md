# Frontend — Shape Guesser

React 19 + TypeScript + Tailwind v4, servido pelo Laravel for Rust via Inertia v3 (toolchain Vite Plus: `vp dev`, `vp build`, `vp check`, `vp test`).
Página única: `resources/js/pages/ShapeGuesser.tsx`, prop `model: ModelInfo | null` (mesmo JSON de `GET /api/model`, ver `docs/CONTRACTS.md`).

## Mapa de módulos

```
resources/js/
├── app.tsx                      bootstrap Inertia (único arquivo fora da cobertura)
├── pages/
│   ├── ShapeGuesser.tsx         composição: trackers → mão → lousa → predição → UI
│   └── Error.tsx                página de erro do Inertia
├── components/
│   ├── BoardCanvas.tsx          <canvas> da lousa + Pointer Events (mouse/toque/caneta)
│   ├── PredictionPanel.tsx      rótulo grande, confiança, "palpite ao vivo", latência, erros, aria-live
│   ├── ProbabilityBars.tsx      barra por classe (role="meter", data-value)
│   ├── ModelCard.tsx            arquitetura, acurácia no teste, parâmetros, palpite estável, acurácia por completude
│   │                            (lê métricas no nível raiz de /api/model; aceita o formato antigo `metrics.*`)
│   ├── TrackerStatus.tsx        carregando / ativo / sem câmera / erro / fake
│   └── PinchIndicator.tsx       sem mão / pinça aberta / pinça fechada + razão
├── hooks/
│   ├── useHandTracker.ts        cria/para o tracker (MediaPipe ou fake) e expõe o status
│   ├── useHandInput.ts          frames → HandCursor → begin/extend/end na lousa; timeout de mão perdida
│   ├── useBoard.ts              envolve BoardModel; dispara redraw e eventos de traço
│   ├── usePrediction.ts         throttle + Predictor → estado da predição
│   ├── useCanvasResolution.ts   backing store = tamanho CSS × devicePixelRatio
│   └── useKeyboardShortcuts.ts  C/Esc limpa, Z (ou Ctrl/⌘+Z) desfaz
├── lib/                         lógica pura, sem React
│   ├── geometry.ts              Point, distância, espelhamento câmera→lousa, cliente→lousa
│   ├── pinch.ts                 razão da pinça + detector com histerese
│   ├── one-euro.ts              filtro One Euro (1D e 2D)
│   ├── hand-cursor.ts           landmarks → cursor suavizado + estado da pinça
│   ├── board-model.ts           traços, traço em andamento, dono (pointer|hand), undo/clear
│   ├── strokes.ts               append com distância mínima, limites do contrato, payload
│   ├── throttle.ts              throttle leading+trailing com flush/cancel
│   ├── api.ts                   POST /api/predict, parse, erros (422/503/rede)
│   ├── predictor.ts             AbortController + número de sequência
│   ├── render.ts                desenho dos dois canvas (lousa e webcam + esqueleto)
│   ├── fake-hand.ts             gera 21 landmarks sintéticos (testes/E2E)
│   └── shapes.ts                classes, rótulos pt-BR, formatação de %
├── tracking/
│   ├── types.ts                 HandFrame, HandTracker, TrackerError, HAND_CONNECTIONS
│   ├── mediapipe-tracker.ts     webcam + HandLandmarker (VIDEO, GPU→CPU, 1 mão)
│   ├── fake-tracker.ts          window.__fakeHand
│   └── index.ts                 escolha do tracker por ?tracker=fake
├── types/model.ts               ModelInfo
└── test/                        setup do Vitest (stub de canvas) + teste de integração da página
```

## Coordenadas

- Toda a lousa vive num espaço **lógico de 640×480** (4:3), independente do tamanho na tela e do `devicePixelRatio`.
  Os pontos enviados ao `/api/predict` estão nesse espaço (arredondados a 0,1 px).
- Os dois canvas têm a mesma proporção 4:3; `useCanvasResolution` ajusta `canvas.width/height` para tamanho CSS × DPR
  e `render.ts` aplica `setTransform` para desenhar em unidades lógicas.
- Ponteiro: `clientToBoard` usa `getBoundingClientRect`. Mão: veja abaixo.

## Algoritmo da pinça

1. `ratio = d(polegar_ponta=4, indicador_ponta=8) / d(pulso=0, mcp_médio=9)`. Dividir pelo tamanho da palma torna a
   medida independente da distância até a câmera.
2. **Histerese**: a pinça **fecha** quando `ratio < 0.35` e só **abre** quando `ratio > 0.50`. Entre os dois limiares
   mantém o estado anterior, evitando tremulação.
3. **Cursor** = ponto médio entre polegar e indicador, em coordenadas normalizadas da câmera.
4. **Espelhamento + área ativa**: `x' = 1 − x` (visão de selfie). Uma margem de 10% (`ACTIVE_MARGIN`) é recortada de cada
   lado e o centro é esticado para 0–1, para alcançar a borda da lousa sem levar a mão à borda da câmera. O retângulo
   tracejado na webcam mostra essa área.
   `lousa_x = clamp((1 − x − 0.1) / 0.8) × 640`, `lousa_y = clamp((y − 0.1) / 0.8) × 480`.
5. **Suavização One Euro** (`minCutoff 1.2 Hz, beta 15, dCutoff 1 Hz`, no espaço normalizado): suave parado, pouco atraso
   em movimentos rápidos. O primeiro ponto passa sem filtro; `dt` é limitado a [1/120 s, 0,25 s].
6. **Ações**: pinça fechada → inicia/estende traço; pinça aberta → encerra traço; **mão ausente por mais de 200 ms**
   (`HAND_LOST_MS`) → encerra o traço, zera o filtro e esconde o cursor. Falhas menores que 200 ms não quebram o traço.
7. Pontos a menos de 1,5 px lógico do anterior são descartados. Só uma fonte por vez é dona do traço em andamento
   (a mão não sequestra um traço do mouse e vice-versa).

## Loop de inferência em tempo real

```
traço cresce ─► throttle(120 ms, leading + trailing) ─► Predictor.request(todos os traços + o atual)
traço termina / desfazer ─► throttle.cancel() + Predictor.request() imediato (palpite final)
limpar ─► throttle.cancel() + Predictor.cancel() + estado inicial
```

- Cada `request` **aborta** a requisição anterior (`AbortController`) e recebe um número de sequência; respostas de
  sequência antiga são ignoradas (protege contra respostas fora de ordem mesmo se o abort não funcionar).
- Payload respeita o contrato: traços vazios removidos, no máximo 64 traços (os mais recentes) e 4096 pontos
  (subamostragem proporcional preservando extremos).
- Headers: `Content-Type: application/json`, `Accept: application/json` (+ `X-XSRF-TOKEN` se o cookie existir).
- Erros: 422 → "O servidor recusou o desenho", 503 → "Modelo indisponível", rede → "Sem conexão com o servidor",
  outros → "Falha no servidor (HTTP n)". O desenho e o último palpite são mantidos.
- Resposta com `label: null` (pouca tinta) mostra "Continue desenhando…".
- O painel mostra latência de ida e volta (medida no navegador) e `latency_ms` do modelo (servidor).
- Acessibilidade: a região `aria-live="polite"` só anuncia o palpite **final** (ao soltar), para não inundar o leitor
  de tela a cada 120 ms.

## MediaPipe

- Pacote `@mediapipe/tasks-vision@1.4.0`, carregado por `import()` dinâmico (chunk separado, não baixado no modo fake).
- WASM: `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm` (a versão é verificada contra
  `node_modules` por teste unitário — ao atualizar o pacote, atualize `MEDIAPIPE_VERSION`).
- Modelo: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`.
- `HandLandmarker` em `runningMode: 'VIDEO'`, `numHands: 1`, delegate `GPU` com fallback para `CPU`.
- Câmera: `getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } })`.
- Falhas: sem `getUserMedia`/permissão negada → status **sem câmera**; falha ao baixar WASM/modelo (offline) → status
  **erro**, o vídeo continua aparecendo. Em ambos os casos a lousa segue funcionando com mouse/toque/caneta.

## Costura de teste: `?tracker=fake`

Com `?tracker=fake` na URL a página **não** acessa câmera nem MediaPipe. O `FakeHandTracker` expõe:

```ts
window.__fakeHand = {
  emit(landmarks: {x:number,y:number,z:number}[] /* 21 pontos, normalizados 0–1, ordem MediaPipe */ | null): void,
  // utilitários (opcionais) que geram 21 landmarks plausíveis:
  landmarksAt(x: number, y: number, pinched: boolean): Landmark[],      // ponto médio da pinça em coords da câmera (não espelhadas)
  landmarksAtBoard(x: number, y: number, pinched: boolean): Landmark[], // cursor cai em (x, y) da lousa lógica 640×480
}
```

- `emit` passa exatamente pelo mesmo pipeline do tracker real (`useHandInput` → `HandCursor` → `BoardModel`).
- `pinched: true` gera razão 0,15 (fechada); `false` gera 0,8 (aberta).
- `emit(null)` = mão sumiu; após 200 ms sem landmarks o traço termina.
- Landmarks inválidos (≠ 21 pontos ou x/y não finitos) lançam `TypeError`.
- Aguarde `[data-testid=tracker-status][data-status=fake]` antes de emitir.
- Por causa do filtro One Euro, o primeiro ponto é exato e os seguintes seguem o alvo com pequeno atraso; para formas
  nítidas emita pontos próximos entre si (ex.: 40+ pontos num círculo).

Exemplo (Playwright):

```ts
await page.goto('/?tracker=fake');
await expect(page.getByTestId('tracker-status')).toHaveAttribute('data-status', 'fake');
await page.evaluate(() => {
  const h = window.__fakeHand!;
  for (let i = 0; i <= 48; i++) {
    const a = (i / 48) * 2 * Math.PI;
    h.emit(h.landmarksAtBoard(320 + 150 * Math.cos(a), 240 + 150 * Math.sin(a), true));
  }
  h.emit(h.landmarksAtBoard(320, 240, false)); // abre a pinça → palpite final
});
```

## `data-testid` e atributos

| test id | atributos / conteúdo |
|---|---|
| `webcam-canvas` | `data-mode="mediapipe / fake"` |
| `board-canvas` | `data-strokes` (traços concluídos), `data-points` (inclui o traço atual), `data-drawing="true / false"`, `data-cursor="x,y"` (lógico) ou vazio |
| `prediction-label` | texto pt-BR (`Círculo`, `Quadrado`, `Triângulo`, `Desenhe algo…`, `Continue desenhando…`), `data-label="circle / square / triangle / none"` |
| `prediction-confidence` | texto `91%`, `data-value="0.9100"` |
| `prob-circle`, `prob-square`, `prob-triangle` | `data-value` (0–1, 4 casas), texto com `%` |
| `clear-button` | sempre habilitado |
| `undo-button` | desabilitado sem tinta |
| `tracker-status` | texto `carregando / ativo / sem câmera / erro / fake`, `data-status="loading / active / no-camera / error / fake"` |
| `pinch-indicator` | `data-state="none / open / closed"`, `data-ratio` |
| `live-indicator` | `data-live="true / false"` ("palpite ao vivo") |
| `prediction-latency`, `prediction-error`, `tracker-message`, `model-card` | informativos |

Atalhos: `C` ou `Esc` limpam; `Z` (ou Ctrl/⌘+Z) desfaz (ignorados dentro de campos de texto).

## Testes

```sh
npm test                 # vp test (Vitest 5 embutido no Vite Plus, ambiente jsdom)
npm run test:coverage    # cobertura v8; limites: linhas/funções/statements 90%, branches 85%
npm run types:check
npm run check            # lint + format (denyWarnings)
npm run build
```

- Configuração no bloco `test` de `vite.config.ts`; setup em `resources/js/test/setup.ts` (stub de `getContext` que
  registra chamadas, pois o jsdom não tem canvas).
- O adaptador MediaPipe é testado com `@mediapipe/tasks-vision` e `getUserMedia` mockados (GPU→CPU, câmera negada,
  modelo offline, parada durante carregamento).
- `resources/js/test/ShapeGuesser.test.tsx` exercita a página inteira com o tracker fake, ponteiro, teclado e `fetch`
  mockado (fica fora de `pages/` para não entrar no bundle do Inertia).
- Excluído da cobertura: apenas `resources/js/app.tsx` (bootstrap).

## Limitações conhecidas

- O tracker real depende de internet para baixar WASM e modelo (CDN/Google Storage); sem rede, só mouse/toque.
- Só uma mão é rastreada; sem detecção de qual mão.
- Com câmeras 16:9 o vídeo é recortado (cover) para caber no canvas 4:3; o mapeamento para a lousa usa o quadro inteiro
  da câmera, então o retângulo tracejado é aproximado nesse caso.
- O canvas não é desenhável por teclado; a alternativa acessível é mouse/toque/caneta.
