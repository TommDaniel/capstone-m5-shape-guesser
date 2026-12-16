import { Head } from '@inertiajs/react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { BoardCanvas } from '@/components/BoardCanvas';
import { ModelCard } from '@/components/ModelCard';
import { PalmClearIndicator } from '@/components/PalmClearIndicator';
import { PinchIndicator } from '@/components/PinchIndicator';
import { PredictionPanel } from '@/components/PredictionPanel';
import { TrackerStatus } from '@/components/TrackerStatus';
import { useBoard } from '@/hooks/useBoard';
import { useCanvasResolution } from '@/hooks/useCanvasResolution';
import { useHandInput, type HandView } from '@/hooks/useHandInput';
import { useHandTracker } from '@/hooks/useHandTracker';
import { useKeyboardShortcuts } from '@/hooks/useKeyboardShortcuts';
import { usePrediction } from '@/hooks/usePrediction';
import type { BoardShape } from '@/lib/api';
import type { Point } from '@/lib/geometry';
import { ACTIVE_MARGIN } from '@/lib/hand-cursor';
import { drawBoard, drawWebcam } from '@/lib/render';
import { trackerModeFromSearch, type TrackerMode } from '@/tracking';
import type { HandTracker, TrackerStatus as Status } from '@/tracking/types';
import type { ModelInfo } from '@/types/model';

const PLACEHOLDER: Record<Status, string> = {
    loading: 'Abrindo a câmera…',
    active: '',
    'no-camera': 'Sem câmera',
    error: 'Câmera sem rastreamento',
    fake: 'Rastreador simulado',
};

const TRACKER_HELP: Partial<Record<Status, string>> = {
    'no-camera':
        'Não foi possível usar a câmera. Libere o acesso no navegador e recarregue a página, ou desenhe com o mouse, o dedo ou a caneta na lousa.',
    error: 'O rastreamento de mão não carregou (o modelo vem da internet). A lousa continua funcionando com mouse, toque ou caneta.',
};

function initialMode(): TrackerMode {
    return typeof window === 'undefined' ? 'mediapipe' : trackerModeFromSearch(window.location.search);
}

export default function ShapeGuesser({ model }: { model: ModelInfo | null }) {
    const [mode] = useState(initialMode);
    const boardCanvas = useRef<HTMLCanvasElement>(null);
    const webcamCanvas = useRef<HTMLCanvasElement>(null);
    const cursorRef = useRef<(Point & { pinched: boolean }) | null>(null);
    const handRef = useRef<HandView>({ landmarks: null, pinched: false });
    const trackerRef = useRef<HandTracker | null>(null);
    const statusRef = useRef<Status>(mode === 'fake' ? 'fake' : 'loading');
    const shapesRef = useRef<readonly BoardShape[]>([]);

    const prediction = usePrediction();
    const redrawBoardRef = useRef<() => void>(() => {});

    const board = useBoard({
        onChange: () => redrawBoardRef.current(),
        onStrokeProgress: prediction.schedule,
        onStrokeEnd: prediction.finalize,
        onEdit: (strokes) => (strokes.length > 0 ? prediction.finalize(strokes) : prediction.reset()),
    });

    const redrawBoard = useCallback(() => {
        const canvas = boardCanvas.current;
        const ctx = canvas?.getContext('2d');
        if (!canvas || !ctx) {
            return;
        }
        drawBoard(
            ctx,
            {
                strokes: board.model.strokes,
                current: board.model.current,
                cursor: cursorRef.current,
                shapes: shapesRef.current,
            },
            canvas.width,
            canvas.height,
        );
        canvas.dataset.strokes = String(board.model.strokes.length);
        canvas.dataset.points = String(board.model.pointCount);
        canvas.dataset.drawing = String(board.model.isDrawing);
        const cursor = cursorRef.current;
        canvas.dataset.cursor = cursor ? `${cursor.x.toFixed(1)},${cursor.y.toFixed(1)}` : '';
    }, [board.model]);
    redrawBoardRef.current = redrawBoard;

    const redrawWebcam = useCallback(() => {
        const canvas = webcamCanvas.current;
        const ctx = canvas?.getContext('2d');
        if (!canvas || !ctx) {
            return;
        }
        drawWebcam(
            ctx,
            {
                video: trackerRef.current?.video ?? null,
                landmarks: handRef.current.landmarks,
                pinched: handRef.current.pinched,
                placeholder: PLACEHOLDER[statusRef.current],
                margin: ACTIVE_MARGIN,
            },
            canvas.width,
            canvas.height,
        );
    }, []);

    const hand = useHandInput(board, {
        onCursor: (cursor) => {
            cursorRef.current = cursor;
            redrawBoard();
        },
        onHand: (view) => {
            handRef.current = view;
            redrawWebcam();
        },
        onPalmClear: board.clear,
    });

    const tracker = useHandTracker(mode, hand.handleFrame);
    useEffect(() => {
        trackerRef.current = tracker.tracker;
        statusRef.current = tracker.status;
        redrawWebcam();
    }, [tracker, redrawWebcam]);

    useCanvasResolution(boardCanvas, redrawBoard);
    useCanvasResolution(webcamCanvas, redrawWebcam);
    useKeyboardShortcuts({ onClear: board.clear, onUndo: board.undo });

    const hasInk = board.strokeCount > 0 || board.isDrawing;
    const help = TRACKER_HELP[tracker.status];

    const shapes = hasInk ? (prediction.result?.shapes ?? null) : null;
    useEffect(() => {
        shapesRef.current = shapes ?? [];
        redrawBoard();
    }, [shapes, redrawBoard]);

    return (
        <>
            <Head title="Que forma é essa?" />
            <div className="min-h-screen bg-paper text-ink">
                <main className="mx-auto grid max-w-[84rem] gap-10 px-5 py-10 sm:px-8 lg:py-14">
                    <header className="grid gap-6 border-b border-ink pb-8 lg:grid-cols-[1fr_auto] lg:items-end">
                        <div className="grid max-w-[44rem] gap-4">
                            <h1 className="font-serif text-5xl leading-[0.95] tracking-tight sm:text-7xl">
                                Que forma é essa?
                            </h1>
                            <p className="text-lg leading-relaxed text-graphite">
                                Junte o polegar e o indicador diante da câmera para riscar a lousa, ou desenhe com o
                                mouse. Um classificador treinado do zero tenta adivinhar círculo, quadrado ou triângulo
                                antes de você terminar.
                            </p>
                        </div>
                        <div className="grid gap-1 lg:justify-items-end">
                            <TrackerStatus status={tracker.status} />
                            <PinchIndicator state={hand.pinch} ratio={hand.ratio} />
                        </div>
                    </header>

                    <div className="grid gap-8 md:grid-cols-2">
                        <figure className="grid content-start gap-3">
                            <div className="overflow-hidden bg-ink ring-1 ring-ink">
                                <canvas
                                    ref={webcamCanvas}
                                    data-testid="webcam-canvas"
                                    data-mode={mode}
                                    role="img"
                                    aria-label="Imagem espelhada da câmera com os pontos da mão detectados."
                                    className="block aspect-[4/3] w-full"
                                />
                            </div>
                            <figcaption className="text-sm leading-relaxed text-graphite">
                                <span className="font-serif text-base text-ink italic">Fig. 1</span> Câmera espelhada. O
                                retângulo tracejado é a área que alcança a lousa inteira.
                            </figcaption>
                            {help && (
                                <p
                                    data-testid="tracker-message"
                                    role="alert"
                                    className="border-l-2 border-danger pl-3 text-sm text-ink"
                                >
                                    {help}
                                </p>
                            )}
                        </figure>

                        <figure className="grid content-start gap-3">
                            <div className="relative ring-1 ring-ink">
                                <BoardCanvas canvasRef={boardCanvas} board={board} />
                                <PalmClearIndicator progress={hand.palmProgress} />
                            </div>
                            <figcaption className="flex flex-wrap items-start justify-between gap-x-6 gap-y-3 text-sm leading-relaxed text-graphite">
                                <span className="max-w-[26rem]">
                                    <span className="font-serif text-base text-ink italic">Fig. 2</span> Lousa. Pinça
                                    fechada risca, pinça aberta levanta a caneta, mão espalmada por 1 s limpa tudo.
                                </span>
                                <span className="flex gap-2">
                                    <button
                                        type="button"
                                        data-testid="undo-button"
                                        onClick={board.undo}
                                        disabled={!hasInk}
                                        className="btn"
                                    >
                                        Desfazer <kbd>Z</kbd>
                                    </button>
                                    <button
                                        type="button"
                                        data-testid="clear-button"
                                        onClick={board.clear}
                                        className="btn btn-primary"
                                    >
                                        Limpar lousa <kbd>C</kbd>
                                    </button>
                                </span>
                            </figcaption>
                        </figure>
                    </div>

                    <div className="grid gap-10 border-t border-ink pt-8 lg:grid-cols-[1fr_18rem] lg:gap-16">
                        <PredictionPanel prediction={prediction} hasInk={hasInk} isDrawing={board.isDrawing} />
                        <div className="grid content-start gap-8 lg:border-l lg:border-rule lg:pl-8">
                            <ModelCard model={model} />
                            <p className="text-sm leading-relaxed text-graphite">
                                Atalhos: <kbd>C</kbd> ou <kbd>Esc</kbd> limpa a lousa, <kbd>Z</kbd> desfaz o último
                                traço. Gesto: mostre a mão aberta, dedos afastados, por 1 segundo para limpar.
                            </p>
                        </div>
                    </div>
                </main>
            </div>
        </>
    );
}
