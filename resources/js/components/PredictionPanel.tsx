import type { PredictionState } from '@/hooks/usePrediction';
import type { BoardShape } from '@/lib/api';
import { EMPTY_LABEL, formatPercent, SHAPE_LABELS } from '@/lib/shapes';
import { ProbabilityBars } from './ProbabilityBars';

export const KEEP_DRAWING_LABEL = 'Continue desenhando…';

function formatMs(value: number): string {
    return value < 10 ? value.toFixed(2).replace('.', ',') : Math.round(value).toString();
}

export function PredictionPanel({
    prediction,
    hasInk,
    isDrawing,
}: {
    prediction: PredictionState;
    hasInk: boolean;
    isDrawing: boolean;
}) {
    const result = hasInk ? prediction.result : null;
    const label = result?.label ?? null;
    const text = label ? SHAPE_LABELS[label] : result ? KEEP_DRAWING_LABEL : EMPTY_LABEL;
    const confidence = label ? (result?.confidence ?? 0) : 0;
    const live = isDrawing && hasInk;
    const announce = !live && label ? `Palpite: ${text}, ${formatPercent(confidence)} de confiança.` : '';

    return (
        <section aria-labelledby="palpite-titulo" className="grid gap-6">
            <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
                <h2 id="palpite-titulo" className="font-serif text-2xl text-ink">
                    Palpite
                </h2>
                <p
                    data-testid="live-indicator"
                    data-live={live}
                    className={`flex items-center gap-2 text-sm ${live ? 'text-accent' : 'invisible'}`}
                    aria-hidden={!live}
                >
                    <span className="inline-block size-2 rounded-full bg-accent motion-safe:animate-pulse" />
                    palpite ao vivo
                </p>
            </div>

            <div className="flex flex-wrap items-end gap-x-8 gap-y-2">
                <p
                    data-testid="prediction-label"
                    data-label={label ?? 'none'}
                    className={`font-serif leading-[0.9] tracking-tight ${
                        label ? 'text-7xl text-ink sm:text-8xl' : 'text-5xl text-graphite italic sm:text-6xl'
                    }`}
                >
                    {text}
                </p>
                <p className="pb-2 text-graphite">
                    <span
                        data-testid="prediction-confidence"
                        data-value={confidence.toFixed(4)}
                        className="font-mono text-2xl tabular-nums text-ink"
                    >
                        {formatPercent(confidence)}
                    </span>{' '}
                    de confiança
                </p>
            </div>

            <ProbabilityBars probabilities={result?.probabilities ?? null} leader={label} />

            <div className="flex min-h-6 flex-wrap items-center gap-x-6 gap-y-1 text-sm text-graphite">
                {hasInk && prediction.roundTripMs !== null && (
                    <p data-testid="prediction-latency">
                        <span className="font-mono tabular-nums text-ink">{formatMs(prediction.roundTripMs)} ms</span>{' '}
                        ida e volta
                        {result?.latencyMs != null && (
                            <>
                                {', '}
                                <span className="font-mono tabular-nums text-ink">
                                    {formatMs(result.latencyMs)} ms
                                </span>{' '}
                                no modelo
                            </>
                        )}
                    </p>
                )}
                {hasInk && result && <p className="font-mono tabular-nums">{result.points} pontos</p>}
                {prediction.error && (
                    <p data-testid="prediction-error" role="alert" className="text-danger">
                        {prediction.error}
                    </p>
                )}
            </div>

            <BoardShapes shapes={result?.shapes ?? []} />

            <p className="sr-only" aria-live="polite">
                {announce}
            </p>
        </section>
    );
}

function BoardShapes({ shapes }: { shapes: readonly BoardShape[] }) {
    return (
        <div className="grid gap-2 border-t border-rule pt-4">
            <h3 className="text-sm font-medium tracking-wide text-graphite uppercase">Formas na lousa</h3>
            <ol data-testid="board-shapes" data-count={shapes.length} className="grid gap-1">
                {shapes.map((shape, i) => (
                    <li
                        key={i}
                        data-testid={`board-shape-${i}`}
                        data-label={shape.label ?? 'none'}
                        data-current={shape.current}
                        className={`flex items-baseline gap-3 ${shape.current ? 'text-ink' : 'text-graphite'}`}
                    >
                        <span className="w-5 font-mono text-xs tabular-nums">{i + 1}.</span>
                        <span className={shape.current ? 'font-medium' : ''}>
                            {shape.label ? SHAPE_LABELS[shape.label] : KEEP_DRAWING_LABEL}
                        </span>
                        {shape.label && (
                            <span className="font-mono text-sm tabular-nums">{formatPercent(shape.confidence)}</span>
                        )}
                        {shape.current && <span className="text-xs text-accent">atual</span>}
                    </li>
                ))}
            </ol>
            {shapes.length === 0 && <p className="text-sm text-graphite italic">Nenhuma forma ainda.</p>}
        </div>
    );
}
