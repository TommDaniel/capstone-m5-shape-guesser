import { formatPercent, SHAPE_LABELS, SHAPES, type Shape } from '@/lib/shapes';

export function ProbabilityBars({
    probabilities,
    leader,
}: {
    probabilities: Record<Shape, number> | null;
    leader: Shape | null;
}) {
    return (
        <ul className="grid gap-3" aria-label="Probabilidade por classe">
            {SHAPES.map((shape) => {
                const value = probabilities?.[shape] ?? 0;
                const lead = shape === leader;
                return (
                    <li
                        key={shape}
                        data-testid={`prob-${shape}`}
                        data-value={value.toFixed(4)}
                        className="grid grid-cols-[6.5rem_1fr_4rem] items-center gap-4"
                    >
                        <span className={lead ? 'font-medium text-ink' : 'text-graphite'}>{SHAPE_LABELS[shape]}</span>
                        <span
                            role="meter"
                            aria-label={`Probabilidade de ${SHAPE_LABELS[shape]}`}
                            aria-valuemin={0}
                            aria-valuemax={100}
                            aria-valuenow={Math.round(value * 100)}
                            className="scale relative h-3 border-b border-ink/70"
                        >
                            <span
                                className={`absolute inset-y-0 left-0 motion-safe:transition-[width] motion-safe:duration-200 motion-safe:ease-out ${
                                    lead ? 'bg-accent' : 'bg-ink/80'
                                }`}
                                style={{ width: `${Math.min(100, Math.max(0, value * 100))}%` }}
                            />
                        </span>
                        <span className="text-right font-mono text-sm tabular-nums text-ink">
                            {formatPercent(value, 1)}
                        </span>
                    </li>
                );
            })}
        </ul>
    );
}
