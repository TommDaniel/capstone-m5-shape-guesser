import type { PinchState } from '@/hooks/useHandInput';

const TEXT: Record<PinchState, string> = {
    none: 'mão não detectada',
    open: 'pinça aberta',
    closed: 'pinça fechada, desenhando',
};

export function PinchIndicator({ state, ratio }: { state: PinchState; ratio: number | null }) {
    return (
        <p
            data-testid="pinch-indicator"
            data-state={state}
            data-ratio={ratio ?? ''}
            className="flex items-center gap-2 text-sm text-graphite"
        >
            <svg aria-hidden="true" viewBox="0 0 20 20" className="size-4 shrink-0">
                {state === 'closed' ? (
                    <circle cx="10" cy="10" r="5" className="fill-accent" />
                ) : (
                    <circle
                        cx="10"
                        cy="10"
                        r="7"
                        fill="none"
                        strokeWidth="2"
                        strokeDasharray={state === 'none' ? '3 3' : undefined}
                        className={state === 'none' ? 'stroke-graphite' : 'stroke-accent'}
                    />
                )}
            </svg>
            <span>{TEXT[state]}</span>
            {ratio !== null && <span className="font-mono text-xs tabular-nums">razão {ratio.toFixed(2)}</span>}
        </p>
    );
}
