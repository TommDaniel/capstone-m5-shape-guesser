const RADIUS = 15;
const CIRCUMFERENCE = 2 * Math.PI * RADIUS;

/** Ring that fills while the open palm is held; full ring = board cleared. Hidden at 0. */
export function PalmClearIndicator({ progress }: { progress: number }) {
    const active = progress > 0;
    return (
        <div
            data-testid="palm-clear-progress"
            data-progress={progress}
            role="progressbar"
            aria-label="Mão aberta: limpando a lousa"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(progress * 100)}
            aria-hidden={!active}
            className={`pointer-events-none absolute top-3 right-3 flex items-center gap-2 bg-ink/85 py-1.5 pr-3 pl-1.5 text-sm text-paper ${
                active ? '' : 'invisible'
            }`}
        >
            <svg aria-hidden="true" viewBox="0 0 36 36" className="size-8 -rotate-90">
                <circle cx="18" cy="18" r={RADIUS} fill="none" strokeWidth="3" className="stroke-paper/25" />
                <circle
                    cx="18"
                    cy="18"
                    r={RADIUS}
                    fill="none"
                    strokeWidth="3"
                    strokeDasharray={CIRCUMFERENCE}
                    strokeDashoffset={CIRCUMFERENCE * (1 - progress)}
                    className="stroke-accent"
                />
            </svg>
            Mão aberta: limpando…
        </div>
    );
}
