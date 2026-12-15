import type { Point } from './geometry';

export interface OneEuroOptions {
    /** Minimum cutoff frequency (Hz): lower = smoother at rest, more lag. */
    minCutoff: number;
    /** Speed coefficient: higher = less lag on fast movements. */
    beta: number;
    /** Cutoff for the derivative filter (Hz). */
    dCutoff: number;
}

export const DEFAULT_ONE_EURO: OneEuroOptions = { minCutoff: 1.2, beta: 15, dCutoff: 1 };

/** dt is clamped so bursts of frames with identical timestamps (or long pauses) stay well-behaved. */
const MIN_DT = 1 / 120;
const MAX_DT = 0.25;

function smoothingFactor(dt: number, cutoff: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
}

/** One Euro filter (Casiez, Roussel & Vogel, CHI 2012) for a single scalar signal. */
export class OneEuroFilter {
    private prevValue: number | null = null;
    private prevDerivative = 0;
    private prevTime = 0;

    constructor(private readonly options: OneEuroOptions = DEFAULT_ONE_EURO) {}

    filter(value: number, timeMs: number): number {
        if (this.prevValue === null) {
            this.prevValue = value;
            this.prevTime = timeMs;
            return value;
        }
        const rawDt = (timeMs - this.prevTime) / 1000;
        const dt = Math.min(MAX_DT, Math.max(MIN_DT, Number.isFinite(rawDt) ? rawDt : MIN_DT));
        this.prevTime = timeMs;

        const derivative = (value - this.prevValue) / dt;
        const aD = smoothingFactor(dt, this.options.dCutoff);
        const smoothedDerivative = aD * derivative + (1 - aD) * this.prevDerivative;

        const cutoff = this.options.minCutoff + this.options.beta * Math.abs(smoothedDerivative);
        const a = smoothingFactor(dt, cutoff);
        const result = a * value + (1 - a) * this.prevValue;

        this.prevValue = result;
        this.prevDerivative = smoothedDerivative;
        return result;
    }

    reset(): void {
        this.prevValue = null;
        this.prevDerivative = 0;
    }
}

export class OneEuroFilter2D {
    private readonly fx: OneEuroFilter;
    private readonly fy: OneEuroFilter;

    constructor(options: OneEuroOptions = DEFAULT_ONE_EURO) {
        this.fx = new OneEuroFilter(options);
        this.fy = new OneEuroFilter(options);
    }

    filter(point: Point, timeMs: number): Point {
        return { x: this.fx.filter(point.x, timeMs), y: this.fy.filter(point.y, timeMs) };
    }

    reset(): void {
        this.fx.reset();
        this.fy.reset();
    }
}
