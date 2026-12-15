import { distance, midpoint, type Point } from './geometry';

export const LANDMARK = {
    WRIST: 0,
    THUMB_TIP: 4,
    INDEX_TIP: 8,
    MIDDLE_MCP: 9,
} as const;

/** Pinch closes below this ratio… */
export const PINCH_CLOSE = 0.35;
/** …and only reopens above this one (hysteresis avoids flicker around a single threshold). */
export const PINCH_OPEN = 0.5;

/**
 * Scale-invariant pinch ratio: thumb↔index distance divided by the palm size (wrist↔middle MCP).
 * Returns null when the landmarks are incomplete or degenerate.
 */
export function pinchRatio(landmarks: readonly Point[]): number | null {
    if (landmarks.length < 21) {
        return null;
    }
    const palm = distance(landmarks[LANDMARK.WRIST], landmarks[LANDMARK.MIDDLE_MCP]);
    if (!Number.isFinite(palm) || palm < 1e-6) {
        return null;
    }
    return distance(landmarks[LANDMARK.THUMB_TIP], landmarks[LANDMARK.INDEX_TIP]) / palm;
}

/** Raw (camera-space) cursor: midpoint between the thumb tip and the index tip. */
export function pinchPoint(landmarks: readonly Point[]): Point {
    return midpoint(landmarks[LANDMARK.THUMB_TIP], landmarks[LANDMARK.INDEX_TIP]);
}

export class PinchDetector {
    private closed = false;

    constructor(
        private readonly close = PINCH_CLOSE,
        private readonly open = PINCH_OPEN,
    ) {}

    get isClosed(): boolean {
        return this.closed;
    }

    update(ratio: number | null): boolean {
        if (ratio === null) {
            this.closed = false;
        } else if (this.closed) {
            this.closed = ratio <= this.open;
        } else {
            this.closed = ratio < this.close;
        }
        return this.closed;
    }

    reset(): void {
        this.closed = false;
    }
}
