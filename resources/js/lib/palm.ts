import { distance, type Point } from './geometry';
import { LANDMARK, pinchRatio } from './pinch';

/** [tip, inner joint] per finger: thumb tip vs thumb MCP, the others tip vs PIP. */
const FINGERS: ReadonlyArray<readonly [number, number]> = [
    [4, 2],
    [8, 6],
    [12, 10],
    [16, 14],
    [20, 18],
];
const PINKY_TIP = 20;

/** A finger counts as extended when its tip is this much farther from the wrist than its inner joint. */
export const EXTENDED_MARGIN = 1.15;
/** Thumb–index ratio above this means the thumb is spread away (a relaxed open pinch sits around 0.8). */
export const PALM_THUMB_RATIO = 1.0;
/** Index tip ↔ pinky tip, over palm size: fingers fanned out rather than held together. */
export const PALM_SPREAD = 0.7;
/** How long the open palm must be held to clear the board. */
export const PALM_HOLD_MS = 1000;

/** Open palm: all five fingers extended, thumb spread from the index and the fingers fanned out. */
export function isOpenPalm(landmarks: readonly Point[]): boolean {
    const ratio = pinchRatio(landmarks);
    if (ratio === null || ratio <= PALM_THUMB_RATIO) {
        return false;
    }
    const wrist = landmarks[LANDMARK.WRIST];
    const extended = FINGERS.every(
        ([tip, joint]) => distance(wrist, landmarks[tip]) > distance(wrist, landmarks[joint]) * EXTENDED_MARGIN,
    );
    if (!extended) {
        return false;
    }
    const palm = distance(wrist, landmarks[LANDMARK.MIDDLE_MCP]);
    return distance(landmarks[LANDMARK.INDEX_TIP], landmarks[PINKY_TIP]) / palm > PALM_SPREAD;
}

export interface PalmHoldState {
    /** 0–1 while the palm is being held; 0 otherwise (also right after firing). */
    progress: number;
    /** True on the single frame the hold completes. */
    fired: boolean;
}

/**
 * Hold-to-confirm for the open palm gesture. Fires once per hold and only re-arms after the palm is
 * released (or the hand is lost → `reset`), so keeping the hand open does not clear the board again.
 */
export class PalmHold {
    private since: number | null = null;
    private spent = false;

    constructor(private readonly holdMs = PALM_HOLD_MS) {}

    update(palm: boolean, timeMs: number): PalmHoldState {
        if (!palm) {
            this.reset();
            return { progress: 0, fired: false };
        }
        if (this.spent) {
            return { progress: 0, fired: false };
        }
        this.since ??= timeMs;
        const progress = Math.min(1, (timeMs - this.since) / this.holdMs);
        if (progress < 1) {
            return { progress, fired: false };
        }
        this.spent = true;
        return { progress: 0, fired: true };
    }

    reset(): void {
        this.since = null;
        this.spent = false;
    }
}
