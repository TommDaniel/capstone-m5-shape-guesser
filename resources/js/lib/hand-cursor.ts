import { cameraToBoard, cameraToView, VIEW_ASPECT, type Point } from './geometry';
import { DEFAULT_ONE_EURO, OneEuroFilter2D, type OneEuroOptions } from './one-euro';
import { PinchDetector, pinchPoint, pinchRatio, PINCH_CLOSE, PINCH_OPEN } from './pinch';

/** Fraction of the camera frame trimmed on each side before mapping to the board. */
export const ACTIVE_MARGIN = 0.1;
/** Hand missing for longer than this ends the current stroke. */
export const HAND_LOST_MS = 200;

export interface HandCursorState {
    /** Smoothed cursor in normalized board coordinates (0–1, already mirrored). */
    cursor: Point;
    ratio: number | null;
    pinched: boolean;
}

export interface HandCursorOptions {
    margin?: number;
    filter?: OneEuroOptions;
    close?: number;
    open?: number;
}

/** Turns raw hand landmarks into a smoothed board cursor + pinch state. Shared by every tracker. */
export class HandCursor {
    private readonly filter: OneEuroFilter2D;
    private readonly detector: PinchDetector;
    private readonly margin: number;

    constructor(options: HandCursorOptions = {}) {
        this.margin = options.margin ?? ACTIVE_MARGIN;
        this.filter = new OneEuroFilter2D(options.filter ?? DEFAULT_ONE_EURO);
        this.detector = new PinchDetector(options.close ?? PINCH_CLOSE, options.open ?? PINCH_OPEN);
    }

    /** `aspect` is the camera frame's width/height (the cursor is mapped through the same cover crop). */
    update(landmarks: readonly Point[], timeMs: number, aspect = VIEW_ASPECT): HandCursorState {
        const ratio = pinchRatio(landmarks);
        const pinched = this.detector.update(ratio);
        const target = cameraToBoard(cameraToView(pinchPoint(landmarks), aspect), this.margin);
        return { cursor: this.filter.filter(target, timeMs), ratio, pinched };
    }

    reset(): void {
        this.filter.reset();
        this.detector.reset();
    }
}
