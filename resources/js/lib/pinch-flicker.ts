import { distance, type Point } from './geometry';
import type { Stroke } from './strokes';

/** Hand strokes shorter than this (logical px) when the pinch opens are pinch flicker, not ink. */
export const MIN_HAND_STROKE_PX = 6;
/** A pinch that re-closes this soon after opening… */
export const REJOIN_MS = 150;
/** …and this close to where the previous stroke ended continues that stroke. */
export const REJOIN_PX = 30;

export interface StrokeRelease {
    stroke: Stroke;
    at: number;
    end: Point;
}

/** Was the last pinch opening just a flicker in the middle of `release.stroke`? */
export function canRejoin(release: StrokeRelease | null, point: Point, at: number): release is StrokeRelease {
    return release !== null && at - release.at <= REJOIN_MS && distance(release.end, point) <= REJOIN_PX;
}
