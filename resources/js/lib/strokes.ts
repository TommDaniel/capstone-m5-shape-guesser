import { distance, type Point } from './geometry';

export type Stroke = Point[];

/** Limits from the /api/predict contract. */
export const MAX_STROKES = 64;
export const MAX_POINTS = 4096;
/** Points closer than this (logical px) to the previous one are dropped. */
export const MIN_POINT_DISTANCE = 1.5;

/** Returns true when the point was appended. */
export function appendPoint(stroke: Stroke, point: Point, minDistance = MIN_POINT_DISTANCE): boolean {
    const last = stroke[stroke.length - 1];
    if (last && distance(last, point) < minDistance) {
        return false;
    }
    stroke.push({ x: point.x, y: point.y });
    return true;
}

export function countPoints(strokes: readonly Stroke[]): number {
    return strokes.reduce((total, stroke) => total + stroke.length, 0);
}

function round(value: number): number {
    return Math.round(value * 10) / 10;
}

/** Evenly subsamples a stroke down to `target` points, always keeping both endpoints. */
export function downsample(stroke: Stroke, target: number): Stroke {
    if (stroke.length <= target) {
        return stroke;
    }
    if (target <= 1) {
        return [stroke[0]];
    }
    const step = (stroke.length - 1) / (target - 1);
    return Array.from({ length: target }, (_, i) => stroke[Math.round(i * step)]);
}

/**
 * Builds a request-safe payload: drops empty strokes, keeps the most recent MAX_STROKES,
 * downsamples proportionally when above MAX_POINTS and rounds to 0.1 px.
 */
export function toPayload(strokes: readonly Stroke[]): Stroke[] {
    let kept = strokes.filter((stroke) => stroke.length > 0).slice(-MAX_STROKES);
    const total = countPoints(kept);
    if (total > MAX_POINTS) {
        const ratio = MAX_POINTS / total;
        kept = kept.map((stroke) => downsample(stroke, Math.max(1, Math.floor(stroke.length * ratio))));
    }
    return kept.map((stroke) => stroke.map((p) => ({ x: round(p.x), y: round(p.y) })));
}
