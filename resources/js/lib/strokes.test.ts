import { describe, expect, it } from 'vite-plus/test';
import { appendPoint, countPoints, downsample, MAX_POINTS, MAX_STROKES, toPayload, type Stroke } from './strokes';

const line = (n: number, offset = 0): Stroke => Array.from({ length: n }, (_, i) => ({ x: i * 2 + offset, y: i }));

describe('strokes', () => {
    it('appends points but skips ones too close to the previous point', () => {
        const stroke: Stroke = [];
        expect(appendPoint(stroke, { x: 0, y: 0 })).toBe(true);
        expect(appendPoint(stroke, { x: 0.5, y: 0.5 })).toBe(false);
        expect(appendPoint(stroke, { x: 3, y: 0 })).toBe(true);
        expect(stroke).toHaveLength(2);
    });

    it('counts points', () => {
        expect(countPoints([line(3), line(4)])).toBe(7);
    });

    it('downsamples keeping endpoints', () => {
        const stroke = line(10);
        expect(downsample(stroke, 20)).toBe(stroke);
        expect(downsample(stroke, 1)).toEqual([stroke[0]]);
        const half = downsample(stroke, 5);
        expect(half).toHaveLength(5);
        expect(half[0]).toEqual(stroke[0]);
        expect(half[4]).toEqual(stroke[9]);
    });

    it('builds a payload within the API limits', () => {
        const payload = toPayload([[], [{ x: 1.234, y: 5.678 }]]);
        expect(payload).toEqual([[{ x: 1.2, y: 5.7 }]]);

        const many = Array.from({ length: MAX_STROKES + 6 }, (_, i) => line(2, i));
        const kept = toPayload(many);
        expect(kept).toHaveLength(MAX_STROKES);
        expect(kept[0][0].x).toBe(6);

        const huge = toPayload([line(5000), line(3000)]);
        expect(countPoints(huge)).toBeLessThanOrEqual(MAX_POINTS);
        expect(huge).toHaveLength(2);
    });
});
