import { describe, expect, it } from 'vite-plus/test';
import { landmarksAt } from './fake-hand';
import { PINCH_CLOSE, PINCH_OPEN, PinchDetector, pinchPoint, pinchRatio } from './pinch';

describe('pinchRatio', () => {
    it('is thumb-index distance over palm size', () => {
        expect(pinchRatio(landmarksAt({ x: 0.5, y: 0.5 }, true))).toBeCloseTo(0.15, 5);
        expect(pinchRatio(landmarksAt({ x: 0.5, y: 0.5 }, false))).toBeCloseTo(0.8, 5);
    });

    it('returns null for incomplete or degenerate hands', () => {
        expect(pinchRatio([])).toBeNull();
        const flat = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5 }));
        expect(pinchRatio(flat)).toBeNull();
    });

    it('places the cursor between thumb and index tips', () => {
        expect(pinchPoint(landmarksAt({ x: 0.3, y: 0.4 }, false))).toEqual({ x: 0.3, y: 0.4 });
    });
});

describe('PinchDetector', () => {
    it('uses hysteresis between the close and open thresholds', () => {
        expect(PINCH_CLOSE).toBe(0.35);
        expect(PINCH_OPEN).toBe(0.5);
        const detector = new PinchDetector();
        expect(detector.update(0.4)).toBe(false);
        expect(detector.update(0.34)).toBe(true);
        expect(detector.update(0.45)).toBe(true);
        expect(detector.update(0.5)).toBe(true);
        expect(detector.update(0.51)).toBe(false);
        expect(detector.update(0.45)).toBe(false);
        expect(detector.isClosed).toBe(false);
    });

    it('opens when the ratio is unknown and on reset', () => {
        const detector = new PinchDetector();
        detector.update(0.1);
        expect(detector.update(null)).toBe(false);
        detector.update(0.1);
        detector.reset();
        expect(detector.isClosed).toBe(false);
    });
});
