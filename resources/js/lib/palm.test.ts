import { describe, expect, it } from 'vite-plus/test';
import { landmarksAt, palmAt } from './fake-hand';
import type { Point } from './geometry';
import { isOpenPalm, PALM_HOLD_MS, PalmHold } from './palm';
import { pinchRatio } from './pinch';

const center = { x: 0.5, y: 0.5 };

function edit(points: Point[], changes: Record<number, Point>): Point[] {
    return points.map((p, i) => changes[i] ?? p);
}

describe('isOpenPalm', () => {
    it('accepts a spread open palm', () => {
        const palm = palmAt(center);
        expect(pinchRatio(palm)).toBeGreaterThan(1.2);
        expect(isOpenPalm(palm)).toBe(true);
    });

    it('rejects the normal open pinch pose and a closed pinch', () => {
        expect(isOpenPalm(landmarksAt(center, false))).toBe(false);
        expect(isOpenPalm(landmarksAt(center, true))).toBe(false);
    });

    it('rejects incomplete hands', () => {
        expect(isOpenPalm([])).toBe(false);
    });

    it('rejects a curled finger', () => {
        const palm = palmAt(center);
        // Middle fingertip folded back onto the palm, next to the wrist.
        const curled = edit(palm, { 12: { x: palm[0].x, y: palm[0].y - 0.05 } });
        expect(isOpenPalm(curled)).toBe(false);
    });

    it('rejects fingers held together', () => {
        const palm = palmAt(center);
        const together = edit(palm, { 20: { x: palm[8].x + 0.02, y: palm[8].y + 0.02 } });
        expect(isOpenPalm(together)).toBe(false);
    });
});

describe('PalmHold', () => {
    it('reports progress, fires once after the hold and re-arms only after release', () => {
        const hold = new PalmHold();
        expect(hold.update(true, 0)).toEqual({ progress: 0, fired: false });
        expect(hold.update(true, PALM_HOLD_MS / 2).progress).toBeCloseTo(0.5);
        expect(hold.update(true, PALM_HOLD_MS)).toEqual({ progress: 0, fired: true });
        expect(hold.update(true, PALM_HOLD_MS * 3)).toEqual({ progress: 0, fired: false });
        expect(hold.update(false, PALM_HOLD_MS * 3)).toEqual({ progress: 0, fired: false });
        expect(hold.update(true, 5000).progress).toBe(0);
        expect(hold.update(true, 5000 + PALM_HOLD_MS).fired).toBe(true);
    });

    it('restarts the count after reset (hand lost)', () => {
        const hold = new PalmHold(100);
        hold.update(true, 0);
        hold.update(true, 90);
        hold.reset();
        expect(hold.update(true, 95).progress).toBe(0);
        expect(hold.update(true, 150).fired).toBe(false);
        expect(hold.update(true, 195).fired).toBe(true);
    });
});
