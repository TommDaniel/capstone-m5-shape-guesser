import { describe, expect, it } from 'vite-plus/test';
import { boardToCamera, landmarksAt, landmarksAtBoard, palmAtBoard } from './fake-hand';
import { cameraToBoard } from './geometry';
import { ACTIVE_MARGIN, HandCursor } from './hand-cursor';

describe('HandCursor', () => {
    it('maps the pinch midpoint to a mirrored board cursor', () => {
        const hc = new HandCursor();
        const state = hc.update(landmarksAt({ x: 0.3, y: 0.5 }, true), 0);
        expect(state.pinched).toBe(true);
        expect(state.ratio).toBeCloseTo(0.15);
        expect(state.cursor.x).toBeCloseTo(cameraToBoard({ x: 0.3, y: 0.5 }, ACTIVE_MARGIN).x);
        expect(state.cursor.x).toBeGreaterThan(0.5);
    });

    it('smooths subsequent positions and resets', () => {
        const hc = new HandCursor({ margin: 0 });
        hc.update(landmarksAt({ x: 0.5, y: 0.5 }, false), 0);
        const moved = hc.update(landmarksAt({ x: 0.4, y: 0.5 }, false), 16);
        expect(moved.pinched).toBe(false);
        expect(moved.cursor.x).toBeGreaterThan(0.5);
        expect(moved.cursor.x).toBeLessThanOrEqual(0.6);
        hc.reset();
        expect(hc.update(landmarksAt({ x: 0.4, y: 0.5 }, false), 32).cursor.x).toBeCloseTo(0.6);
    });

    it('maps the cursor through the visible crop of a 16:9 camera', () => {
        const hc = new HandCursor({ margin: 0 });
        // Camera x = 0.125 is the left edge of the cover-cropped view → mirrored to the right board edge.
        expect(hc.update(landmarksAt({ x: 0.125, y: 0.5 }, false), 0, 16 / 9).cursor.x).toBeCloseTo(1);
        hc.reset();
        expect(hc.update(landmarksAt({ x: 0.125, y: 0.5 }, false), 0).cursor.x).toBeCloseTo(0.875);
    });
});

describe('fake hand helpers', () => {
    it('produces 21 landmarks and inverts the board mapping', () => {
        expect(landmarksAt({ x: 0.5, y: 0.5 }, true)).toHaveLength(21);
        const cam = boardToCamera({ x: 160, y: 360 });
        const back = cameraToBoard(cam, ACTIVE_MARGIN);
        expect(back.x * 640).toBeCloseTo(160);
        expect(back.y * 480).toBeCloseTo(360);
        const hc = new HandCursor();
        const state = hc.update(landmarksAtBoard({ x: 100, y: 200 }, true), 0);
        expect(state.cursor.x * 640).toBeCloseTo(100);
        expect(state.cursor.y * 480).toBeCloseTo(200);

        const palm = palmAtBoard({ x: 300, y: 150 });
        expect(palm).toHaveLength(21);
        const palmState = new HandCursor().update(palm, 0);
        expect(palmState.pinched).toBe(false);
        expect(palmState.cursor.x * 640).toBeCloseTo(300);
        expect(palmState.cursor.y * 480).toBeCloseTo(150);
    });
});
