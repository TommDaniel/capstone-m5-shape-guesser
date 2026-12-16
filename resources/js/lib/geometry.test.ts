import { describe, expect, it } from 'vite-plus/test';
import {
    BOARD_HEIGHT,
    BOARD_WIDTH,
    cameraToBoard,
    cameraToView,
    clamp,
    clientToBoard,
    distance,
    midpoint,
    pathLength,
} from './geometry';
import { landmarkToCanvas } from './render';

describe('geometry', () => {
    it('computes distance and midpoint', () => {
        expect(distance({ x: 0, y: 0 }, { x: 3, y: 4 })).toBe(5);
        expect(midpoint({ x: 0, y: 2 }, { x: 4, y: 6 })).toEqual({ x: 2, y: 4 });
    });

    it('clamps values', () => {
        expect(clamp(-1, 0, 1)).toBe(0);
        expect(clamp(2, 0, 1)).toBe(1);
        expect(clamp(0.5, 0, 1)).toBe(0.5);
    });

    it('mirrors x and stretches the active region', () => {
        expect(cameraToBoard({ x: 0.5, y: 0.5 }, 0.1)).toEqual({ x: 0.5, y: 0.5 });
        expect(cameraToBoard({ x: 0.9, y: 0.1 }, 0.1)).toEqual({ x: 0, y: 0 });
        expect(cameraToBoard({ x: 0.1, y: 0.9 }, 0.1)).toEqual({ x: 1, y: 1 });
        expect(cameraToBoard({ x: 1, y: -0.5 }, 0.1)).toEqual({ x: 0, y: 0 });
        expect(cameraToBoard({ x: 0.25, y: 0.75 }, 0)).toEqual({ x: 0.75, y: 0.75 });
    });

    it('converts client coordinates to logical board pixels', () => {
        const rect = { left: 10, top: 20, width: 320, height: 240 };
        expect(clientToBoard(170, 140, rect)).toEqual({ x: BOARD_WIDTH / 2, y: BOARD_HEIGHT / 2 });
        expect(clientToBoard(-100, 1000, rect)).toEqual({ x: 0, y: BOARD_HEIGHT });
        expect(clientToBoard(5, 5, { left: 0, top: 0, width: 0, height: 0 }, 100, 100)).toEqual({ x: 100, y: 100 });
    });

    it('measures polylines', () => {
        expect(pathLength([])).toBe(0);
        expect(pathLength([{ x: 0, y: 0 }])).toBe(0);
        expect(
            pathLength([
                { x: 0, y: 0 },
                { x: 3, y: 4 },
                { x: 3, y: 10 },
            ]),
        ).toBe(11);
    });

    it('leaves 4:3 frames and invalid aspects untouched', () => {
        const p = { x: 0.2, y: 0.7 };
        expect(cameraToView(p, 4 / 3)).toBe(p);
        expect(cameraToView(p, 0)).toBe(p);
        expect(cameraToView(p, Number.NaN)).toBe(p);
    });

    it('crops a 16:9 frame the same way the webcam canvas cover-fits it', () => {
        // 1280×720 drawn "cover" into 640×480: scale 2/3, 853.3 px wide, 106.7 px cut on each side.
        const dw = 1280 * (480 / 720);
        const fit = { dx: (BOARD_WIDTH - dw) / 2, dy: 0, dw, dh: BOARD_HEIGHT };
        for (const p of [
            { x: 0.125, y: 0.2 },
            { x: 0.5, y: 0.5 },
            { x: 0.8, y: 0.9 },
        ]) {
            const view = cameraToView(p, 16 / 9);
            const canvas = landmarkToCanvas(p, fit);
            // landmarkToCanvas mirrors x; the view point is unmirrored.
            expect(1 - view.x).toBeCloseTo(canvas.x / BOARD_WIDTH, 6);
            expect(view.y).toBeCloseTo(canvas.y / BOARD_HEIGHT, 6);
        }
        expect(cameraToView({ x: 0.125, y: 0.3 }, 16 / 9)).toEqual({ x: 0, y: 0.3 });
    });

    it('crops top and bottom of a taller-than-4:3 frame', () => {
        const view = cameraToView({ x: 0.4, y: 0.125 }, 1);
        expect(view.x).toBe(0.4);
        expect(view.y).toBeCloseTo(0);
        expect(cameraToView({ x: 0.4, y: 0.5 }, 1).y).toBeCloseTo(0.5);
    });
});
