import { describe, expect, it } from 'vite-plus/test';
import { BOARD_HEIGHT, BOARD_WIDTH, cameraToBoard, clamp, clientToBoard, distance, midpoint } from './geometry';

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
});
