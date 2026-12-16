import { describe, expect, it } from 'vite-plus/test';
import { createMockContext } from '../test/setup';
import { landmarksAt } from './fake-hand';
import type { BoardShape } from './api';
import { COLORS, drawBoard, drawWebcam, landmarkToCanvas, shapeChipText } from './render';

function shape(overrides: Partial<BoardShape>): BoardShape {
    return {
        label: 'circle',
        confidence: 0.97,
        probabilities: { circle: 0.97, square: 0.02, triangle: 0.01 },
        bbox: { x: 100, y: 100, width: 120, height: 120 },
        strokes: [0],
        points: 40,
        current: false,
        ...overrides,
    };
}

const asCtx = (ctx: ReturnType<typeof createMockContext>) => ctx as unknown as CanvasRenderingContext2D;

describe('drawBoard', () => {
    it('scales to the canvas and draws strokes, the current stroke and the cursor', () => {
        const ctx = createMockContext();
        drawBoard(
            asCtx(ctx),
            {
                strokes: [
                    [
                        { x: 0, y: 0 },
                        { x: 10, y: 10 },
                    ],
                    [{ x: 5, y: 5 }],
                    [],
                ],
                current: [
                    { x: 1, y: 1 },
                    { x: 2, y: 2 },
                ],
                cursor: { x: 3, y: 3, pinched: false },
            },
            1280,
            960,
        );
        expect(ctx.setTransform).toHaveBeenCalledWith(2, 0, 0, 2, 0, 0);
        expect(ctx.lineTo).toHaveBeenCalledWith(10, 10);
        expect(ctx.strokeStyle).toBe(COLORS.accent);
        expect(ctx.stroke).toHaveBeenCalled();
    });

    it('draws a filled cursor while pinching and nothing extra when idle', () => {
        const ctx = createMockContext();
        drawBoard(asCtx(ctx), { strokes: [], current: null, cursor: { x: 3, y: 3, pinched: true } }, 640, 480);
        expect(ctx.fill).toHaveBeenCalledTimes(1);
        const idle = createMockContext();
        drawBoard(asCtx(idle), { strokes: [], current: [], cursor: null }, 640, 480);
        expect(idle.stroke).not.toHaveBeenCalled();
    });
});

describe('shape labels on the board', () => {
    it('formats the chip text in pt-BR', () => {
        expect(shapeChipText(shape({}))).toBe('Círculo 97%');
        expect(shapeChipText(shape({ label: 'square', confidence: 0.991 }))).toBe('Quadrado 99%');
        expect(shapeChipText(shape({ label: null }))).toBeNull();
    });

    it('draws a dashed box and a chip per labelled shape, current one last and in accent', () => {
        const ctx = createMockContext();
        drawBoard(
            asCtx(ctx),
            {
                strokes: [],
                current: null,
                cursor: null,
                shapes: [
                    shape({ current: true, label: 'triangle', bbox: { x: 400, y: 2, width: 200, height: 100 } }),
                    shape({}),
                    shape({ label: null }),
                ],
            },
            640,
            480,
        );
        expect(ctx.strokeRect).toHaveBeenCalledTimes(2);
        expect(ctx.strokeRect).toHaveBeenNthCalledWith(1, 90, 90, 140, 140);
        expect(ctx.strokeRect).toHaveBeenNthCalledWith(2, 390, -8, 220, 120);
        expect(ctx.setLineDash).toHaveBeenCalledWith([6, 5]);
        expect(ctx.fillText).toHaveBeenNthCalledWith(1, 'Círculo 97%', 96, 80.5);
        // No room above the box: the chip goes inside it, and is pulled back inside the board.
        const [text, x, y] = ctx.fillText.mock.calls[1] as [string, number, number];
        expect(text).toBe('Triângulo 97%');
        expect(y).toBe(10.5);
        expect(x + text.length * 7.3 + 6).toBeLessThanOrEqual(640);
        expect(ctx.fillStyle).toBe(COLORS.board);
        expect(ctx.strokeStyle).toBe(COLORS.accent);
    });

    it('skips the overlay when there are no shapes', () => {
        const ctx = createMockContext();
        drawBoard(asCtx(ctx), { strokes: [], current: null, cursor: null, shapes: [] }, 640, 480);
        expect(ctx.strokeRect).not.toHaveBeenCalled();
        expect(ctx.fillText).not.toHaveBeenCalled();
    });
});

describe('drawWebcam', () => {
    const base = { landmarks: null, pinched: false, placeholder: 'Sem câmera', margin: 0.1 };

    it('draws a placeholder without video', () => {
        const ctx = createMockContext();
        drawWebcam(asCtx(ctx), { ...base, video: null }, 640, 480);
        expect(ctx.fillText).toHaveBeenCalledWith('Sem câmera', 20, 464);
        expect(ctx.strokeRect).toHaveBeenCalledWith(64, 48, 512, 384);
    });

    it('draws mirrored video plus landmarks and pinch marker', () => {
        const ctx = createMockContext();
        const video = { videoWidth: 1280, videoHeight: 720 } as HTMLVideoElement;
        drawWebcam(
            asCtx(ctx),
            { ...base, video, landmarks: landmarksAt({ x: 0.5, y: 0.5 }, true), pinched: true },
            640,
            480,
        );
        expect(ctx.scale).toHaveBeenCalledWith(-1, 1);
        expect(ctx.drawImage).toHaveBeenCalled();
        expect(ctx.arc).toHaveBeenCalledTimes(22);
        expect(ctx.fill).toHaveBeenCalledTimes(22);
    });

    it('draws an open pinch ring and ignores incomplete hands', () => {
        const ctx = createMockContext();
        drawWebcam(asCtx(ctx), { ...base, video: null, landmarks: landmarksAt({ x: 0.5, y: 0.5 }, false) }, 640, 480);
        expect(ctx.fill).toHaveBeenCalledTimes(21);
        const partial = createMockContext();
        drawWebcam(asCtx(partial), { ...base, video: null, landmarks: [{ x: 0, y: 0, z: 0 }] }, 640, 480);
        expect(partial.arc).not.toHaveBeenCalled();
    });

    it('mirrors landmark x coordinates', () => {
        const fit = { dx: 0, dy: 0, dw: 640, dh: 480 };
        expect(landmarkToCanvas({ x: 0.25, y: 0.5 }, fit)).toEqual({ x: 480, y: 240 });
    });
});
