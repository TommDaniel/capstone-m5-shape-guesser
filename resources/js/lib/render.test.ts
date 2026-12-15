import { describe, expect, it } from 'vite-plus/test';
import { createMockContext } from '../test/setup';
import { landmarksAt } from './fake-hand';
import { COLORS, drawBoard, drawWebcam, landmarkToCanvas } from './render';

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
