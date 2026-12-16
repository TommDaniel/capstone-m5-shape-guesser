import { act, renderHook, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vite-plus/test';
import type { PredictionResult } from '@/lib/api';
import { landmarksAtBoard, palmAtBoard } from '@/lib/fake-hand';
import { PALM_HOLD_MS } from '@/lib/palm';
import type { HandTracker } from '@/tracking/types';
import { TrackerError } from '@/tracking/types';
import { useBoard } from './useBoard';
import { useCanvasResolution } from './useCanvasResolution';
import { useHandInput } from './useHandInput';
import { useHandTracker } from './useHandTracker';
import { usePrediction } from './usePrediction';

function stubTracker(start: HandTracker['start'], stop: () => void = vi.fn()): HandTracker {
    return { kind: 'mediapipe', video: null, start, stop };
}

describe('useHandTracker', () => {
    it('becomes active when the tracker starts', async () => {
        const tracker = stubTracker(() => Promise.resolve());
        const { result } = renderHook(() => useHandTracker('mediapipe', vi.fn(), () => tracker));
        await waitFor(() => expect(result.current.status).toBe('active'));
        expect(result.current.tracker).toBe(tracker);
    });

    it('reports model errors and non-Error rejections', async () => {
        const model = stubTracker(() => Promise.reject(new TrackerError('model', 'offline')));
        const a = renderHook(() => useHandTracker('mediapipe', vi.fn(), () => model));
        await waitFor(() => expect(a.result.current.status).toBe('error'));
        expect(a.result.current.message).toBe('offline');

        const weird = stubTracker(() => Promise.reject('boom'));
        const b = renderHook(() => useHandTracker('mediapipe', vi.fn(), () => weird));
        await waitFor(() => expect(b.result.current.message).toBe('boom'));
    });

    it('ignores results after unmount and stops the tracker', async () => {
        let resolve!: () => void;
        let reject!: (e: unknown) => void;
        const okStop = vi.fn();
        const badStop = vi.fn();
        const ok = stubTracker(() => new Promise<void>((r) => (resolve = r)), okStop);
        const bad = stubTracker(() => new Promise<void>((_r, j) => (reject = j)), badStop);
        const a = renderHook(() => useHandTracker('mediapipe', vi.fn(), () => ok));
        const b = renderHook(() => useHandTracker('mediapipe', vi.fn(), () => bad));
        a.unmount();
        b.unmount();
        resolve();
        reject(new Error('late'));
        await Promise.resolve();
        expect(okStop).toHaveBeenCalled();
        expect(badStop).toHaveBeenCalled();
        expect(a.result.current.status).toBe('loading');
    });

    it('forwards frames to the latest callback', async () => {
        let emit!: Parameters<HandTracker['start']>[0];
        const tracker = stubTracker((onFrame) => {
            emit = onFrame;
            return Promise.resolve();
        });
        const onFrame = vi.fn();
        renderHook(() => useHandTracker('fake', onFrame, () => tracker));
        await waitFor(() => expect(emit).toBeDefined());
        emit({ landmarks: null, timestamp: 1 });
        expect(onFrame).toHaveBeenCalledWith({ landmarks: null, timestamp: 1 });
    });
});

describe('usePrediction', () => {
    const result: PredictionResult = {
        label: 'square',
        confidence: 0.8,
        probabilities: { circle: 0.1, square: 0.8, triangle: 0.1 },
        points: 9,
        latencyMs: 0.3,
        shapes: [],
    };

    it('throttles live calls, finalizes immediately and resets on empty input', async () => {
        const predictFn = vi.fn().mockResolvedValue(result);
        const { result: hook } = renderHook(() => usePrediction(predictFn, 50));
        const strokes = [[{ x: 1, y: 1 }]];
        act(() => {
            hook.current.schedule(strokes);
            hook.current.schedule(strokes);
        });
        expect(predictFn).toHaveBeenCalledTimes(1);
        await waitFor(() => expect(hook.current.live).toBe(true));
        expect(hook.current.result?.label).toBe('square');

        await waitFor(() => expect(predictFn).toHaveBeenCalledTimes(2));
        act(() => hook.current.finalize(strokes));
        expect(predictFn).toHaveBeenCalledTimes(3);
        await waitFor(() => expect(hook.current.live).toBe(false));

        act(() => hook.current.finalize([]));
        expect(hook.current.result).toBeNull();
    });
});

describe('useBoard', () => {
    it('ignores no-op edits', () => {
        const onEdit = vi.fn();
        const { result } = renderHook(() => useBoard({ onEdit }));
        act(() => {
            result.current.undo();
            result.current.clear();
            result.current.extend({ x: 1, y: 1 }, 'hand');
            result.current.end('hand');
        });
        expect(onEdit).not.toHaveBeenCalled();
        act(() => result.current.begin({ x: 1, y: 1 }, 'hand'));
        act(() => result.current.begin({ x: 1, y: 1 }, 'pointer'));
        expect(result.current.isDrawing).toBe(true);
    });
});

describe('useCanvasResolution', () => {
    it('sizes the canvas using devicePixelRatio and observes resizes', () => {
        const observe = vi.fn();
        const disconnect = vi.fn();
        let trigger!: () => void;
        vi.stubGlobal(
            'ResizeObserver',
            class {
                constructor(cb: () => void) {
                    trigger = cb;
                }
                observe = observe;
                disconnect = disconnect;
            },
        );
        vi.stubGlobal('devicePixelRatio', 2);
        const canvas = document.createElement('canvas');
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 320, 240));
        const redraw = vi.fn();
        const { unmount } = renderHook(() => useCanvasResolution({ current: canvas }, redraw));
        expect(canvas.width).toBe(640);
        expect(canvas.height).toBe(480);
        expect(observe).toHaveBeenCalledWith(canvas);
        trigger();
        expect(redraw).toHaveBeenCalledTimes(2);
        unmount();
        expect(disconnect).toHaveBeenCalled();
        vi.unstubAllGlobals();
    });

    it('does nothing without a canvas', () => {
        const redraw = vi.fn();
        renderHook(() => useCanvasResolution({ current: null }, redraw));
        expect(redraw).not.toHaveBeenCalled();
    });
});

describe('useHandInput', () => {
    function setup() {
        const onPalmClear = vi.fn();
        const onStrokeEnd = vi.fn();
        const hook = renderHook(() => {
            const board = useBoard({ onStrokeEnd });
            const clear = () => {
                onPalmClear();
                board.clear();
            };
            const hand = useHandInput(board, { onCursor: vi.fn(), onHand: vi.fn(), onPalmClear: clear }, 50);
            return { board, hand };
        });
        let t = 0;
        const frame = (landmarks: ReturnType<typeof landmarksAtBoard> | null, dt = 33) => {
            t += dt;
            act(() => hook.result.current.hand.handleFrame({ landmarks, timestamp: t }));
        };
        const pinch = (x: number, y: number, dt?: number) => frame(landmarksAtBoard({ x, y }, true), dt);
        const open = (x: number, y: number, dt?: number) => frame(landmarksAtBoard({ x, y }, false), dt);
        const palm = (x: number, y: number, dt?: number) => frame(palmAtBoard({ x, y }), dt);
        const model = () => hook.result.current.board.model;
        return { hook, pinch, open, palm, frame, model, onPalmClear, onStrokeEnd };
    }

    it('discards a one-frame pinch flicker (stray dot)', () => {
        const { pinch, open, model, onStrokeEnd } = setup();
        pinch(100, 100);
        open(100, 100);
        expect(model().strokes).toHaveLength(0);
        expect(model().isDrawing).toBe(false);
        expect(onStrokeEnd).toHaveBeenLastCalledWith([]);
    });

    it('continues the same stroke when the pinch re-closes quickly and nearby', () => {
        const { pinch, open, model } = setup();
        for (let x = 100; x <= 200; x += 10) {
            pinch(x, 100);
        }
        open(205, 100);
        expect(model().strokes).toHaveLength(1);
        pinch(210, 100);
        expect(model().strokes).toHaveLength(0);
        expect(model().isDrawing).toBe(true);
        for (let x = 220; x <= 260; x += 10) {
            pinch(x, 100);
        }
        open(260, 100);
        expect(model().strokes).toHaveLength(1);
        expect(model().strokes[0][0].x).toBeCloseTo(100);
        expect(model().strokes[0].at(-1)!.x).toBeGreaterThan(240);
    });

    it('starts a new stroke when the pinch re-closes late or far away', () => {
        const { pinch, open, model } = setup();
        for (let x = 100; x <= 200; x += 10) {
            pinch(x, 100);
        }
        open(200, 100);
        pinch(200, 100, 400);
        pinch(200, 140);
        open(200, 140);
        expect(model().strokes).toHaveLength(2);

        for (let x = 300; x <= 400; x += 10) {
            pinch(x, 300);
        }
        open(400, 300);
        open(400, 400);
        open(400, 400);
        pinch(400, 400);
        pinch(400, 440);
        open(400, 440);
        expect(model().strokes).toHaveLength(4);
    });

    it('clears the board after holding an open palm for 1 s, once per hold', () => {
        const { hook, pinch, open, palm, model, onPalmClear } = setup();
        for (let x = 100; x <= 200; x += 10) {
            pinch(x, 100);
        }
        open(200, 100);
        palm(200, 100);
        expect(hook.result.current.hand.palmProgress).toBe(0);
        palm(200, 100, PALM_HOLD_MS / 2);
        expect(hook.result.current.hand.palmProgress).toBe(0.5);
        expect(model().strokes).toHaveLength(1);
        palm(200, 100, PALM_HOLD_MS / 2);
        expect(onPalmClear).toHaveBeenCalledTimes(1);
        expect(model().strokes).toHaveLength(0);
        expect(hook.result.current.hand.palmProgress).toBe(0);

        palm(200, 100, PALM_HOLD_MS * 2);
        expect(onPalmClear).toHaveBeenCalledTimes(1);

        open(200, 100);
        palm(200, 100);
        palm(200, 100, PALM_HOLD_MS);
        expect(onPalmClear).toHaveBeenCalledTimes(2);
    });

    it('never fires for the normal open hand or while pinching', () => {
        const { hook, pinch, open, model, onPalmClear } = setup();
        for (let i = 0; i < 5; i++) {
            open(300, 300, PALM_HOLD_MS / 2);
        }
        pinch(300, 300);
        pinch(340, 300, PALM_HOLD_MS);
        expect(onPalmClear).not.toHaveBeenCalled();
        expect(hook.result.current.hand.palmProgress).toBe(0);
        expect(model().isDrawing).toBe(true);
    });

    it('resets the palm hold and ends the stroke when the hand is lost', async () => {
        const { hook, pinch, palm, frame, model, onPalmClear } = setup();
        pinch(100, 100);
        pinch(150, 100);
        frame(null);
        await waitFor(() => expect(hook.result.current.hand.pinch).toBe('none'));
        expect(model().strokes).toHaveLength(1);

        palm(200, 200);
        palm(200, 200, PALM_HOLD_MS * 0.8);
        expect(hook.result.current.hand.palmProgress).toBe(0.8);
        frame(null);
        await waitFor(() => expect(hook.result.current.hand.palmProgress).toBe(0));
        palm(200, 200);
        palm(200, 200, PALM_HOLD_MS * 0.8);
        expect(onPalmClear).not.toHaveBeenCalled();
    });
});
