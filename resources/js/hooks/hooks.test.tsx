import { act, renderHook, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vite-plus/test';
import type { PredictionResult } from '@/lib/api';
import type { HandTracker } from '@/tracking/types';
import { TrackerError } from '@/tracking/types';
import { useBoard } from './useBoard';
import { useCanvasResolution } from './useCanvasResolution';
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
