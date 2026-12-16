import { describe, expect, it, vi } from 'vite-plus/test';
import { ApiError, type PredictionResult } from './api';
import { Predictor } from './predictor';

const result = (label: PredictionResult['label']): PredictionResult => ({
    label,
    confidence: 0.9,
    probabilities: { circle: 0.9, square: 0.05, triangle: 0.05 },
    points: 10,
    latencyMs: 1,
    shapes: [],
});

function deferred<T>() {
    let resolve!: (v: T) => void;
    let reject!: (e: unknown) => void;
    const promise = new Promise<T>((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return { promise, resolve, reject };
}

const strokes = [[{ x: 0, y: 0 }]];
const flush = () => new Promise((r) => setTimeout(r, 0));

describe('Predictor', () => {
    it('skips empty payloads', () => {
        const predictFn = vi.fn();
        const p = new Predictor({ onResult: vi.fn(), onError: vi.fn() }, predictFn);
        expect(p.request([[]])).toBe(false);
        expect(predictFn).not.toHaveBeenCalled();
    });

    it('reports results with round-trip time', async () => {
        const onResult = vi.fn();
        const onStart = vi.fn();
        let t = 100;
        const p = new Predictor(
            { onStart, onResult, onError: vi.fn() },
            () => Promise.resolve(result('circle')),
            () => {
                t += 25;
                return t;
            },
        );
        expect(p.request(strokes)).toBe(true);
        await flush();
        expect(onStart).toHaveBeenCalled();
        expect(onResult).toHaveBeenCalledWith(result('circle'), 25);
    });

    it('aborts the previous request and ignores out-of-order responses', async () => {
        const first = deferred<PredictionResult>();
        const second = deferred<PredictionResult>();
        const signals: AbortSignal[] = [];
        const queue = [first, second];
        const onResult = vi.fn();
        const p = new Predictor({ onResult, onError: vi.fn() }, (_s, signal) => {
            signals.push(signal as AbortSignal);
            return (queue.shift() as typeof first).promise;
        });
        p.request(strokes);
        p.request(strokes);
        expect(signals[0].aborted).toBe(true);
        expect(signals[1].aborted).toBe(false);
        second.resolve(result('square'));
        first.resolve(result('circle'));
        await flush();
        expect(onResult).toHaveBeenCalledTimes(1);
        expect(onResult.mock.calls[0][0].label).toBe('square');
    });

    it('reports errors, ignoring aborts and stale failures', async () => {
        const onError = vi.fn();
        const failures: unknown[] = [
            new DOMException('x', 'AbortError'),
            new ApiError('validation', 'bad', 422),
            new Error('weird'),
        ];
        const p = new Predictor({ onResult: vi.fn(), onError }, () => Promise.reject(failures.shift()));
        p.request(strokes);
        await flush();
        expect(onError).not.toHaveBeenCalled();
        p.request(strokes);
        await flush();
        expect(onError).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'validation' }));
        p.request(strokes);
        await flush();
        expect(onError).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'network' }));
    });

    it('cancel invalidates in-flight responses', async () => {
        const pending = deferred<PredictionResult>();
        const onResult = vi.fn();
        const onError = vi.fn();
        let signal: AbortSignal | undefined;
        const p = new Predictor({ onResult, onError }, (_s, s) => {
            signal = s;
            return pending.promise;
        });
        p.request(strokes);
        p.cancel();
        expect(signal?.aborted).toBe(true);
        pending.reject(new ApiError('http', 'late'));
        await flush();
        expect(onResult).not.toHaveBeenCalled();
        expect(onError).not.toHaveBeenCalled();
        p.cancel();
    });
});
