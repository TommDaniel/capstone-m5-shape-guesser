import { afterEach, describe, expect, it, vi } from 'vite-plus/test';
import { ApiError, errorForStatus, isAbortError, parsePrediction, predict, PREDICT_URL } from './api';
import { formatPercent, isShape } from './shapes';

const okBody = {
    label: 'circle',
    confidence: 0.91,
    probabilities: { circle: 0.91, square: 0.06, triangle: 0.03 },
    points: 57,
    latency_ms: 0.42,
};

function jsonResponse(body: unknown, status = 200): Response {
    return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

describe('parsePrediction', () => {
    it('parses a full response', () => {
        expect(parsePrediction(okBody)).toEqual({
            label: 'circle',
            confidence: 0.91,
            probabilities: { circle: 0.91, square: 0.06, triangle: 0.03 },
            points: 57,
            latencyMs: 0.42,
            shapes: [],
        });
    });

    it('tolerates the low-ink response and garbage fields', () => {
        expect(parsePrediction({ label: null, confidence: 0, probabilities: null, latency_ms: 'x' })).toEqual({
            label: null,
            confidence: 0,
            probabilities: { circle: 0, square: 0, triangle: 0 },
            points: 0,
            latencyMs: null,
            shapes: [],
        });
        expect(parsePrediction({ label: 'hexagon', probabilities: { circle: Infinity } }).label).toBeNull();
    });

    it('parses the per-shape groups and skips malformed ones', () => {
        const shapes = parsePrediction({
            ...okBody,
            shapes: [
                {
                    label: 'square',
                    confidence: 0.99,
                    probabilities: { circle: 0, square: 0.99, triangle: 0.01 },
                    bbox: { x: 40, y: 50, width: 120, height: 118 },
                    strokes: [0, 'x', 1.5],
                    points: 70,
                    current: false,
                },
                { label: 'circle', bbox: { x: 1, y: 2, width: 3, height: 4 }, current: true },
                { label: 'circle', bbox: { x: 1, y: 2, width: 'wide', height: 4 } },
                { label: 'circle' },
                null,
            ],
        }).shapes;
        expect(shapes).toEqual([
            {
                label: 'square',
                confidence: 0.99,
                probabilities: { circle: 0, square: 0.99, triangle: 0.01 },
                bbox: { x: 40, y: 50, width: 120, height: 118 },
                strokes: [0],
                points: 70,
                current: false,
            },
            {
                label: 'circle',
                confidence: 0,
                probabilities: { circle: 0, square: 0, triangle: 0 },
                bbox: { x: 1, y: 2, width: 3, height: 4 },
                strokes: [],
                points: 0,
                current: true,
            },
        ]);
        expect(parsePrediction({ ...okBody, shapes: 'nope' }).shapes).toEqual([]);
    });

    it('rejects non-objects', () => {
        expect(() => parsePrediction(null)).toThrow(ApiError);
        expect(() => parsePrediction('nope')).toThrow(/inesperada/);
    });
});

describe('predict', () => {
    afterEach(() => {
        document.cookie = 'XSRF-TOKEN=; expires=Thu, 01 Jan 1970 00:00:00 GMT';
    });

    it('POSTs strokes as JSON with the contract headers', async () => {
        const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(okBody));
        const strokes = [[{ x: 1, y: 2 }]];
        const result = await predict(strokes, undefined, fetchImpl);
        expect(result.label).toBe('circle');
        const [url, init] = fetchImpl.mock.calls[0];
        expect(url).toBe(PREDICT_URL);
        expect(init.method).toBe('POST');
        expect(init.headers).toEqual({ 'Content-Type': 'application/json', Accept: 'application/json' });
        expect(JSON.parse(init.body)).toEqual({ strokes });
    });

    it('forwards an XSRF token cookie when present', async () => {
        document.cookie = 'XSRF-TOKEN=abc%3D';
        const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(okBody));
        await predict([[{ x: 1, y: 2 }]], undefined, fetchImpl);
        expect(fetchImpl.mock.calls[0][1].headers['X-XSRF-TOKEN']).toBe('abc=');
    });

    it('maps HTTP errors', async () => {
        await expect(predict([], undefined, vi.fn().mockResolvedValue(jsonResponse({}, 422)))).rejects.toMatchObject({
            kind: 'validation',
            status: 422,
        });
        await expect(predict([], undefined, vi.fn().mockResolvedValue(jsonResponse({}, 503)))).rejects.toMatchObject({
            kind: 'unavailable',
        });
        await expect(predict([], undefined, vi.fn().mockResolvedValue(jsonResponse({}, 500)))).rejects.toMatchObject({
            kind: 'http',
            message: expect.stringContaining('500'),
        });
        expect(errorForStatus(404).status).toBe(404);
    });

    it('maps network failures and invalid JSON', async () => {
        await expect(predict([], undefined, vi.fn().mockRejectedValue(new TypeError('fail')))).rejects.toMatchObject({
            kind: 'network',
        });
        const badJson = new Response('not json', { status: 200 });
        await expect(predict([], undefined, vi.fn().mockResolvedValue(badJson))).rejects.toMatchObject({
            kind: 'invalid-response',
        });
    });

    it('rethrows aborts untouched', async () => {
        const abort = new DOMException('aborted', 'AbortError');
        await expect(predict([], undefined, vi.fn().mockRejectedValue(abort))).rejects.toBe(abort);
        const response = { ok: true, json: () => Promise.reject(abort) } as unknown as Response;
        await expect(predict([], undefined, vi.fn().mockResolvedValue(response))).rejects.toBe(abort);
        expect(isAbortError(abort)).toBe(true);
        expect(isAbortError(null)).toBe(false);
    });
});

describe('shapes helpers', () => {
    it('validates shapes and formats percentages', () => {
        expect(isShape('square')).toBe(true);
        expect(isShape(3)).toBe(false);
        expect(formatPercent(0.912)).toBe('91%');
        expect(formatPercent(0.912, 1)).toBe('91.2%');
    });
});
