import { expect, test } from '@playwright/test';
import { circle, square, triangle, type Pt } from './support/shapes';

const round = (points: Pt[]) => points.map((p) => ({ x: Math.round(p.x * 10) / 10, y: Math.round(p.y * 10) / 10 }));

test.describe('HTTP API', () => {
    test('GET /up is healthy', async ({ request }) => {
        const res = await request.get('/up');
        expect(res.status()).toBe(200);
    });

    test('GET /api/model returns model metadata', async ({ request }) => {
        const res = await request.get('/api/model');
        expect(res.status()).toBe(200);
        const body = await res.json();
        expect(body.classes).toEqual(['circle', 'square', 'triangle']);
        expect(body.architecture).toEqual(expect.any(String));
        expect(body.parameters).toBeGreaterThan(0);
        expect(body.test_accuracy).toBeGreaterThan(0.9);
        expect(body.test_accuracy).toBeLessThanOrEqual(1);
        expect(Object.keys(body.by_completion ?? {})).not.toHaveLength(0);
    });

    for (const [shape, points] of [
        ['circle', circle()],
        ['square', square()],
        ['triangle', triangle()],
    ] as const) {
        test(`POST /api/predict classifies a clean ${shape}`, async ({ request }) => {
            const res = await request.post('/api/predict', { data: { strokes: [round(points)] } });
            expect(res.status()).toBe(200);
            const body = await res.json();
            expect(body.label).toBe(shape);
            const probs = body.probabilities;
            expect(Object.keys(probs).sort()).toEqual(['circle', 'square', 'triangle']);
            expect(probs.circle + probs.square + probs.triangle).toBeCloseTo(1, 3);
            expect(body.confidence).toBeCloseTo(probs[shape], 5);
            expect(body.confidence).toBe(Math.max(probs.circle, probs.square, probs.triangle));
            expect(body.points).toBe(points.length);
            expect(body.latency_ms).toBeGreaterThanOrEqual(0);
        });
    }

    test('POST /api/predict with too little ink returns a null label', async ({ request }) => {
        const res = await request.post('/api/predict', { data: { strokes: [[{ x: 1, y: 1 }], []] } });
        expect(res.status()).toBe(200);
        const body = await res.json();
        expect(body.label).toBeNull();
        expect(body.confidence).toBe(0);
        expect(body.probabilities).toEqual({ circle: 0, square: 0, triangle: 0 });
        expect(body.points).toBe(1);
    });

    const invalid: [string, unknown, string][] = [
        ['missing strokes', {}, 'strokes'],
        ['empty strokes', { strokes: [] }, 'strokes'],
        ['string coordinate', { strokes: [[{ x: '12', y: 3 }]] }, 'strokes.0.0.x'],
        ['missing y', { strokes: [[{ x: 1 }]] }, 'strokes.0.0.y'],
        ['too many strokes', { strokes: Array.from({ length: 65 }, () => [{ x: 1, y: 1 }]) }, 'strokes'],
        [
            'too many points',
            { strokes: [Array.from({ length: 4097 }, (_, i) => ({ x: i % 640, y: i % 480 }))] },
            'strokes',
        ],
    ];

    for (const [name, data, field] of invalid) {
        test(`POST /api/predict rejects ${name} with 422`, async ({ request }) => {
            const res = await request.post('/api/predict', {
                data: data as Record<string, unknown>,
                headers: { accept: 'application/json' },
            });
            expect(res.status()).toBe(422);
            const body = await res.json();
            expect(body.message).toEqual(expect.any(String));
            expect(body.errors[field]).toEqual(expect.arrayContaining([expect.any(String)]));
        });
    }

    test('POST /api/predict accepts the inclusive limits (64 strokes / 4096 points)', async ({ request }) => {
        const strokes = Array.from({ length: 64 }, (_, s) =>
            Array.from({ length: 64 }, (_, i) => ({ x: s * 5 + i, y: (s * 7 + i) % 480 })),
        );
        const res = await request.post('/api/predict', { data: { strokes } });
        expect(res.status()).toBe(200);
        expect((await res.json()).points).toBe(4096);
    });
});
