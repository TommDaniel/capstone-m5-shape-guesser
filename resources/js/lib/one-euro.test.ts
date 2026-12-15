import { describe, expect, it } from 'vite-plus/test';
import { OneEuroFilter, OneEuroFilter2D } from './one-euro';

describe('OneEuroFilter', () => {
    it('passes the first sample through', () => {
        expect(new OneEuroFilter().filter(5, 0)).toBe(5);
    });

    it('smooths jitter at rest', () => {
        const filter = new OneEuroFilter({ minCutoff: 1, beta: 0, dCutoff: 1 });
        filter.filter(0, 0);
        const out = filter.filter(1, 16);
        expect(out).toBeGreaterThan(0);
        expect(out).toBeLessThan(0.2);
    });

    it('lags less on fast movement when beta is high', () => {
        const slow = new OneEuroFilter({ minCutoff: 1, beta: 0, dCutoff: 1 });
        const fast = new OneEuroFilter({ minCutoff: 1, beta: 50, dCutoff: 1 });
        let s = 0;
        let f = 0;
        for (let i = 0; i <= 10; i++) {
            s = slow.filter(i * 0.1, i * 16);
            f = fast.filter(i * 0.1, i * 16);
        }
        expect(Math.abs(1 - f)).toBeLessThan(Math.abs(1 - s));
    });

    it('handles identical or invalid timestamps and resets', () => {
        const filter = new OneEuroFilter();
        filter.filter(0, 10);
        expect(Number.isFinite(filter.filter(1, 10))).toBe(true);
        expect(Number.isFinite(filter.filter(1, Number.NaN))).toBe(true);
        filter.reset();
        expect(filter.filter(42, 100)).toBe(42);
    });
});

describe('OneEuroFilter2D', () => {
    it('filters both axes independently and resets', () => {
        const filter = new OneEuroFilter2D();
        expect(filter.filter({ x: 1, y: 2 }, 0)).toEqual({ x: 1, y: 2 });
        const next = filter.filter({ x: 2, y: 2 }, 16);
        expect(next.y).toBe(2);
        expect(next.x).toBeGreaterThan(1);
        filter.reset();
        expect(filter.filter({ x: 9, y: 9 }, 32)).toEqual({ x: 9, y: 9 });
    });
});
