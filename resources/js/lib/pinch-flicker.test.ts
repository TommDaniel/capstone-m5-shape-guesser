import { describe, expect, it } from 'vite-plus/test';
import { canRejoin, REJOIN_MS, REJOIN_PX } from './pinch-flicker';

describe('canRejoin', () => {
    const release = { stroke: [{ x: 0, y: 0 }], at: 1000, end: { x: 100, y: 100 } };

    it('continues a stroke when the pinch re-closes quickly and nearby', () => {
        expect(canRejoin(release, { x: 110, y: 100 }, 1000 + REJOIN_MS)).toBe(true);
        expect(canRejoin(release, { x: 100 + REJOIN_PX, y: 100 }, 1050)).toBe(true);
    });

    it('starts a new stroke when too late, too far or there is nothing to continue', () => {
        expect(canRejoin(release, { x: 100, y: 100 }, 1000 + REJOIN_MS + 1)).toBe(false);
        expect(canRejoin(release, { x: 100 + REJOIN_PX + 1, y: 100 }, 1050)).toBe(false);
        expect(canRejoin(null, { x: 100, y: 100 }, 1050)).toBe(false);
    });
});
