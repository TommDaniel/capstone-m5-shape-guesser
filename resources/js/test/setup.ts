import { cleanup } from '@testing-library/react';
import { afterEach, vi } from 'vite-plus/test';

export type MockContext = Record<string, ReturnType<typeof vi.fn>> & Record<string, unknown>;

const METHODS = [
    'arc',
    'beginPath',
    'clearRect',
    'drawImage',
    'fill',
    'fillRect',
    'fillText',
    'lineTo',
    'moveTo',
    'restore',
    'save',
    'scale',
    'setLineDash',
    'setTransform',
    'stroke',
    'strokeRect',
    'translate',
];

export function createMockContext(): MockContext {
    const ctx: Record<string, unknown> = {};
    for (const method of METHODS) {
        ctx[method] = vi.fn();
    }
    return ctx as MockContext;
}

const contexts = new WeakMap<HTMLCanvasElement, MockContext>();

/** jsdom has no canvas implementation: every canvas gets a recording 2D context stub. */
HTMLCanvasElement.prototype.getContext = function getContext(this: HTMLCanvasElement) {
    let ctx = contexts.get(this);
    if (!ctx) {
        ctx = createMockContext();
        contexts.set(this, ctx);
    }
    return ctx as unknown as CanvasRenderingContext2D;
} as unknown as typeof HTMLCanvasElement.prototype.getContext;

afterEach(() => {
    cleanup();
});
