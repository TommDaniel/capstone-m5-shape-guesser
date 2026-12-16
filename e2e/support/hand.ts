import { expect, type Locator, type Page } from '@playwright/test';
import type { Pt } from './shapes';

/** Mirror of the `window.__fakeHand` API exposed by `?tracker=fake` (resources/js/tracking/fake-tracker.ts). */
interface Landmark {
    x: number;
    y: number;
    z: number;
}

interface FakeHandApi {
    emit(landmarks: Landmark[] | null): void;
    landmarksAt(x: number, y: number, pinched: boolean): Landmark[];
    landmarksAtBoard(x: number, y: number, pinched: boolean): Landmark[];
    palmAt(x: number, y: number): Landmark[];
    palmAtBoard(x: number, y: number): Landmark[];
}

type FakeWindow = Window & { __fakeHand?: FakeHandApi };

/** ~30 fps, like a typical webcam. */
export const FRAME_MS = 33;

export interface EmitOptions {
    pinched: boolean;
    frameMs?: number;
}

/** Opens the page with the fake tracker and waits until `window.__fakeHand` is ready. */
export async function openFakeHandPage(page: Page): Promise<void> {
    await page.goto('/?tracker=fake');
    await expect(page.getByTestId('tracker-status')).toHaveAttribute('data-status', 'fake');
    await page.waitForFunction(() => typeof (window as FakeWindow).__fakeHand?.emit === 'function');
}

/**
 * Emits one fake-hand frame per point (board logical px) at real frame cadence, inside the page,
 * so the One Euro filter sees realistic timestamps and the throttled predictor gets to fire.
 */
export async function emitPath(page: Page, points: Pt[], { pinched, frameMs = FRAME_MS }: EmitOptions): Promise<void> {
    await page.evaluate(
        async ({ points, pinched, frameMs }) => {
            const hand = (window as FakeWindow).__fakeHand;
            if (!hand) {
                throw new Error('window.__fakeHand is not available');
            }
            for (const p of points) {
                hand.emit(hand.landmarksAtBoard(p.x, p.y, pinched));
                await new Promise((resolve) => setTimeout(resolve, frameMs));
            }
        },
        { points, pinched, frameMs },
    );
}

/** Emits `frames` frames holding the hand still at `point`. */
export async function hold(page: Page, point: Pt, pinched: boolean, frames = 3): Promise<void> {
    await emitPath(
        page,
        Array.from({ length: frames }, () => point),
        { pinched },
    );
}

/** Releases the pinch (open hand) at the given point → stroke ends → final prediction. */
export async function release(page: Page, at: Pt): Promise<void> {
    await hold(page, at, false, 3);
}

/** Holds an open, spread palm (the "clear board" gesture) at `point` for `ms` at frame cadence. */
export async function holdPalm(page: Page, point: Pt, ms: number, frameMs = FRAME_MS): Promise<void> {
    await page.evaluate(
        async ({ point, ms, frameMs }) => {
            const hand = (window as FakeWindow).__fakeHand;
            if (!hand) {
                throw new Error('window.__fakeHand is not available');
            }
            const end = performance.now() + ms;
            while (performance.now() < end) {
                hand.emit(hand.palmAtBoard(point.x, point.y));
                await new Promise((resolve) => setTimeout(resolve, frameMs));
            }
        },
        { point, ms, frameMs },
    );
}

/** Moves the open (non-pinching) hand to `point` and lets the cursor filter settle there. */
export async function hover(page: Page, point: Pt, frames = 8): Promise<void> {
    await hold(page, point, false, frames);
}

/** Emits "no hand" frames. */
export async function loseHand(page: Page): Promise<void> {
    await page.evaluate(() => (window as FakeWindow).__fakeHand?.emit(null));
}

/** Pinch-draws a full stroke: pinch at the first point, follow the path, settle, then open the hand. */
export async function drawStroke(page: Page, points: Pt[]): Promise<void> {
    await hold(page, points[0], true, 2);
    await emitPath(page, points, { pinched: true });
    const last = points[points.length - 1];
    await hold(page, last, true, 3);
    await release(page, last);
}

/** Mouse drawing through real pointer events; `points` are in board logical px. */
export async function drawWithMouse(page: Page, points: Pt[]): Promise<void> {
    const box = await page.getByTestId('board-canvas').boundingBox();
    if (!box) {
        throw new Error('board-canvas has no bounding box');
    }
    const toClient = (p: Pt) => ({ x: box.x + (p.x / 640) * box.width, y: box.y + (p.y / 480) * box.height });
    const first = toClient(points[0]);
    await page.mouse.move(first.x, first.y);
    await page.mouse.down();
    for (const p of points.slice(1)) {
        const c = toClient(p);
        await page.mouse.move(c.x, c.y, { steps: 2 });
    }
    await page.mouse.up();
}

export interface Probabilities {
    circle: number;
    square: number;
    triangle: number;
}

export async function readProbabilities(page: Page): Promise<Probabilities> {
    const read = async (shape: keyof Probabilities) =>
        Number(await page.getByTestId(`prob-${shape}`).getAttribute('data-value'));
    return { circle: await read('circle'), square: await read('square'), triangle: await read('triangle') };
}

export function board(page: Page): Locator {
    return page.getByTestId('board-canvas');
}

export function label(page: Page): Locator {
    return page.getByTestId('prediction-label');
}

/** Collects every POST /api/predict the page issues. */
export function trackPredictRequests(page: Page): { count: () => number; times: number[] } {
    const times: number[] = [];
    page.on('request', (req) => {
        if (req.method() === 'POST' && new URL(req.url()).pathname === '/api/predict') {
            times.push(Date.now());
        }
    });
    return { count: () => times.length, times };
}
