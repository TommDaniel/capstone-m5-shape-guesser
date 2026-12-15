import { expect, test, type Page } from '@playwright/test';
import {
    board,
    drawStroke,
    emitPath,
    FRAME_MS,
    hold,
    label,
    loseHand,
    openFakeHandPage,
    readProbabilities,
    release,
    trackPredictRequests,
} from './support/hand';
import { circle, line, partial, square, triangle, type Pt } from './support/shapes';

async function expectFinalGuess(page: Page, shape: 'circle' | 'square' | 'triangle'): Promise<void> {
    await expect(board(page)).toHaveAttribute('data-drawing', 'false');
    await expect(board(page)).toHaveAttribute('data-strokes', '1');
    await expect(label(page)).toHaveAttribute('data-label', shape);
    await expect(page.getByTestId('live-indicator')).toHaveAttribute('data-live', 'false');

    const probs = await readProbabilities(page);
    const sum = probs.circle + probs.square + probs.triangle;
    expect(sum).toBeCloseTo(1, 2);
    const max = Math.max(probs.circle, probs.square, probs.triangle);
    expect(probs[shape]).toBe(max);
    const confidence = Number(await page.getByTestId('prediction-confidence').getAttribute('data-value'));
    expect(confidence).toBeCloseTo(max, 3);
    expect(confidence).toBeGreaterThan(0.5);
    await expect(page.getByTestId('prediction-error')).toHaveCount(0);
}

test.describe('drawing with the (fake) hand', () => {
    test.beforeEach(async ({ page }) => {
        await openFakeHandPage(page);
    });

    test('pinch-drawing a circle is guessed as a circle', async ({ page }) => {
        await drawStroke(page, circle());
        await expectFinalGuess(page, 'circle');
        expect(Number(await board(page).getAttribute('data-points'))).toBeGreaterThan(30);
        await expect(page.getByTestId('prediction-latency')).toContainText('ms');
    });

    test('pinch-drawing a square is guessed as a square', async ({ page }) => {
        await drawStroke(page, square());
        await expectFinalGuess(page, 'square');
    });

    test('pinch-drawing a triangle is guessed as a triangle', async ({ page }) => {
        await drawStroke(page, triangle());
        await expectFinalGuess(page, 'triangle');
    });

    for (const [shape, path] of [
        ['circle', circle()],
        ['triangle', triangle()],
    ] as const) {
        test(`guesses a ${shape} in real time, before the stroke ends (~65% drawn)`, async ({ page }) => {
            const requests = trackPredictRequests(page);
            const part = partial(path, 0.65);

            await hold(page, part[0], true, 2);
            await emitPath(page, part, { pinched: true });
            // Still pinched: keep the hand still while the throttled predictor answers.
            const last = part[part.length - 1];
            const stillPinched = hold(page, last, true, 20);

            await expect(label(page)).toHaveAttribute('data-label', shape);
            await expect(board(page)).toHaveAttribute('data-drawing', 'true');
            await expect(page.getByTestId('live-indicator')).toHaveAttribute('data-live', 'true');
            await expect(board(page)).toHaveAttribute('data-strokes', '0');
            await stillPinched;
            await expect(board(page)).toHaveAttribute('data-drawing', 'true');

            // Several throttled requests went out during this single, still-open stroke.
            expect(requests.count()).toBeGreaterThanOrEqual(3);

            await release(page, last);
            await expect(board(page)).toHaveAttribute('data-strokes', '1');
            await expect(page.getByTestId('live-indicator')).toHaveAttribute('data-live', 'false');
        });
    }

    test('throttles predictions to roughly one per 120 ms while drawing', async ({ page }) => {
        const requests = trackPredictRequests(page);
        const path = circle();
        const started = Date.now();
        await hold(page, path[0], true, 2);
        await emitPath(page, path, { pinched: true });
        const elapsed = Date.now() - started;
        // ~67 frames × 33 ms ≈ 2.2 s → at most ~elapsed/120 + leading call, but clearly more than one.
        expect(requests.count()).toBeGreaterThanOrEqual(5);
        expect(requests.count()).toBeLessThanOrEqual(Math.ceil(elapsed / 120) + 2);
        await release(page, path[path.length - 1]);
    });

    test('open hand moves the cursor without drawing; pinch indicator follows open/closed', async ({ page }) => {
        const pinch = page.getByTestId('pinch-indicator');
        await expect(pinch).toHaveAttribute('data-state', 'none');

        const path: Pt[] = line({ x: 100, y: 100 }, { x: 500, y: 380 }, 30);
        await emitPath(page, path, { pinched: false });
        await expect(pinch).toHaveAttribute('data-state', 'open');
        expect(Number(await pinch.getAttribute('data-ratio'))).toBeGreaterThan(0.5);
        await expect(board(page)).toHaveAttribute('data-points', '0');
        await expect(board(page)).toHaveAttribute('data-strokes', '0');
        await expect(board(page)).toHaveAttribute('data-drawing', 'false');
        const cursor = await board(page).getAttribute('data-cursor');
        expect(cursor).toMatch(/^\d+(\.\d)?,\d+(\.\d)?$/);
        const [cx, cy] = cursor!.split(',').map(Number);
        expect(cx).toBeGreaterThan(400);
        expect(cy).toBeGreaterThan(300);
        await expect(label(page)).toHaveAttribute('data-label', 'none');

        // Close the pinch → starts drawing.
        await hold(page, { x: 500, y: 380 }, true, 2);
        await expect(pinch).toHaveAttribute('data-state', 'closed');
        expect(Number(await pinch.getAttribute('data-ratio'))).toBeLessThan(0.35);
        await expect(board(page)).toHaveAttribute('data-drawing', 'true');
        await emitPath(page, line({ x: 500, y: 380 }, { x: 300, y: 380 }, 15), { pinched: true });

        // Open again → stroke ends.
        await release(page, { x: 300, y: 380 });
        await expect(pinch).toHaveAttribute('data-state', 'open');
        await expect(board(page)).toHaveAttribute('data-drawing', 'false');
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
    });

    test('losing the hand ends the stroke after the grace period', async ({ page }) => {
        const path = partial(circle(), 0.8);
        await hold(page, path[0], true, 2);
        await emitPath(page, path, { pinched: true });
        await expect(board(page)).toHaveAttribute('data-drawing', 'true');

        await loseHand(page);
        await expect(board(page)).toHaveAttribute('data-drawing', 'false');
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
        await expect(board(page)).toHaveAttribute('data-cursor', '');
        await expect(page.getByTestId('pinch-indicator')).toHaveAttribute('data-state', 'none');
        await expect(label(page)).not.toHaveAttribute('data-label', 'none');
    });

    test('a brief tracking dropout (< 200 ms) does not break the stroke', async ({ page }) => {
        const path = circle();
        const firstHalf = path.slice(0, 30);
        await hold(page, path[0], true, 2);
        await emitPath(page, firstHalf, { pinched: true });
        await loseHand(page);
        await page.waitForTimeout(FRAME_MS * 2);
        await emitPath(page, path.slice(30), { pinched: true });
        await expect(board(page)).toHaveAttribute('data-drawing', 'true');
        await expect(board(page)).toHaveAttribute('data-strokes', '0');
        await release(page, path[path.length - 1]);
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
        await expect(label(page)).toHaveAttribute('data-label', 'circle');
    });
});
