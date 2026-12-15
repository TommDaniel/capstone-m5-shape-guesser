import { expect, test } from '@playwright/test';
import { openFakeHandPage } from './support/hand';

test.describe('page', () => {
    test('loads with title, side-by-side canvases, model card and fake tracker', async ({ page, request }) => {
        const model = await (await request.get('/api/model')).json();
        await openFakeHandPage(page);

        await expect(page).toHaveTitle(/Que forma é essa\?/);
        await expect(page.getByRole('heading', { level: 1 })).toHaveText('Que forma é essa?');

        const webcam = page.getByTestId('webcam-canvas');
        const boardCanvas = page.getByTestId('board-canvas');
        await expect(webcam).toBeVisible();
        await expect(boardCanvas).toBeVisible();
        await expect(webcam).toHaveAttribute('data-mode', 'fake');

        const w = (await webcam.boundingBox())!;
        const b = (await boardCanvas.boundingBox())!;
        expect(w.x + w.width).toBeLessThanOrEqual(b.x);
        expect(Math.abs(w.y - b.y)).toBeLessThan(5);
        // Both canvases keep the 4:3 aspect ratio.
        expect(w.width / w.height).toBeCloseTo(4 / 3, 1);
        expect(b.width / b.height).toBeCloseTo(4 / 3, 1);

        const card = page.getByTestId('model-card');
        await expect(card).toBeVisible();
        expect(typeof model.test_accuracy).toBe('number');
        await expect(card).toContainText(`${(model.test_accuracy * 100).toFixed(1)}%`);
        await expect(card).toContainText(model.architecture);

        await expect(page.getByTestId('tracker-status')).toHaveAttribute('data-status', 'fake');
        await expect(page.getByTestId('pinch-indicator')).toHaveAttribute('data-state', 'none');
        await expect(page.getByTestId('prediction-label')).toHaveAttribute('data-label', 'none');
        await expect(boardCanvas).toHaveAttribute('data-strokes', '0');
        await expect(page.getByTestId('undo-button')).toBeDisabled();
        await expect(page.getByTestId('clear-button')).toBeEnabled();
    });

    test('stacks the canvases vertically on a narrow (mobile) viewport', async ({ page }) => {
        await page.setViewportSize({ width: 390, height: 844 });
        await openFakeHandPage(page);
        const w = (await page.getByTestId('webcam-canvas').boundingBox())!;
        const b = (await page.getByTestId('board-canvas').boundingBox())!;
        expect(w.y + w.height).toBeLessThanOrEqual(b.y);
    });

    test('real camera path (Chromium fake device) reaches a valid tracker state without crashing', async ({ page }) => {
        test.setTimeout(60_000);
        const errors: string[] = [];
        page.on('pageerror', (err) => errors.push(err.message));

        await page.goto('/');
        const status = page.getByTestId('tracker-status');
        await expect(page.getByTestId('webcam-canvas')).toHaveAttribute('data-mode', 'mediapipe');
        await expect(status).toHaveAttribute('data-status', /^(loading|active|error|no-camera)$/);

        // Give MediaPipe a chance to settle (it downloads WASM + model from a CDN, which may be offline).
        // Any terminal state is acceptable; staying in "loading" for a slow network is also tolerated.
        await expect
            .poll(async () => status.getAttribute('data-status'), { timeout: 30_000 })
            .toMatch(/^(active|error|no-camera)$/)
            .catch(() => undefined);
        await expect(status).toHaveAttribute('data-status', /^(loading|active|error|no-camera)$/);
        test.info().annotations.push({
            type: 'tracker-status',
            description: String(await status.getAttribute('data-status')),
        });

        // The board still works with the mouse whatever the tracker did.
        await expect(page.getByTestId('board-canvas')).toBeVisible();
        expect(errors).toEqual([]);
    });
});
