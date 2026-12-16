import { expect, test } from '@playwright/test';
import { board, drawStroke, emitPath, hold, hover, label, openFakeHandPage, release } from './support/hand';
import { circle, square, triangle, type Pt } from './support/shapes';

/** Pinch-draws a stroke after moving the open hand there first (no streak from the previous shape). */
async function drawShape(page: Parameters<typeof hover>[0], points: Pt[]): Promise<void> {
    await hover(page, points[0]);
    await drawStroke(page, points);
}

test.describe('several shapes on the same board', () => {
    test.beforeEach(async ({ page }) => {
        await openFakeHandPage(page);
    });

    test('a square, a triangle and a circle side by side get one label each', async ({ page }) => {
        // Gaps (~75 px) are well above the grouping margin (0.15 × the larger side ≈ 22 px per side).
        await drawShape(page, square(100, 240, 65));
        await drawShape(page, triangle(320, 250, 150));
        await drawShape(page, circle(535, 240, 65));
        await expect(board(page)).toHaveAttribute('data-strokes', '3');

        const items = page.locator('[data-testid="board-shapes"] li');
        await expect(items).toHaveCount(3);
        await expect(page.getByTestId('board-shape-0')).toHaveAttribute('data-label', 'square');
        await expect(page.getByTestId('board-shape-1')).toHaveAttribute('data-label', 'triangle');
        await expect(page.getByTestId('board-shape-2')).toHaveAttribute('data-label', 'circle');
        await expect(page.getByTestId('board-shape-2')).toHaveAttribute('data-current', 'true');
        // The big guess is the shape being drawn last.
        await expect(label(page)).toHaveAttribute('data-label', 'circle');

        // Undo drops the circle; the list follows the new response.
        await page.getByTestId('undo-button').click();
        await expect(items).toHaveCount(2);
        await expect(label(page)).toHaveAttribute('data-label', 'triangle');
    });

    test('a stray pinch dot before drawing does not change the guess', async ({ page }) => {
        // One-frame pinch flicker far from the drawing.
        await hover(page, { x: 40, y: 40 });
        await hold(page, { x: 40, y: 40 }, true, 1);
        await hover(page, { x: 40, y: 40 }, 4);
        await expect(board(page)).toHaveAttribute('data-strokes', '0');
        await expect(board(page)).toHaveAttribute('data-points', '0');

        await drawShape(page, circle());
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
        await expect(label(page)).toHaveAttribute('data-label', 'circle');
        const confidence = Number(await page.getByTestId('prediction-confidence').getAttribute('data-value'));
        expect(confidence).toBeGreaterThan(0.5);
    });

    test('a one-frame pinch release mid-stroke keeps a single stroke', async ({ page }) => {
        const path = circle();
        await hover(page, path[0]);
        await hold(page, path[0], true, 2);
        await emitPath(page, path.slice(0, 35), { pinched: true });
        await emitPath(page, [path[34]], { pinched: false });
        await emitPath(page, path.slice(35), { pinched: true });
        await release(page, path[path.length - 1]);
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
        await expect(label(page)).toHaveAttribute('data-label', 'circle');
    });
});
