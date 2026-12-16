import { expect, test } from '@playwright/test';
import { board, drawStroke, hold, holdPalm, hover, label, openFakeHandPage } from './support/hand';
import { circle } from './support/shapes';

test.describe('open palm gesture clears the board', () => {
    test.beforeEach(async ({ page }) => {
        await openFakeHandPage(page);
        await drawStroke(page, circle());
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
        await expect(label(page)).toHaveAttribute('data-label', 'circle');
    });

    test('holding an open palm for 1 s clears the board and the guess, with progress shown', async ({ page }) => {
        const progress = page.getByTestId('palm-clear-progress');
        await expect(progress).toHaveAttribute('data-progress', '0');
        await hover(page, { x: 320, y: 240 });

        await holdPalm(page, { x: 320, y: 240 }, 550);
        const midway = Number(await progress.getAttribute('data-progress'));
        expect(midway).toBeGreaterThan(0.2);
        expect(midway).toBeLessThan(1);
        await expect(progress).toBeVisible();
        await expect(board(page)).toHaveAttribute('data-strokes', '1');

        await holdPalm(page, { x: 320, y: 240 }, 650);
        await expect(board(page)).toHaveAttribute('data-strokes', '0');
        await expect(board(page)).toHaveAttribute('data-points', '0');
        await expect(label(page)).toHaveAttribute('data-label', 'none');
        await expect(progress).toHaveAttribute('data-progress', '0');
        await expect(page.locator('[data-testid="board-shapes"] li')).toHaveCount(0);

        // Still holding the palm does not re-fire; drawing works again right after.
        await holdPalm(page, { x: 320, y: 240 }, 300);
        await expect(progress).toHaveAttribute('data-progress', '0');
        await drawStroke(page, circle());
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
    });

    test('the normal open hand (relaxed pinch) never clears the board', async ({ page }) => {
        await hold(page, { x: 320, y: 240 }, false, 45);
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
        await expect(page.getByTestId('palm-clear-progress')).toHaveAttribute('data-progress', '0');
        await expect(label(page)).toHaveAttribute('data-label', 'circle');
    });
});
