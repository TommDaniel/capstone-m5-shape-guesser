import { expect, test } from '@playwright/test';
import { board, drawStroke, drawWithMouse, label, openFakeHandPage, readProbabilities } from './support/hand';
import { circle, line, square } from './support/shapes';

test.describe('board controls and mouse fallback', () => {
    test.beforeEach(async ({ page }) => {
        await openFakeHandPage(page);
    });

    test('mouse drawing produces a prediction', async ({ page }) => {
        await drawWithMouse(page, circle(320, 240, 160, 48));
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
        await expect(board(page)).toHaveAttribute('data-drawing', 'false');
        await expect(label(page)).toHaveAttribute('data-label', 'circle');
        const p = await readProbabilities(page);
        expect(p.circle + p.square + p.triangle).toBeCloseTo(1, 2);
    });

    test('clear button empties the board and resets the guess', async ({ page }) => {
        await drawStroke(page, circle());
        await expect(label(page)).toHaveAttribute('data-label', 'circle');

        await page.getByTestId('clear-button').click();
        await expect(board(page)).toHaveAttribute('data-strokes', '0');
        await expect(board(page)).toHaveAttribute('data-points', '0');
        await expect(label(page)).toHaveAttribute('data-label', 'none');
        await expect(page.getByTestId('prediction-confidence')).toHaveAttribute('data-value', '0.0000');
        await expect(page.getByTestId('prob-circle')).toHaveAttribute('data-value', '0.0000');
        await expect(page.getByTestId('undo-button')).toBeDisabled();
    });

    for (const key of ['c', 'Escape']) {
        test(`keyboard "${key}" clears the board`, async ({ page }) => {
            await drawWithMouse(page, square());
            await expect(label(page)).not.toHaveAttribute('data-label', 'none');
            await page.keyboard.press(key);
            await expect(board(page)).toHaveAttribute('data-strokes', '0');
            await expect(label(page)).toHaveAttribute('data-label', 'none');
        });
    }

    test('Z and the undo button remove the last stroke', async ({ page }) => {
        await drawWithMouse(page, circle(320, 240, 150, 48));
        await expect(label(page)).toHaveAttribute('data-label', 'circle');
        const pointsAfterFirst = Number(await board(page).getAttribute('data-points'));

        await drawWithMouse(page, line({ x: 60, y: 450 }, { x: 600, y: 450 }, 20));
        await expect(board(page)).toHaveAttribute('data-strokes', '2');

        await page.keyboard.press('z');
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
        await expect(board(page)).toHaveAttribute('data-points', String(pointsAfterFirst));
        await expect(label(page)).toHaveAttribute('data-label', 'circle');

        await page.getByTestId('undo-button').click();
        await expect(board(page)).toHaveAttribute('data-strokes', '0');
        await expect(label(page)).toHaveAttribute('data-label', 'none');
        await expect(page.getByTestId('undo-button')).toBeDisabled();
    });

    test('Ctrl+Z undoes as well', async ({ page }) => {
        await drawWithMouse(page, circle(320, 240, 150, 48));
        await drawWithMouse(page, circle(320, 240, 60, 24));
        await expect(board(page)).toHaveAttribute('data-strokes', '2');
        await page.keyboard.press('Control+z');
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
    });
});
