import { expect, test } from '@playwright/test';
import { board, drawStroke, label, openFakeHandPage } from './support/hand';
import { circle } from './support/shapes';

test.describe('prediction API failures in the UI', () => {
    const cases = [
        {
            status: 503,
            body: { error: 'model_unavailable', message: 'Model not loaded.' },
            text: 'Modelo indisponível',
        },
        {
            status: 422,
            body: {
                message: 'The strokes field is required.',
                errors: { strokes: ['The strokes field is required.'] },
            },
            text: 'O servidor recusou o desenho',
        },
        { status: 500, body: { message: 'boom' }, text: 'Falha no servidor (HTTP 500)' },
    ];

    for (const { status, body, text } of cases) {
        test(`HTTP ${status} shows an error and keeps the drawing`, async ({ page }) => {
            await page.route('**/api/predict', (route) =>
                route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) }),
            );
            await openFakeHandPage(page);
            await drawStroke(page, circle());

            await expect(page.getByTestId('prediction-error')).toContainText(text);
            await expect(board(page)).toHaveAttribute('data-strokes', '1');
            expect(Number(await board(page).getAttribute('data-points'))).toBeGreaterThan(30);
            await expect(label(page)).toHaveAttribute('data-label', 'none');
        });
    }

    test('network failure shows an offline error', async ({ page }) => {
        await page.route('**/api/predict', (route) => route.abort('connectionrefused'));
        await openFakeHandPage(page);
        await drawStroke(page, circle());
        await expect(page.getByTestId('prediction-error')).toContainText('Sem conexão com o servidor');
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
    });

    test('keeps the last good guess when a later request fails, and recovers', async ({ page }) => {
        let fail = false;
        await page.route('**/api/predict', (route) =>
            fail
                ? route.fulfill({ status: 503, contentType: 'application/json', body: '{"error":"model_unavailable"}' })
                : route.continue(),
        );
        await openFakeHandPage(page);
        await drawStroke(page, circle());
        await expect(label(page)).toHaveAttribute('data-label', 'circle');

        fail = true;
        await drawStroke(page, circle(320, 240, 60, 32));
        await expect(page.getByTestId('prediction-error')).toContainText('Modelo indisponível');
        await expect(board(page)).toHaveAttribute('data-strokes', '2');
        await expect(label(page)).toHaveAttribute('data-label', 'circle');

        fail = false;
        await page.keyboard.press('z');
        await expect(board(page)).toHaveAttribute('data-strokes', '1');
        await expect(page.getByTestId('prediction-error')).toHaveCount(0);
        await expect(label(page)).toHaveAttribute('data-label', 'circle');
    });
});
