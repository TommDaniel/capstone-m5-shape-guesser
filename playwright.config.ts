import { defineConfig, devices } from '@playwright/test';

const PORT = Number(process.env.E2E_PORT ?? 8000);
const BASE_URL = process.env.E2E_BASE_URL ?? `http://127.0.0.1:${PORT}`;

/**
 * E2E against the real app: Vite assets built into public/build + the Laravel for Rust server
 * (`serve`) with the real model in models/model.json. Hand tracking is driven through the
 * `?tracker=fake` seam (window.__fakeHand); one smoke test uses Chromium's fake camera.
 */
export default defineConfig({
    testDir: './e2e',
    fullyParallel: true,
    forbidOnly: !!process.env.CI,
    retries: process.env.CI ? 1 : 0,
    workers: process.env.CI ? 2 : undefined,
    timeout: 30_000,
    expect: { timeout: 5_000 },
    reporter: [['list'], ['html', { outputFolder: 'playwright-report', open: 'never' }]],
    use: {
        baseURL: BASE_URL,
        trace: 'retain-on-failure',
        screenshot: 'only-on-failure',
        video: 'off',
    },
    projects: [
        {
            name: 'chromium',
            use: {
                ...devices['Desktop Chrome'],
                viewport: { width: 1440, height: 960 },
                permissions: ['camera'],
                launchOptions: {
                    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'],
                },
            },
        },
    ],
    webServer: process.env.E2E_BASE_URL
        ? undefined
        : {
              command: `npm run build && cargo build --release -q && cargo run --release -q -- serve --quiet --host 127.0.0.1 --port ${PORT}`,
              url: `${BASE_URL}/up`,
              reuseExistingServer: !process.env.CI,
              timeout: 600_000,
              stdout: 'ignore',
              stderr: 'pipe',
          },
});
