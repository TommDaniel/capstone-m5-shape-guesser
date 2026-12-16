import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';
import type { ModelInfo } from '@/types/model';
import ShapeGuesser from '@/pages/ShapeGuesser';

vi.mock('@inertiajs/react', () => ({ Head: () => null }));

const model: ModelInfo = {
    classes: ['circle', 'square', 'triangle'],
    architecture: 'MLP 784-128-64-3 (ReLU, softmax)',
    parameters: 109123,
    test_accuracy: 0.97,
    by_completion: { '0.2-0.4': 0.8 },
    trained_at: '2026-12-15T00:00:00Z',
    seed: 42,
};

const circle = {
    label: 'circle',
    confidence: 0.91,
    probabilities: { circle: 0.91, square: 0.06, triangle: 0.03 },
    points: 57,
    latency_ms: 0.42,
};

function respond(body: unknown, status = 200) {
    return Promise.resolve(new Response(JSON.stringify(body), { status }));
}

let fetchMock: ReturnType<typeof vi.fn>;

function setUrl(search: string) {
    window.history.replaceState({}, '', `/${search}`);
}

function sentStrokes(call = -1): Array<Array<{ x: number; y: number }>> {
    const calls = fetchMock.mock.calls;
    return JSON.parse(calls.at(call)![1].body).strokes;
}

const board = () => screen.getByTestId('board-canvas');

function emitAtBoard(x: number, y: number, pinched: boolean) {
    act(() => {
        const api = window.__fakeHand!;
        api.emit(api.landmarksAtBoard(x, y, pinched));
    });
}

/** Pinch at (x1, y), drag to (x2, y), open the pinch there. */
function pinchLine(x1: number, x2: number, y: number) {
    emitAtBoard(x1, y, true);
    emitAtBoard(x2, y, true);
    emitAtBoard(x2, y, false);
}

beforeEach(() => {
    fetchMock = vi.fn(() => respond(circle));
    vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
    vi.unstubAllGlobals();
    setUrl('');
});

describe('ShapeGuesser (fake tracker)', () => {
    beforeEach(() => setUrl('?tracker=fake'));

    it('renders the empty state with stable test ids', async () => {
        render(<ShapeGuesser model={model} />);
        expect(screen.getByRole('heading', { level: 1 })).toHaveProperty('textContent', 'Que forma é essa?');
        expect(screen.getByTestId('prediction-label').textContent).toBe('Desenhe algo…');
        expect(screen.getByTestId('prediction-label').dataset.label).toBe('none');
        expect(screen.getByTestId('prediction-confidence').dataset.value).toBe('0.0000');
        for (const shape of ['circle', 'square', 'triangle']) {
            expect(screen.getByTestId(`prob-${shape}`).dataset.value).toBe('0.0000');
        }
        expect(screen.getByTestId('webcam-canvas').dataset.mode).toBe('fake');
        expect(screen.getByTestId('pinch-indicator').dataset.state).toBe('none');
        await waitFor(() => expect(screen.getByTestId('tracker-status').dataset.status).toBe('fake'));
        expect(screen.getByTestId('tracker-status').textContent).toBe('fake');
        expect(screen.getByTestId('model-card').textContent).toContain('97.0%');
        expect(window.__fakeHand).toBeDefined();
    });

    it('draws with a pinch, predicts live and finalizes when the pinch opens', async () => {
        render(<ShapeGuesser model={model} />);
        emitAtBoard(100, 100, false);
        expect(screen.getByTestId('pinch-indicator').dataset.state).toBe('open');
        expect(board().dataset.cursor).toBe('100.0,100.0');
        expect(fetchMock).not.toHaveBeenCalled();

        emitAtBoard(100, 100, true);
        expect(screen.getByTestId('pinch-indicator').dataset.state).toBe('closed');
        expect(board().dataset.drawing).toBe('true');
        expect(screen.getByTestId('live-indicator').dataset.live).toBe('true');
        expect(fetchMock).toHaveBeenCalledTimes(1);

        for (let i = 1; i <= 10; i++) {
            emitAtBoard(100 + i * 20, 100 + i * 5, true);
        }
        await waitFor(() => expect(screen.getByTestId('prediction-label').textContent).toBe('Círculo'));
        expect(screen.getByTestId('prediction-confidence').textContent).toBe('91%');
        expect(screen.getByTestId('prob-circle').dataset.value).toBe('0.9100');
        expect(screen.getByTestId('prob-square').textContent).toContain('6.0%');

        emitAtBoard(320, 160, false);
        expect(board().dataset.drawing).toBe('false');
        expect(board().dataset.strokes).toBe('1');
        await waitFor(() => expect(screen.getByTestId('live-indicator').dataset.live).toBe('false'));
        const strokes = sentStrokes();
        expect(strokes).toHaveLength(1);
        expect(strokes[0].length).toBeGreaterThan(5);
        expect(screen.getByTestId('prediction-latency').textContent).toContain('no modelo');
        expect(screen.getByText(/Palpite: Círculo, 91% de confiança/)).toBeDefined();
    });

    it('ends the stroke when the hand disappears for more than 200 ms', async () => {
        render(<ShapeGuesser model={model} />);
        emitAtBoard(100, 100, true);
        emitAtBoard(200, 200, true);
        act(() => window.__fakeHand!.emit(null));
        expect(board().dataset.drawing).toBe('true');
        await waitFor(() => expect(board().dataset.drawing).toBe('false'), { timeout: 1000 });
        expect(board().dataset.strokes).toBe('1');
        expect(board().dataset.cursor).toBe('');
        expect(screen.getByTestId('pinch-indicator').dataset.state).toBe('none');
    });

    it('keeps the stroke alive through a short tracking dropout', async () => {
        render(<ShapeGuesser model={model} />);
        emitAtBoard(100, 100, true);
        act(() => window.__fakeHand!.emit(null));
        act(() => window.__fakeHand!.emit(null));
        emitAtBoard(150, 100, true);
        await new Promise((r) => setTimeout(r, 260));
        expect(board().dataset.drawing).toBe('true');
    });

    it('draws with the mouse, undoes and clears via buttons and keyboard', async () => {
        render(<ShapeGuesser model={model} />);
        const canvas = board();
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
            left: 0,
            top: 0,
            width: 320,
            height: 240,
            right: 320,
            bottom: 240,
            x: 0,
            y: 0,
            toJSON: () => ({}),
        });

        fireEvent.pointerDown(canvas, { pointerType: 'mouse', button: 2, clientX: 10, clientY: 10 });
        expect(canvas.dataset.drawing).toBe('false');

        const strokeAt = (y: number) => {
            fireEvent.pointerDown(canvas, { pointerType: 'mouse', button: 0, clientX: 10, clientY: y, pointerId: 1 });
            fireEvent.pointerMove(canvas, { pointerType: 'mouse', clientX: 60, clientY: y, pointerId: 1 });
            fireEvent.pointerMove(canvas, { pointerType: 'mouse', clientX: 110, clientY: y + 20, pointerId: 1 });
            fireEvent.pointerUp(canvas, { pointerType: 'mouse', pointerId: 1 });
        };
        strokeAt(20);
        expect(canvas.dataset.strokes).toBe('1');
        expect(canvas.dataset.points).toBe('3');
        expect(sentStrokes()[0][0]).toEqual({ x: 20, y: 40 });

        strokeAt(100);
        expect(canvas.dataset.strokes).toBe('2');

        fireEvent.click(screen.getByTestId('undo-button'));
        expect(canvas.dataset.strokes).toBe('1');
        expect(sentStrokes()).toHaveLength(1);

        fireEvent.keyDown(window, { key: 'z' });
        expect(canvas.dataset.strokes).toBe('0');
        expect(screen.getByTestId('prediction-label').textContent).toBe('Desenhe algo…');

        strokeAt(50);
        fireEvent.keyDown(window, { key: 'Escape' });
        expect(canvas.dataset.strokes).toBe('0');

        strokeAt(50);
        fireEvent.keyDown(window, { key: 'c', ctrlKey: true });
        expect(canvas.dataset.strokes).toBe('1');
        fireEvent.keyDown(window, { key: 'C' });
        expect(canvas.dataset.strokes).toBe('0');

        strokeAt(50);
        fireEvent.click(screen.getByTestId('clear-button'));
        expect(canvas.dataset.strokes).toBe('0');
        expect(screen.getByTestId('prediction-label').dataset.label).toBe('none');
    });

    it('uses coalesced pointer samples and ends on pointer cancel', () => {
        render(<ShapeGuesser model={model} />);
        const canvas = board();
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 640, 480));
        fireEvent.pointerDown(canvas, { pointerType: 'pen', clientX: 10, clientY: 10 });
        const move = new MouseEvent('pointermove', { bubbles: true, clientX: 0, clientY: 0 });
        Object.assign(move, {
            getCoalescedEvents: () => [
                { clientX: 20, clientY: 10 },
                { clientX: 30, clientY: 10 },
            ],
        });
        fireEvent(canvas, move);
        expect(canvas.dataset.points).toBe('3');
        fireEvent.pointerCancel(canvas);
        expect(canvas.dataset.drawing).toBe('false');
    });

    it('ignores shortcuts typed into editable fields', () => {
        render(
            <>
                <input data-testid="field" />
                <ShapeGuesser model={model} />
            </>,
        );
        pinchLine(100, 200, 100);
        fireEvent.keyDown(screen.getByTestId('field'), { key: 'c' });
        fireEvent.keyDown(window, { key: 'c', altKey: true });
        expect(board().dataset.strokes).toBe('1');
    });

    it('shows API errors without losing the drawing', async () => {
        fetchMock.mockImplementation(() => respond({ message: 'x' }, 503));
        render(<ShapeGuesser model={model} />);
        pinchLine(100, 200, 100);
        await waitFor(() =>
            expect(screen.getByTestId('prediction-error').textContent).toBe(
                'Modelo indisponível no servidor no momento.',
            ),
        );
        expect(board().dataset.strokes).toBe('1');

        fetchMock.mockImplementation(() => Promise.reject(new TypeError('offline')));
        pinchLine(100, 200, 200);
        await waitFor(() =>
            expect(screen.getByTestId('prediction-error').textContent).toBe('Sem conexão com o servidor.'),
        );
    });

    it('shows a "keep drawing" message when the server needs more ink', async () => {
        fetchMock.mockImplementation(() =>
            respond({ label: null, confidence: 0, probabilities: { circle: 0, square: 0, triangle: 0 }, points: 2 }),
        );
        render(<ShapeGuesser model={null} />);
        pinchLine(100, 160, 100);
        await waitFor(() => expect(screen.getByTestId('prediction-label').textContent).toBe('Continue desenhando…'));
        expect(screen.getByTestId('prediction-label').dataset.label).toBe('none');
        expect(screen.getByTestId('model-card').textContent).toContain('não chegaram');
    });
});

describe('ShapeGuesser v2 (palm gesture, board shapes)', () => {
    beforeEach(() => setUrl('?tracker=fake'));

    function emitPalm(x: number, y: number) {
        act(() => {
            const api = window.__fakeHand!;
            api.emit(api.palmAtBoard(x, y));
        });
    }

    it('clears the board and the guess after an open palm is held for 1 s', async () => {
        render(<ShapeGuesser model={model} />);
        pinchLine(100, 300, 100);
        await waitFor(() => expect(screen.getByTestId('prediction-label').dataset.label).toBe('circle'));
        const progress = screen.getByTestId('palm-clear-progress');
        expect(progress.dataset.progress).toBe('0');

        emitPalm(300, 200);
        await new Promise((r) => setTimeout(r, 500));
        emitPalm(300, 200);
        expect(Number(progress.dataset.progress)).toBeGreaterThan(0.3);
        expect(board().dataset.strokes).toBe('1');

        await new Promise((r) => setTimeout(r, 550));
        emitPalm(300, 200);
        expect(board().dataset.strokes).toBe('0');
        expect(progress.dataset.progress).toBe('0');
        expect(screen.getByTestId('prediction-label').dataset.label).toBe('none');
    });

    it('labels every shape on the board from the response', async () => {
        const bbox = { x: 40, y: 50, width: 120, height: 118 };
        fetchMock.mockImplementation(() =>
            respond({
                ...circle,
                shapes: [
                    { label: 'square', confidence: 0.99, probabilities: circle.probabilities, bbox, current: false },
                    { ...circle, bbox: { ...bbox, x: 300 }, strokes: [1], current: true },
                ],
            }),
        );
        render(<ShapeGuesser model={model} />);
        const ctx = (board() as HTMLCanvasElement).getContext('2d') as unknown as {
            strokeRect: ReturnType<typeof vi.fn>;
            fillText: ReturnType<typeof vi.fn>;
        };
        pinchLine(100, 300, 100);
        await waitFor(() => expect(screen.getByTestId('board-shapes').dataset.count).toBe('2'));
        expect(screen.getByTestId('board-shape-0').dataset.label).toBe('square');
        expect(screen.getByTestId('board-shape-1').dataset.label).toBe('circle');
        expect(ctx.fillText).toHaveBeenCalledWith('Quadrado 99%', expect.any(Number), expect.any(Number));
        expect(ctx.fillText).toHaveBeenCalledWith('Círculo 91%', expect.any(Number), expect.any(Number));

        fireEvent.click(screen.getByTestId('clear-button'));
        expect(screen.getByTestId('board-shapes').dataset.count).toBe('0');
    });
});

describe('ShapeGuesser (MediaPipe tracker)', () => {
    it('falls back to pointer drawing when there is no camera', async () => {
        Object.defineProperty(navigator, 'mediaDevices', { value: undefined, configurable: true });
        render(<ShapeGuesser model={model} />);
        expect(screen.getByTestId('tracker-status').dataset.status).toBe('loading');
        expect(screen.getByTestId('tracker-status').textContent).toBe('carregando');
        await waitFor(() => expect(screen.getByTestId('tracker-status').dataset.status).toBe('no-camera'));
        expect(screen.getByTestId('tracker-status').textContent).toBe('sem câmera');
        expect(screen.getByTestId('tracker-message').textContent).toContain('mouse');
        expect(window.__fakeHand).toBeUndefined();
    });
});
