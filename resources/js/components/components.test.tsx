import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vite-plus/test';
import Error from '@/pages/Error';
import { ModelCard } from './ModelCard';
import { PinchIndicator } from './PinchIndicator';
import { PredictionPanel } from './PredictionPanel';

describe('ModelCard', () => {
    it('reads canonical top-level metrics from metrics.json', () => {
        render(
            <ModelCard
                model={{
                    architecture: 'MLP 784-128-64-3',
                    parameters: 108931,
                    test_accuracy: 0.964,
                    by_completion: { '0.4-0.6': 0.957, '0.2-0.4': 0.8571, odd: 0.5, bad: Number.NaN },
                    early_guess: { mean_completion: 0.21 },
                    trained_at: '2026-12-15T00:00:00Z',
                    metrics: { test_accuracy: 0.1, by_completion: { '0.0-0.1': 0.1 } },
                }}
            />,
        );
        const card = screen.getByTestId('model-card');
        expect(card.textContent).toContain('MLP 784-128-64-3');
        expect(card.textContent).toContain('96.4%');
        expect(card.textContent).not.toContain('10.0%');
        expect(card.textContent).toContain('108.931');
        expect(card.textContent).toContain('2026');
        expect(screen.getByTestId('model-early-guess').textContent).toContain('21%');
        const items = Array.from(card.querySelectorAll('li')).map((li) => li.textContent);
        expect(items).toEqual(['20–40%85.7%', '40–60%95.7%', 'odd50.0%']);
    });

    it('falls back to the legacy nested metrics object', () => {
        render(
            <ModelCard
                model={{
                    metrics: {
                        test_accuracy: 0.97,
                        by_completion: { '0.25-0.5': 0.8 },
                        early_guess_mean_completion: 0.3,
                    },
                }}
            />,
        );
        const card = screen.getByTestId('model-card');
        expect(card.textContent).toContain('97.0%');
        expect(card.textContent).toContain('25–50%');
        expect(screen.getByTestId('model-early-guess').textContent).toContain('30%');
    });

    it('tolerates partial metadata', () => {
        render(<ModelCard model={{ trained_at: 'not a date' }} />);
        const card = screen.getByTestId('model-card');
        expect(card.textContent).toContain('não informada');
        expect(card.textContent).toContain('n/d');
        expect(card.textContent).not.toContain('Treinado em');
        expect(screen.queryByTestId('model-early-guess')).toBeNull();
    });
});

describe('PinchIndicator', () => {
    it('renders each state', () => {
        const { rerender } = render(<PinchIndicator state="closed" ratio={0.12} />);
        expect(screen.getByTestId('pinch-indicator').textContent).toContain('razão 0.12');
        rerender(<PinchIndicator state="none" ratio={null} />);
        expect(screen.getByTestId('pinch-indicator').dataset.ratio).toBe('');
    });
});

describe('PredictionPanel', () => {
    it('formats slow round trips and omits server latency when absent', () => {
        render(
            <PredictionPanel
                hasInk
                isDrawing={false}
                prediction={{
                    pending: false,
                    live: false,
                    error: null,
                    roundTripMs: 135.6,
                    result: {
                        label: 'triangle',
                        confidence: 0.5,
                        probabilities: { circle: 0.2, square: 0.3, triangle: 0.5 },
                        points: 12,
                        latencyMs: null,
                    },
                }}
            />,
        );
        expect(screen.getByTestId('prediction-latency').textContent).toBe('136 ms ida e volta');
        expect(screen.getByTestId('prediction-label').textContent).toBe('Triângulo');
    });
});

describe('Error page', () => {
    it('shows status and message', () => {
        render(<Error error={{ status: 404, message: 'Não encontrado' }} />);
        expect(screen.getByText('404')).toBeDefined();
        expect(screen.getByText('Não encontrado')).toBeDefined();
    });
});
