import { isShape, SHAPES, type Shape } from './shapes';
import type { Stroke } from './strokes';

export const PREDICT_URL = '/api/predict';

export interface PredictionResult {
    label: Shape | null;
    confidence: number;
    probabilities: Record<Shape, number>;
    points: number;
    /** Server-side inference time reported by the API. */
    latencyMs: number | null;
}

export type ApiErrorKind = 'validation' | 'unavailable' | 'network' | 'http' | 'invalid-response';

export class ApiError extends Error {
    constructor(
        readonly kind: ApiErrorKind,
        message: string,
        readonly status?: number,
    ) {
        super(message);
        this.name = 'ApiError';
    }
}

function finite(value: unknown, fallback = 0): number {
    return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

export function parsePrediction(body: unknown): PredictionResult {
    if (typeof body !== 'object' || body === null) {
        throw new ApiError('invalid-response', 'Resposta inesperada do servidor.');
    }
    const data = body as Record<string, unknown>;
    const rawProbs = (typeof data.probabilities === 'object' && data.probabilities) || {};
    const probabilities = Object.fromEntries(
        SHAPES.map((shape) => [shape, finite((rawProbs as Record<string, unknown>)[shape])]),
    ) as Record<Shape, number>;
    return {
        label: isShape(data.label) ? data.label : null,
        confidence: finite(data.confidence),
        probabilities,
        points: finite(data.points),
        latencyMs: typeof data.latency_ms === 'number' && Number.isFinite(data.latency_ms) ? data.latency_ms : null,
    };
}

function xsrfToken(): string | null {
    if (typeof document === 'undefined') {
        return null;
    }
    const match = document.cookie.match(/(?:^|;\s*)XSRF-TOKEN=([^;]+)/);
    return match ? decodeURIComponent(match[1]) : null;
}

export function errorForStatus(status: number): ApiError {
    if (status === 422) {
        return new ApiError('validation', 'O servidor recusou o desenho (dados inválidos).', status);
    }
    if (status === 503) {
        return new ApiError('unavailable', 'Modelo indisponível no servidor no momento.', status);
    }
    return new ApiError('http', `Falha no servidor (HTTP ${status}).`, status);
}

export async function predict(
    strokes: Stroke[],
    signal?: AbortSignal,
    fetchImpl: typeof fetch = fetch,
): Promise<PredictionResult> {
    const headers: Record<string, string> = {
        'Content-Type': 'application/json',
        Accept: 'application/json',
    };
    const token = xsrfToken();
    if (token) {
        headers['X-XSRF-TOKEN'] = token;
    }

    let response: Response;
    try {
        response = await fetchImpl(PREDICT_URL, {
            method: 'POST',
            headers,
            body: JSON.stringify({ strokes }),
            signal,
        });
    } catch (error) {
        if (isAbortError(error)) {
            throw error;
        }
        throw new ApiError('network', 'Sem conexão com o servidor.');
    }

    if (!response.ok) {
        throw errorForStatus(response.status);
    }

    let body: unknown;
    try {
        body = await response.json();
    } catch (error) {
        if (isAbortError(error)) {
            throw error;
        }
        throw new ApiError('invalid-response', 'Resposta inesperada do servidor.');
    }
    return parsePrediction(body);
}

export function isAbortError(error: unknown): boolean {
    return typeof error === 'object' && error !== null && (error as { name?: unknown }).name === 'AbortError';
}
