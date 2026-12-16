import { isShape, SHAPES, type Shape } from './shapes';
import type { Stroke } from './strokes';

export const PREDICT_URL = '/api/predict';

export interface BBox {
    x: number;
    y: number;
    width: number;
    height: number;
}

/** One group of strokes on the board, classified on its own (`shapes[]` in the response). */
export interface BoardShape {
    label: Shape | null;
    confidence: number;
    probabilities: Record<Shape, number>;
    /** Same logical 640×480 space as the strokes sent. */
    bbox: BBox;
    /** Indices into the non-empty strokes that were sent. */
    strokes: number[];
    points: number;
    /** The group holding the latest stroke (what the user is drawing now). */
    current: boolean;
}

export interface PredictionResult {
    label: Shape | null;
    confidence: number;
    probabilities: Record<Shape, number>;
    points: number;
    /** Server-side inference time reported by the API. */
    latencyMs: number | null;
    /** Every shape on the board; [] when the server sends none (or an older server omits the field). */
    shapes: BoardShape[];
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

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null;
}

function parseProbabilities(raw: unknown): Record<Shape, number> {
    const probs = isRecord(raw) ? raw : {};
    return Object.fromEntries(SHAPES.map((shape) => [shape, finite(probs[shape])])) as Record<Shape, number>;
}

function parseBBox(raw: unknown): BBox | null {
    if (!isRecord(raw)) {
        return null;
    }
    const values = [raw.x, raw.y, raw.width, raw.height];
    if (!values.every((v) => typeof v === 'number' && Number.isFinite(v))) {
        return null;
    }
    const [x, y, width, height] = values as number[];
    return { x, y, width, height };
}

/** Malformed entries (no usable bbox) are skipped rather than failing the whole response. */
function parseShapes(raw: unknown): BoardShape[] {
    if (!Array.isArray(raw)) {
        return [];
    }
    return raw.flatMap((item: unknown) => {
        const bbox = isRecord(item) ? parseBBox(item.bbox) : null;
        if (!isRecord(item) || !bbox) {
            return [];
        }
        return [
            {
                label: isShape(item.label) ? item.label : null,
                confidence: finite(item.confidence),
                probabilities: parseProbabilities(item.probabilities),
                bbox,
                strokes: Array.isArray(item.strokes) ? item.strokes.filter(Number.isInteger) : [],
                points: finite(item.points),
                current: item.current === true,
            },
        ];
    });
}

export function parsePrediction(body: unknown): PredictionResult {
    if (!isRecord(body)) {
        throw new ApiError('invalid-response', 'Resposta inesperada do servidor.');
    }
    return {
        label: isShape(body.label) ? body.label : null,
        confidence: finite(body.confidence),
        probabilities: parseProbabilities(body.probabilities),
        points: finite(body.points),
        latencyMs: typeof body.latency_ms === 'number' && Number.isFinite(body.latency_ms) ? body.latency_ms : null,
        shapes: parseShapes(body.shapes),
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
