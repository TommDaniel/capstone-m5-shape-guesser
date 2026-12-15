import { ApiError, isAbortError, predict, type PredictionResult } from './api';
import { countPoints, toPayload, type Stroke } from './strokes';

export interface PredictorCallbacks {
    onStart?: () => void;
    onResult: (result: PredictionResult, roundTripMs: number) => void;
    onError: (error: ApiError) => void;
}

export type PredictFn = typeof predict;

/**
 * Sends predictions while guaranteeing that only the newest request can update the UI:
 * every new request aborts the previous one, and responses that arrive for a stale sequence
 * number are dropped (covers servers/fetch shims that ignore AbortSignal).
 */
export class Predictor {
    private seq = 0;
    private controller: AbortController | null = null;

    constructor(
        private readonly callbacks: PredictorCallbacks,
        private readonly predictFn: PredictFn = predict,
        private readonly now: () => number = () => performance.now(),
    ) {}

    /** Returns false when there was nothing to send. */
    request(strokes: readonly Stroke[]): boolean {
        const payload = toPayload(strokes);
        if (countPoints(payload) === 0) {
            return false;
        }
        this.controller?.abort();
        const controller = new AbortController();
        this.controller = controller;
        const id = ++this.seq;
        const startedAt = this.now();
        this.callbacks.onStart?.();

        this.predictFn(payload, controller.signal).then(
            (result) => {
                if (id !== this.seq) {
                    return;
                }
                this.controller = null;
                this.callbacks.onResult(result, this.now() - startedAt);
            },
            (error: unknown) => {
                if (id !== this.seq || isAbortError(error)) {
                    return;
                }
                this.controller = null;
                this.callbacks.onError(
                    error instanceof ApiError ? error : new ApiError('network', 'Sem conexão com o servidor.'),
                );
            },
        );
        return true;
    }

    /** Aborts the in-flight request and invalidates any response still on its way. */
    cancel(): void {
        this.seq++;
        this.controller?.abort();
        this.controller = null;
    }
}
