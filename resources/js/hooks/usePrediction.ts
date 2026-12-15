import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { predict, type PredictionResult } from '@/lib/api';
import { Predictor, type PredictFn } from '@/lib/predictor';
import type { Stroke } from '@/lib/strokes';
import { throttle } from '@/lib/throttle';

export const PREDICT_THROTTLE_MS = 120;

export interface PredictionState {
    result: PredictionResult | null;
    error: string | null;
    /** A request is in flight. */
    pending: boolean;
    /** The visible guess comes from a stroke still being drawn. */
    live: boolean;
    roundTripMs: number | null;
}

const INITIAL: PredictionState = { result: null, error: null, pending: false, live: false, roundTripMs: null };

export interface PredictionController extends PredictionState {
    /** Throttled live prediction while drawing. */
    schedule: (strokes: Stroke[]) => void;
    /** Immediate prediction (stroke end / undo); cancels any pending throttled call. */
    finalize: (strokes: Stroke[]) => void;
    reset: () => void;
}

export function usePrediction(predictFn: PredictFn = predict, wait = PREDICT_THROTTLE_MS): PredictionController {
    const [state, setState] = useState<PredictionState>(INITIAL);
    const liveRef = useRef(false);

    const predictor = useMemo(
        () =>
            new Predictor(
                {
                    onStart: () => setState((s) => ({ ...s, pending: true })),
                    onResult: (result, roundTripMs) =>
                        setState({ result, error: null, pending: false, live: liveRef.current, roundTripMs }),
                    onError: (error) => setState((s) => ({ ...s, error: error.message, pending: false })),
                },
                predictFn,
            ),
        [predictFn],
    );

    const throttled = useMemo(
        () =>
            throttle((strokes: Stroke[]) => {
                liveRef.current = true;
                predictor.request(strokes);
            }, wait),
        [predictor, wait],
    );

    useEffect(
        () => () => {
            throttled.cancel();
            predictor.cancel();
        },
        [throttled, predictor],
    );

    const schedule = useCallback((strokes: Stroke[]) => throttled(strokes), [throttled]);

    const reset = useCallback(() => {
        throttled.cancel();
        predictor.cancel();
        liveRef.current = false;
        setState(INITIAL);
    }, [throttled, predictor]);

    const finalize = useCallback(
        (strokes: Stroke[]) => {
            throttled.cancel();
            liveRef.current = false;
            if (!predictor.request(strokes)) {
                reset();
            }
        },
        [throttled, predictor, reset],
    );

    return { ...state, schedule, finalize, reset };
}
