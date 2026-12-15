import { useEffect, useRef, useState } from 'react';
import { createTracker as defaultCreateTracker, type TrackerMode } from '@/tracking';
import { TrackerError, type HandFrame, type HandTracker, type TrackerStatus } from '@/tracking/types';

export interface HandTrackerState {
    status: TrackerStatus;
    message: string | null;
    tracker: HandTracker | null;
}

export function useHandTracker(
    mode: TrackerMode,
    onFrame: (frame: HandFrame) => void,
    createTracker: (mode: TrackerMode) => HandTracker = defaultCreateTracker,
): HandTrackerState {
    const [state, setState] = useState<HandTrackerState>({
        status: mode === 'fake' ? 'fake' : 'loading',
        message: null,
        tracker: null,
    });
    const frameRef = useRef(onFrame);
    frameRef.current = onFrame;
    const factoryRef = useRef(createTracker);

    useEffect(() => {
        let cancelled = false;
        const tracker = factoryRef.current(mode);
        setState({ status: mode === 'fake' ? 'fake' : 'loading', message: null, tracker });

        tracker
            .start((frame) => frameRef.current(frame))
            .then(
                () => {
                    if (!cancelled) {
                        setState({ status: mode === 'fake' ? 'fake' : 'active', message: null, tracker });
                    }
                },
                (error: unknown) => {
                    if (cancelled) {
                        return;
                    }
                    const noCamera = error instanceof TrackerError && error.kind === 'no-camera';
                    setState({
                        status: noCamera ? 'no-camera' : 'error',
                        message: error instanceof Error ? error.message : String(error),
                        tracker,
                    });
                },
            );

        return () => {
            cancelled = true;
            tracker.stop();
        };
    }, [mode]);

    return state;
}
