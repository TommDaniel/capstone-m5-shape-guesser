export interface HandLandmark {
    x: number;
    y: number;
    z: number;
}

export interface HandFrame {
    /** 21 normalized landmarks (MediaPipe order) or null when no hand is visible. */
    landmarks: HandLandmark[] | null;
    /** Milliseconds, monotonic (performance.now()). */
    timestamp: number;
    /** Camera frame width / height; omitted means 4:3 (same as the board). */
    aspect?: number;
}

export type TrackerStatus = 'loading' | 'active' | 'no-camera' | 'error' | 'fake';

export interface HandTracker {
    readonly kind: 'mediapipe' | 'fake';
    /** Video element feeding the tracker (null for the fake tracker). */
    readonly video: HTMLVideoElement | null;
    start(onFrame: (frame: HandFrame) => void): Promise<void>;
    stop(): void;
}

export type TrackerErrorKind = 'no-camera' | 'model';

export class TrackerError extends Error {
    constructor(
        readonly kind: TrackerErrorKind,
        message: string,
    ) {
        super(message);
        this.name = 'TrackerError';
    }
}

export const LANDMARK_COUNT = 21;

/** Pairs of landmark indices forming the hand skeleton (same topology as MediaPipe HAND_CONNECTIONS). */
export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],
    [0, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [5, 9],
    [9, 10],
    [10, 11],
    [11, 12],
    [9, 13],
    [13, 14],
    [14, 15],
    [15, 16],
    [13, 17],
    [0, 17],
    [17, 18],
    [18, 19],
    [19, 20],
];
