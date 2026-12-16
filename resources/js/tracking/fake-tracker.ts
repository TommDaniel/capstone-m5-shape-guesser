import { landmarksAt, landmarksAtBoard, palmAt, palmAtBoard } from '../lib/fake-hand';
import { LANDMARK_COUNT, type HandFrame, type HandLandmark, type HandTracker } from './types';

export interface FakeHandApi {
    /** Feeds one frame: 21 normalized `{x,y,z}` landmarks (MediaPipe order) or null (no hand). */
    emit(landmarks: HandLandmark[] | null): void;
    /** Helper: synthetic landmarks with the pinch midpoint at normalized camera (x, y). */
    landmarksAt(x: number, y: number, pinched: boolean): HandLandmark[];
    /** Helper: synthetic landmarks whose cursor lands on logical board px (x, y) in 640×480. */
    landmarksAtBoard(x: number, y: number, pinched: boolean): HandLandmark[];
    /** Helper: open palm (all fingers spread, thumb–index ratio ≈ 1.3) at normalized camera (x, y). */
    palmAt(x: number, y: number): HandLandmark[];
    /** Helper: open palm whose cursor lands on logical board px (x, y). Held 1 s, it clears the board. */
    palmAtBoard(x: number, y: number): HandLandmark[];
}

declare global {
    interface Window {
        __fakeHand?: FakeHandApi;
    }
}

export function normalizeLandmarks(input: unknown): HandLandmark[] {
    if (!Array.isArray(input) || input.length !== LANDMARK_COUNT) {
        throw new TypeError(`__fakeHand.emit espera ${LANDMARK_COUNT} landmarks ou null.`);
    }
    return input.map((point: unknown, index) => {
        const p = point as Partial<HandLandmark> | null;
        if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) {
            throw new TypeError(`Landmark ${index} inválido: x e y devem ser números finitos.`);
        }
        return { x: Number(p.x), y: Number(p.y), z: Number.isFinite(p.z) ? Number(p.z) : 0 };
    });
}

/**
 * Test seam (`?tracker=fake`): never touches the camera or MediaPipe. Frames come from
 * `window.__fakeHand.emit(...)` and flow through exactly the same pipeline as the real tracker.
 */
export class FakeHandTracker implements HandTracker {
    readonly kind = 'fake' as const;
    readonly video = null;
    private api: FakeHandApi | null = null;

    constructor(
        private readonly target: Window = window,
        private readonly now: () => number = () => performance.now(),
    ) {}

    start(onFrame: (frame: HandFrame) => void): Promise<void> {
        const api: FakeHandApi = {
            emit: (landmarks) => {
                onFrame({
                    landmarks: landmarks === null || landmarks === undefined ? null : normalizeLandmarks(landmarks),
                    timestamp: this.now(),
                });
            },
            landmarksAt: (x, y, pinched) => landmarksAt({ x, y }, pinched),
            landmarksAtBoard: (x, y, pinched) => landmarksAtBoard({ x, y }, pinched),
            palmAt: (x, y) => palmAt({ x, y }),
            palmAtBoard: (x, y) => palmAtBoard({ x, y }),
        };
        this.api = api;
        this.target.__fakeHand = api;
        return Promise.resolve();
    }

    stop(): void {
        if (this.api && this.target.__fakeHand === this.api) {
            delete this.target.__fakeHand;
        }
        this.api = null;
    }
}
