import type { HandLandmarker } from '@mediapipe/tasks-vision';
import { TrackerError, type HandFrame, type HandTracker } from './types';

/** Must match the installed @mediapipe/tasks-vision version (asserted by a unit test). */
export const MEDIAPIPE_VERSION = '1.4.0';
export const MEDIAPIPE_WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
export const HAND_MODEL_URL =
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export interface MediaPipeDeps {
    loadVision: () => Promise<typeof import('@mediapipe/tasks-vision')>;
    getUserMedia: ((constraints: MediaStreamConstraints) => Promise<MediaStream>) | null;
    createVideo: () => HTMLVideoElement;
    requestFrame: (cb: () => void) => number;
    cancelFrame: (id: number) => void;
    now: () => number;
}

export function defaultDeps(): MediaPipeDeps {
    const media = typeof navigator !== 'undefined' ? navigator.mediaDevices : undefined;
    return {
        loadVision: () => import('@mediapipe/tasks-vision'),
        getUserMedia: media?.getUserMedia ? (c) => media.getUserMedia(c) : null,
        createVideo: () => document.createElement('video'),
        requestFrame: (cb) => requestAnimationFrame(cb),
        cancelFrame: (id) => cancelAnimationFrame(id),
        now: () => performance.now(),
    };
}

/** Real tracker: webcam → MediaPipe HandLandmarker (VIDEO mode, GPU with CPU fallback, 1 hand). */
export class MediaPipeHandTracker implements HandTracker {
    readonly kind = 'mediapipe' as const;
    private videoEl: HTMLVideoElement | null = null;
    private stream: MediaStream | null = null;
    private landmarker: HandLandmarker | null = null;
    private frameId: number | null = null;
    private stopped = false;
    private lastVideoTime = -1;

    constructor(private readonly deps: MediaPipeDeps = defaultDeps()) {}

    get video(): HTMLVideoElement | null {
        return this.videoEl;
    }

    /**
     * Resolves once the camera and model are ready. Rejects with TrackerError('no-camera') when the
     * camera is unavailable/denied, or TrackerError('model') when MediaPipe fails to load — in that
     * case the video keeps streaming (frames carry `landmarks: null`).
     */
    async start(onFrame: (frame: HandFrame) => void): Promise<void> {
        this.stopped = false;
        await this.openCamera();
        if (this.stopped) {
            return;
        }
        this.loop(onFrame);
        try {
            this.landmarker = await this.createLandmarker();
        } catch (error) {
            throw new TrackerError('model', `Falha ao carregar o MediaPipe: ${describe(error)}`);
        }
        if (this.stopped) {
            this.landmarker.close();
            this.landmarker = null;
        }
    }

    stop(): void {
        this.stopped = true;
        if (this.frameId !== null) {
            this.deps.cancelFrame(this.frameId);
            this.frameId = null;
        }
        this.landmarker?.close();
        this.landmarker = null;
        this.stream?.getTracks().forEach((track) => track.stop());
        this.stream = null;
        if (this.videoEl) {
            this.videoEl.srcObject = null;
        }
    }

    private async openCamera(): Promise<void> {
        if (!this.deps.getUserMedia) {
            throw new TrackerError('no-camera', 'Este navegador não oferece acesso à câmera.');
        }
        try {
            this.stream = await this.deps.getUserMedia({
                video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
                audio: false,
            });
        } catch (error) {
            throw new TrackerError('no-camera', `Câmera indisponível: ${describe(error)}`);
        }
        if (this.stopped) {
            this.stream.getTracks().forEach((track) => track.stop());
            this.stream = null;
            return;
        }
        const video = this.deps.createVideo();
        video.muted = true;
        video.playsInline = true;
        video.srcObject = this.stream;
        this.videoEl = video;
        try {
            await video.play();
        } catch (error) {
            throw new TrackerError('no-camera', `Não foi possível reproduzir a câmera: ${describe(error)}`);
        }
    }

    private async createLandmarker(): Promise<HandLandmarker> {
        const vision = await this.deps.loadVision();
        const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
        const options = (delegate: 'GPU' | 'CPU') => ({
            baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate },
            runningMode: 'VIDEO' as const,
            numHands: 1,
        });
        try {
            return await vision.HandLandmarker.createFromOptions(fileset, options('GPU'));
        } catch {
            return vision.HandLandmarker.createFromOptions(fileset, options('CPU'));
        }
    }

    private loop(onFrame: (frame: HandFrame) => void): void {
        const tick = () => {
            if (this.stopped) {
                return;
            }
            this.frameId = this.deps.requestFrame(tick);
            const video = this.videoEl;
            if (!video || video.readyState < 2 || video.currentTime === this.lastVideoTime) {
                return;
            }
            this.lastVideoTime = video.currentTime;
            const timestamp = this.deps.now();
            let landmarks: HandFrame['landmarks'] = null;
            if (this.landmarker) {
                const result = this.landmarker.detectForVideo(video, timestamp);
                const hand = result.landmarks[0];
                landmarks = hand ? hand.map(({ x, y, z }) => ({ x, y, z })) : null;
            }
            const aspect = video.videoHeight > 0 ? video.videoWidth / video.videoHeight : undefined;
            onFrame(aspect === undefined ? { landmarks, timestamp } : { landmarks, timestamp, aspect });
        };
        this.frameId = this.deps.requestFrame(tick);
    }
}

function describe(error: unknown): string {
    if (error instanceof Error) {
        return error.name && error.name !== 'Error' ? `${error.name}: ${error.message}` : error.message;
    }
    return String(error);
}
