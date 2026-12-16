import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';
import {
    defaultDeps,
    HAND_MODEL_URL,
    MediaPipeHandTracker,
    MEDIAPIPE_VERSION,
    MEDIAPIPE_WASM_URL,
    type MediaPipeDeps,
} from './mediapipe-tracker';
import { TrackerError } from './types';

const vision = vi.hoisted(() => {
    const landmarker = { detectForVideo: vi.fn(), close: vi.fn() };
    return {
        landmarker,
        FilesetResolver: { forVisionTasks: vi.fn() },
        HandLandmarker: { createFromOptions: vi.fn() },
    };
});

vi.mock('@mediapipe/tasks-vision', () => ({
    FilesetResolver: vision.FilesetResolver,
    HandLandmarker: vision.HandLandmarker,
}));

function fakeStream() {
    const track = { stop: vi.fn() };
    return { stream: { getTracks: () => [track] } as unknown as MediaStream, track };
}

function fakeVideo(overrides: Partial<HTMLVideoElement> = {}) {
    return Object.assign(
        {
            muted: false,
            playsInline: false,
            srcObject: null,
            readyState: 4,
            currentTime: 0,
            play: vi.fn().mockResolvedValue(undefined),
        },
        overrides,
    ) as unknown as HTMLVideoElement;
}

function setup(overrides: Partial<MediaPipeDeps> = {}) {
    const { stream, track } = fakeStream();
    const video = fakeVideo();
    const frames: Array<() => void> = [];
    const deps: MediaPipeDeps = {
        loadVision: () => import('@mediapipe/tasks-vision'),
        getUserMedia: vi.fn().mockResolvedValue(stream),
        createVideo: () => video,
        requestFrame: vi.fn((cb: () => void) => {
            frames.push(cb);
            return frames.length;
        }),
        cancelFrame: vi.fn(),
        now: () => 1000,
        ...overrides,
    };
    const runFrame = () => (frames.shift() as () => void)();
    return { deps, video, track, frames, runFrame };
}

const hand = Array.from({ length: 21 }, (_, i) => ({ x: i / 21, y: 0.5, z: 0, visibility: 1 }));

describe('MediaPipeHandTracker', () => {
    beforeEach(() => {
        vision.FilesetResolver.forVisionTasks.mockResolvedValue({ wasmLoaderPath: 'x', wasmBinaryPath: 'y' });
        vision.HandLandmarker.createFromOptions.mockResolvedValue(vision.landmarker);
        vision.landmarker.detectForVideo.mockReturnValue({ landmarks: [hand] });
    });
    afterEach(() => {
        vi.clearAllMocks();
    });

    it('pins the WASM URL to the installed package version', () => {
        const pkg = JSON.parse(
            readFileSync(resolve(process.cwd(), 'node_modules/@mediapipe/tasks-vision/package.json'), 'utf8'),
        );
        expect(MEDIAPIPE_VERSION).toBe(pkg.version);
        expect(MEDIAPIPE_WASM_URL).toBe(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${pkg.version}/wasm`);
        expect(HAND_MODEL_URL).toMatch(/hand_landmarker\.task$/);
    });

    it('opens the camera, loads the model on GPU and emits landmarks per video frame', async () => {
        const { deps, video, runFrame, track } = setup();
        const tracker = new MediaPipeHandTracker(deps);
        const onFrame = vi.fn();
        await tracker.start(onFrame);

        expect(tracker.kind).toBe('mediapipe');
        expect(tracker.video).toBe(video);
        expect(video.srcObject).not.toBeNull();
        expect(vision.FilesetResolver.forVisionTasks).toHaveBeenCalledWith(MEDIAPIPE_WASM_URL);
        expect(vision.HandLandmarker.createFromOptions).toHaveBeenCalledWith(expect.anything(), {
            baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'GPU' },
            runningMode: 'VIDEO',
            numHands: 1,
        });

        (video as { currentTime: number }).currentTime = 1;
        runFrame();
        expect(onFrame).toHaveBeenCalledWith({
            landmarks: hand.map(({ x, y, z }) => ({ x, y, z })),
            timestamp: 1000,
        });

        runFrame();
        expect(onFrame).toHaveBeenCalledTimes(1);

        Object.assign(video, { videoWidth: 1280, videoHeight: 720, currentTime: 1.5 });
        runFrame();
        expect(onFrame).toHaveBeenLastCalledWith(expect.objectContaining({ aspect: 1280 / 720 }));
        Object.assign(video, { videoWidth: 0, videoHeight: 0 });

        vision.landmarker.detectForVideo.mockReturnValue({ landmarks: [] });
        (video as { currentTime: number }).currentTime = 2;
        runFrame();
        expect(onFrame).toHaveBeenLastCalledWith({ landmarks: null, timestamp: 1000 });

        tracker.stop();
        expect(track.stop).toHaveBeenCalled();
        expect(vision.landmarker.close).toHaveBeenCalled();
        expect(deps.cancelFrame).toHaveBeenCalled();
        runFrame();
        expect(onFrame).toHaveBeenCalledTimes(3);
    });

    it('skips frames until the video has data', async () => {
        const { deps, video, runFrame } = setup();
        const tracker = new MediaPipeHandTracker(deps);
        const onFrame = vi.fn();
        await tracker.start(onFrame);
        (video as { readyState: number }).readyState = 1;
        runFrame();
        expect(onFrame).not.toHaveBeenCalled();
        tracker.stop();
    });

    it('falls back to the CPU delegate', async () => {
        vision.HandLandmarker.createFromOptions.mockRejectedValueOnce(new Error('no webgl'));
        const { deps } = setup();
        await new MediaPipeHandTracker(deps).start(vi.fn());
        expect(vision.HandLandmarker.createFromOptions).toHaveBeenLastCalledWith(
            expect.anything(),
            expect.objectContaining({ baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'CPU' } }),
        );
    });

    it('rejects with a model error but keeps streaming video frames', async () => {
        vision.FilesetResolver.forVisionTasks.mockRejectedValue(new TypeError('offline'));
        const { deps, video, runFrame } = setup();
        const tracker = new MediaPipeHandTracker(deps);
        const onFrame = vi.fn();
        const error = await tracker.start(onFrame).catch((e: unknown) => e);
        expect(error).toBeInstanceOf(TrackerError);
        expect((error as TrackerError).kind).toBe('model');
        expect((error as Error).message).toContain('TypeError: offline');
        (video as { currentTime: number }).currentTime = 1;
        runFrame();
        expect(onFrame).toHaveBeenCalledWith({ landmarks: null, timestamp: 1000 });
        tracker.stop();
    });

    it('reports a missing or denied camera', async () => {
        await expect(new MediaPipeHandTracker(setup({ getUserMedia: null }).deps).start(vi.fn())).rejects.toMatchObject(
            { kind: 'no-camera' },
        );
        const denied = setup({
            getUserMedia: vi.fn().mockRejectedValue(new DOMException('denied', 'NotAllowedError')),
        });
        await expect(new MediaPipeHandTracker(denied.deps).start(vi.fn())).rejects.toMatchObject({
            kind: 'no-camera',
            message: expect.stringContaining('NotAllowedError'),
        });
        const noPlay = setup({ createVideo: () => fakeVideo({ play: vi.fn().mockRejectedValue('blocked') }) });
        await expect(new MediaPipeHandTracker(noPlay.deps).start(vi.fn())).rejects.toMatchObject({
            kind: 'no-camera',
            message: expect.stringContaining('blocked'),
        });
        const plain = setup({ getUserMedia: vi.fn().mockRejectedValue(new Error('plain')) });
        await expect(new MediaPipeHandTracker(plain.deps).start(vi.fn())).rejects.toMatchObject({
            message: 'Câmera indisponível: plain',
        });
    });

    it('cleans up when stopped while the camera or model is still loading', async () => {
        let resolveStream!: (s: MediaStream) => void;
        const { stream, track } = fakeStream();
        const slowCam = setup({ getUserMedia: () => new Promise((r) => (resolveStream = r)) });
        const t1 = new MediaPipeHandTracker(slowCam.deps);
        const p1 = t1.start(vi.fn());
        t1.stop();
        resolveStream(stream);
        await p1;
        expect(track.stop).toHaveBeenCalled();
        expect(t1.video).toBeNull();

        let resolveModel!: (v: unknown) => void;
        vision.HandLandmarker.createFromOptions.mockReturnValueOnce(new Promise((r) => (resolveModel = r)));
        const slowModel = setup();
        const t2 = new MediaPipeHandTracker(slowModel.deps);
        const p2 = t2.start(vi.fn());
        await vi.waitFor(() => expect(vision.HandLandmarker.createFromOptions).toHaveBeenCalled());
        t2.stop();
        resolveModel(vision.landmarker);
        await p2;
        expect(vision.landmarker.close).toHaveBeenCalled();
    });

    it('builds browser default dependencies', () => {
        const getUserMedia = vi.fn().mockResolvedValue('stream');
        Object.defineProperty(navigator, 'mediaDevices', { value: { getUserMedia }, configurable: true });
        const deps = defaultDeps();
        void deps.getUserMedia?.({ video: true });
        expect(getUserMedia).toHaveBeenCalled();
        expect(deps.createVideo().tagName).toBe('VIDEO');
        const id = deps.requestFrame(() => {});
        deps.cancelFrame(id);
        expect(typeof deps.now()).toBe('number');
        expect(typeof deps.loadVision).toBe('function');
        Object.defineProperty(navigator, 'mediaDevices', { value: undefined, configurable: true });
        expect(defaultDeps().getUserMedia).toBeNull();
    });
});
