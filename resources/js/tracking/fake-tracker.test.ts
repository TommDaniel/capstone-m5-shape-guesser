import { describe, expect, it, vi } from 'vite-plus/test';
import { landmarksAt } from '../lib/fake-hand';
import { FakeHandTracker, normalizeLandmarks } from './fake-tracker';
import { createTracker, trackerModeFromSearch } from './index';
import { MediaPipeHandTracker } from './mediapipe-tracker';

describe('FakeHandTracker', () => {
    it('exposes window.__fakeHand and forwards frames', async () => {
        const tracker = new FakeHandTracker(window, () => 123);
        const onFrame = vi.fn();
        await tracker.start(onFrame);
        expect(tracker.kind).toBe('fake');
        expect(tracker.video).toBeNull();

        const hand = window.__fakeHand!.landmarksAt(0.5, 0.5, true);
        window.__fakeHand!.emit(hand);
        expect(onFrame).toHaveBeenLastCalledWith({ landmarks: hand, timestamp: 123 });
        window.__fakeHand!.emit(null);
        expect(onFrame).toHaveBeenLastCalledWith({ landmarks: null, timestamp: 123 });
        expect(window.__fakeHand!.landmarksAtBoard(320, 240, false)).toHaveLength(21);
        expect(window.__fakeHand!.palmAt(0.5, 0.5)).toHaveLength(21);
        expect(window.__fakeHand!.palmAtBoard(320, 240)).toHaveLength(21);

        tracker.stop();
        expect(window.__fakeHand).toBeUndefined();
        tracker.stop();
    });

    it('does not remove an API installed by another tracker', async () => {
        const a = new FakeHandTracker();
        const b = new FakeHandTracker();
        await a.start(vi.fn());
        await b.start(vi.fn());
        const current = window.__fakeHand;
        a.stop();
        expect(window.__fakeHand).toBe(current);
        b.stop();
    });

    it('validates landmarks', () => {
        expect(() => normalizeLandmarks([])).toThrow(/21/);
        expect(() => normalizeLandmarks('x')).toThrow(TypeError);
        const bad = landmarksAt({ x: 0.5, y: 0.5 }, true) as unknown[];
        bad[3] = { x: 'a', y: 1 };
        expect(() => normalizeLandmarks(bad)).toThrow(/Landmark 3/);
        bad[3] = null;
        expect(() => normalizeLandmarks(bad)).toThrow(/Landmark 3/);
        const noZ = landmarksAt({ x: 0.5, y: 0.5 }, true).map(({ x, y }) => ({ x, y }));
        expect(normalizeLandmarks(noZ)[0].z).toBe(0);
    });
});

describe('tracker factory', () => {
    it('reads the mode from the query string', () => {
        expect(trackerModeFromSearch('?tracker=fake')).toBe('fake');
        expect(trackerModeFromSearch('?tracker=other')).toBe('mediapipe');
        expect(trackerModeFromSearch('')).toBe('mediapipe');
    });

    it('creates the matching tracker', () => {
        expect(createTracker('fake')).toBeInstanceOf(FakeHandTracker);
        expect(createTracker('mediapipe')).toBeInstanceOf(MediaPipeHandTracker);
    });
});
