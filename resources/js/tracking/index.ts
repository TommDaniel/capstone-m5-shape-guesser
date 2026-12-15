import { FakeHandTracker } from './fake-tracker';
import { MediaPipeHandTracker } from './mediapipe-tracker';
import type { HandTracker } from './types';

export type TrackerMode = 'mediapipe' | 'fake';

export function trackerModeFromSearch(search: string): TrackerMode {
    return new URLSearchParams(search).get('tracker') === 'fake' ? 'fake' : 'mediapipe';
}

export function createTracker(mode: TrackerMode): HandTracker {
    return mode === 'fake' ? new FakeHandTracker() : new MediaPipeHandTracker();
}
