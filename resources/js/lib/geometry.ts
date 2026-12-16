export interface Point {
    x: number;
    y: number;
}

/** Logical board size: every stroke coordinate lives in this space, independent of devicePixelRatio. */
export const BOARD_WIDTH = 640;
export const BOARD_HEIGHT = 480;

export function distance(a: Point, b: Point): number {
    return Math.hypot(a.x - b.x, a.y - b.y);
}

export function midpoint(a: Point, b: Point): Point {
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

export function clamp(value: number, min: number, max: number): number {
    return Math.min(max, Math.max(min, value));
}

/**
 * Maps a normalized camera coordinate (0–1, unmirrored, as MediaPipe returns it) to a normalized
 * board coordinate: mirrors x (selfie view) and stretches the central "active region" so the user
 * does not need to reach the very edge of the camera frame to reach the edge of the board.
 */
export function cameraToBoard(point: Point, margin: number): Point {
    const span = 1 - 2 * margin;
    return {
        x: clamp((1 - point.x - margin) / span, 0, 1),
        y: clamp((point.y - margin) / span, 0, 1),
    };
}

/** Aspect ratio of the board and of both canvases (4:3). */
export const VIEW_ASPECT = BOARD_WIDTH / BOARD_HEIGHT;

/**
 * The webcam canvas shows the video "cover"-fitted into 4:3, so a 16:9 camera loses its left and
 * right edges. Re-normalizes a camera point to that visible crop, so the cursor follows what the
 * user actually sees (and the dashed active region drawn on it) instead of the full sensor frame.
 */
export function cameraToView(point: Point, sourceAspect: number, viewAspect = VIEW_ASPECT): Point {
    if (!Number.isFinite(sourceAspect) || sourceAspect <= 0 || Math.abs(sourceAspect - viewAspect) < 1e-6) {
        return point;
    }
    if (sourceAspect > viewAspect) {
        const visible = viewAspect / sourceAspect;
        return { x: (point.x - (1 - visible) / 2) / visible, y: point.y };
    }
    const visible = sourceAspect / viewAspect;
    return { x: point.x, y: (point.y - (1 - visible) / 2) / visible };
}

/** Length of a polyline. */
export function pathLength(points: readonly Point[]): number {
    let total = 0;
    for (let i = 1; i < points.length; i++) {
        total += distance(points[i - 1], points[i]);
    }
    return total;
}

/** Converts a client (viewport) position into logical board coordinates given the canvas rect. */
export function clientToBoard(
    clientX: number,
    clientY: number,
    rect: { left: number; top: number; width: number; height: number },
    width = BOARD_WIDTH,
    height = BOARD_HEIGHT,
): Point {
    const w = rect.width || 1;
    const h = rect.height || 1;
    return {
        x: clamp(((clientX - rect.left) / w) * width, 0, width),
        y: clamp(((clientY - rect.top) / h) * height, 0, height),
    };
}
