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
