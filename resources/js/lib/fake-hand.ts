import { BOARD_HEIGHT, BOARD_WIDTH, type Point } from './geometry';
import { ACTIVE_MARGIN } from './hand-cursor';
import type { HandLandmark } from '../tracking/types';

const PALM = 0.18;
const PINCHED_RATIO = 0.15;
const OPEN_RATIO = 0.8;

function lerp(a: Point, b: Point, t: number): HandLandmark {
    return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: 0 };
}

/**
 * Synthesizes 21 MediaPipe-style landmarks whose thumb/index midpoint sits at `center`
 * (normalized, unmirrored camera space) with a closed (ratio 0.15) or open (ratio 0.8) pinch.
 */
export function landmarksAt(center: Point, pinched: boolean): HandLandmark[] {
    const half = ((pinched ? PINCHED_RATIO : OPEN_RATIO) * PALM) / 2;
    const wrist = { x: center.x + 0.06, y: center.y + 0.28 };
    const middleMcp = { x: wrist.x, y: wrist.y - PALM };
    const thumbTip = { x: center.x - half, y: center.y };
    const indexTip = { x: center.x + half, y: center.y };
    const indexMcp = { x: wrist.x - 0.03, y: middleMcp.y + 0.01 };
    const ringMcp = { x: wrist.x + 0.03, y: middleMcp.y + 0.01 };
    const pinkyMcp = { x: wrist.x + 0.06, y: middleMcp.y + 0.03 };
    const finger = (mcp: Point, dx: number): HandLandmark[] => {
        const tip = { x: mcp.x + dx, y: mcp.y - 0.12 };
        return [lerp(mcp, tip, 1 / 3), lerp(mcp, tip, 2 / 3), lerp(mcp, tip, 1)];
    };
    const thumbBase = { x: wrist.x - 0.05, y: wrist.y - 0.04 };
    return [
        { ...wrist, z: 0 },
        lerp(thumbBase, thumbTip, 0),
        lerp(thumbBase, thumbTip, 1 / 3),
        lerp(thumbBase, thumbTip, 2 / 3),
        { ...thumbTip, z: 0 },
        { ...indexMcp, z: 0 },
        lerp(indexMcp, indexTip, 1 / 3),
        lerp(indexMcp, indexTip, 2 / 3),
        { ...indexTip, z: 0 },
        { ...middleMcp, z: 0 },
        ...finger(middleMcp, 0),
        { ...ringMcp, z: 0 },
        ...finger(ringMcp, 0.01),
        { ...pinkyMcp, z: 0 },
        ...finger(pinkyMcp, 0.02),
    ];
}

/** Straight finger from `base`, `angle` radians off "up" (+ = towards +x), as [base, j1, j2, tip]. */
function ray(base: Point, angle: number, length: number): Point[] {
    const tip = { x: base.x + Math.sin(angle) * length, y: base.y - Math.cos(angle) * length };
    return [0, 1 / 3, 2 / 3, 1].map((t) => lerp(base, tip, t));
}

const DEG = Math.PI / 180;

/**
 * Open palm facing the camera: five straight, fanned-out fingers with the thumb spread wide
 * (thumb–index ratio ≈ 1.3). The pinch midpoint sits at `center`, so the cursor stays where asked.
 */
export function palmAt(center: Point): HandLandmark[] {
    const wrist = { x: 0, y: 0 };
    const thumb = ray({ x: -0.04, y: -0.04 }, -70 * DEG, 0.15);
    const index = ray({ x: -0.04, y: -0.17 }, -15 * DEG, 0.14);
    const middle = ray({ x: 0, y: -PALM }, 0, 0.15);
    const ring = ray({ x: 0.035, y: -0.165 }, 12 * DEG, 0.14);
    const pinky = ray({ x: 0.065, y: -0.14 }, 25 * DEG, 0.11);
    const points = [wrist, ...thumb, ...index, ...middle, ...ring, ...pinky];
    const mid = { x: (thumb[3].x + index[3].x) / 2, y: (thumb[3].y + index[3].y) / 2 };
    return points.map((p) => ({ x: p.x - mid.x + center.x, y: p.y - mid.y + center.y, z: 0 }));
}

/** Inverse of `cameraToBoard`: logical board px (640×480) → normalized unmirrored camera point. */
export function boardToCamera(point: Point, margin = ACTIVE_MARGIN): Point {
    const span = 1 - 2 * margin;
    return {
        x: 1 - ((point.x / BOARD_WIDTH) * span + margin),
        y: (point.y / BOARD_HEIGHT) * span + margin,
    };
}

export function landmarksAtBoard(point: Point, pinched: boolean): HandLandmark[] {
    return landmarksAt(boardToCamera(point), pinched);
}

export function palmAtBoard(point: Point): HandLandmark[] {
    return palmAt(boardToCamera(point));
}
