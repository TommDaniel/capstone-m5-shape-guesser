/** Polyline generators in the board's logical 640×480 space (see docs/FRONTEND.md). */
export interface Pt {
    x: number;
    y: number;
}

export const BOARD = { width: 640, height: 480 } as const;

/** Points along a closed circle, starting at angle 0 (rightmost point), clockwise on screen. */
export function circle(cx = 320, cy = 240, r = 150, steps = 64): Pt[] {
    const points: Pt[] = [];
    for (let i = 0; i <= steps; i++) {
        const a = (i / steps) * 2 * Math.PI;
        points.push({ x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) });
    }
    return points;
}

/** Densely samples a polyline through `vertices` (closing it back to the first vertex). */
export function polygon(vertices: Pt[], stepPx = 8): Pt[] {
    const points: Pt[] = [];
    const closed = [...vertices, vertices[0]];
    for (let i = 0; i < closed.length - 1; i++) {
        const a = closed[i];
        const b = closed[i + 1];
        const n = Math.max(1, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y) / stepPx));
        for (let k = 0; k < n; k++) {
            points.push({ x: a.x + ((b.x - a.x) * k) / n, y: a.y + ((b.y - a.y) * k) / n });
        }
    }
    points.push({ ...closed[closed.length - 1] });
    return points;
}

export function square(cx = 320, cy = 240, half = 150): Pt[] {
    return polygon([
        { x: cx - half, y: cy - half },
        { x: cx + half, y: cy - half },
        { x: cx + half, y: cy + half },
        { x: cx - half, y: cy + half },
    ]);
}

/** Upright isosceles triangle with the apex at the top. */
export function triangle(cx = 320, cy = 250, size = 320): Pt[] {
    const h = (size * Math.sqrt(3)) / 2;
    return polygon([
        { x: cx, y: cy - (2 * h) / 3 },
        { x: cx + size / 2, y: cy + h / 3 },
        { x: cx - size / 2, y: cy + h / 3 },
    ]);
}

/** First `fraction` (0–1) of a path, by point count. */
export function partial(points: Pt[], fraction: number): Pt[] {
    return points.slice(0, Math.max(2, Math.round(points.length * fraction)));
}

/** Straight line from `a` to `b` in `steps` segments. */
export function line(a: Pt, b: Pt, steps = 20): Pt[] {
    return Array.from({ length: steps + 1 }, (_, i) => ({
        x: a.x + ((b.x - a.x) * i) / steps,
        y: a.y + ((b.y - a.y) * i) / steps,
    }));
}
