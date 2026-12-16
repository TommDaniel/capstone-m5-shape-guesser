import type { BoardShape } from './api';
import { BOARD_HEIGHT, BOARD_WIDTH, clamp, type Point } from './geometry';
import { LANDMARK } from './pinch';
import { formatPercent, SHAPE_LABELS } from './shapes';
import type { Stroke } from './strokes';
import { HAND_CONNECTIONS, type HandLandmark } from '../tracking/types';

export const COLORS = {
    paper: '#f6f2e9',
    ink: '#1f1d1a',
    graphite: '#6b665c',
    rule: '#d9d2c3',
    accent: '#2b4bff',
    board: '#ffffff',
} as const;

export const STROKE_WIDTH = 7;

/** Scales a context so that drawing happens in logical board units regardless of devicePixelRatio. */
function prepare(ctx: CanvasRenderingContext2D, canvasWidth: number, canvasHeight: number): void {
    ctx.setTransform(canvasWidth / BOARD_WIDTH, 0, 0, canvasHeight / BOARD_HEIGHT, 0, 0);
}

function strokePath(ctx: CanvasRenderingContext2D, stroke: Stroke): void {
    if (stroke.length === 1) {
        ctx.beginPath();
        ctx.arc(stroke[0].x, stroke[0].y, STROKE_WIDTH / 2, 0, Math.PI * 2);
        ctx.fill();
        return;
    }
    ctx.beginPath();
    ctx.moveTo(stroke[0].x, stroke[0].y);
    for (let i = 1; i < stroke.length; i++) {
        ctx.lineTo(stroke[i].x, stroke[i].y);
    }
    ctx.stroke();
}

export interface BoardScene {
    strokes: readonly Stroke[];
    current: Stroke | null;
    cursor: (Point & { pinched: boolean }) | null;
    /** Per-shape guesses from the last response (dashed box + label chip each). */
    shapes?: readonly BoardShape[];
}

/** Padding around a shape's bbox so the dashed box does not sit on the ink. */
const SHAPE_PAD = 10;
const CHIP_HEIGHT = 20;
/** Monospace advance at 12px; avoids measureText so the layout is deterministic. */
const CHIP_CHAR = 7.3;

/** "Círculo 97%" — the text drawn on a shape's chip (null when the shape has no guess yet). */
export function shapeChipText(shape: BoardShape): string | null {
    return shape.label ? `${SHAPE_LABELS[shape.label]} ${formatPercent(shape.confidence)}` : null;
}

function drawShapeBoxes(ctx: CanvasRenderingContext2D, shapes: readonly BoardShape[]): void {
    ctx.font = '600 12px ui-monospace, "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    // Current shape last so its box and chip sit on top.
    for (const shape of [...shapes].sort((a, b) => Number(a.current) - Number(b.current))) {
        const text = shapeChipText(shape);
        if (!text) {
            continue;
        }
        const color = shape.current ? COLORS.accent : COLORS.graphite;
        const x = shape.bbox.x - SHAPE_PAD;
        const y = shape.bbox.y - SHAPE_PAD;
        ctx.setLineDash([6, 5]);
        ctx.lineWidth = shape.current ? 2 : 1.5;
        ctx.strokeStyle = color;
        ctx.strokeRect(x, y, shape.bbox.width + 2 * SHAPE_PAD, shape.bbox.height + 2 * SHAPE_PAD);
        ctx.setLineDash([]);

        const width = text.length * CHIP_CHAR + 12;
        const chipX = clamp(x, 0, BOARD_WIDTH - width);
        const chipY = y - CHIP_HEIGHT >= 0 ? y - CHIP_HEIGHT : clamp(y, 0, BOARD_HEIGHT - CHIP_HEIGHT);
        ctx.fillStyle = color;
        ctx.fillRect(chipX, chipY, width, CHIP_HEIGHT);
        ctx.fillStyle = COLORS.board;
        ctx.fillText(text, chipX + 6, chipY + CHIP_HEIGHT / 2 + 0.5);
    }
}

export function drawBoard(
    ctx: CanvasRenderingContext2D,
    scene: BoardScene,
    canvasWidth: number,
    canvasHeight: number,
): void {
    prepare(ctx, canvasWidth, canvasHeight);
    ctx.fillStyle = COLORS.board;
    ctx.fillRect(0, 0, BOARD_WIDTH, BOARD_HEIGHT);

    ctx.fillStyle = COLORS.rule;
    for (let x = 32; x < BOARD_WIDTH; x += 32) {
        for (let y = 32; y < BOARD_HEIGHT; y += 32) {
            ctx.fillRect(x - 0.75, y - 0.75, 1.5, 1.5);
        }
    }

    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = STROKE_WIDTH;
    ctx.strokeStyle = COLORS.ink;
    ctx.fillStyle = COLORS.ink;
    for (const stroke of scene.strokes) {
        if (stroke.length > 0) {
            strokePath(ctx, stroke);
        }
    }
    if (scene.current && scene.current.length > 0) {
        ctx.strokeStyle = COLORS.accent;
        ctx.fillStyle = COLORS.accent;
        strokePath(ctx, scene.current);
    }

    if (scene.shapes && scene.shapes.length > 0) {
        drawShapeBoxes(ctx, scene.shapes);
    }

    if (scene.cursor) {
        const { x, y, pinched } = scene.cursor;
        ctx.lineWidth = 2;
        ctx.strokeStyle = COLORS.accent;
        ctx.fillStyle = COLORS.accent;
        ctx.beginPath();
        ctx.arc(x, y, pinched ? STROKE_WIDTH / 2 + 1 : 12, 0, Math.PI * 2);
        if (pinched) {
            ctx.fill();
        } else {
            ctx.stroke();
        }
    }
}

export interface WebcamScene {
    video: HTMLVideoElement | null;
    landmarks: readonly HandLandmark[] | null;
    pinched: boolean;
    /** Text drawn when there is no video (fake tracker / no camera). */
    placeholder: string;
    /** Active-region margin, drawn as a dashed frame. */
    margin: number;
}

interface Fit {
    dx: number;
    dy: number;
    dw: number;
    dh: number;
}

function coverFit(sourceWidth: number, sourceHeight: number): Fit {
    const scale = Math.max(BOARD_WIDTH / sourceWidth, BOARD_HEIGHT / sourceHeight);
    const dw = sourceWidth * scale;
    const dh = sourceHeight * scale;
    return { dx: (BOARD_WIDTH - dw) / 2, dy: (BOARD_HEIGHT - dh) / 2, dw, dh };
}

/** Maps a normalized (unmirrored) landmark to mirrored webcam-canvas coordinates. */
export function landmarkToCanvas(point: Point, fit: Fit): Point {
    return { x: BOARD_WIDTH - (fit.dx + point.x * fit.dw), y: fit.dy + point.y * fit.dh };
}

export function drawWebcam(
    ctx: CanvasRenderingContext2D,
    scene: WebcamScene,
    canvasWidth: number,
    canvasHeight: number,
): void {
    prepare(ctx, canvasWidth, canvasHeight);
    const video = scene.video;
    const hasVideo = !!video && video.videoWidth > 0 && video.videoHeight > 0;
    const fit = hasVideo ? coverFit(video.videoWidth, video.videoHeight) : coverFit(BOARD_WIDTH, BOARD_HEIGHT);

    if (hasVideo) {
        ctx.save();
        ctx.translate(BOARD_WIDTH, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(video, fit.dx, fit.dy, fit.dw, fit.dh);
        ctx.restore();
    } else {
        ctx.fillStyle = COLORS.ink;
        ctx.fillRect(0, 0, BOARD_WIDTH, BOARD_HEIGHT);
        ctx.fillStyle = COLORS.graphite;
        ctx.font = 'italic 22px "Instrument Serif", Georgia, serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
        ctx.fillText(scene.placeholder, 20, BOARD_HEIGHT - 16);
    }

    const m = scene.margin;
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(246, 242, 233, 0.45)';
    ctx.strokeRect(BOARD_WIDTH * m, BOARD_HEIGHT * m, BOARD_WIDTH * (1 - 2 * m), BOARD_HEIGHT * (1 - 2 * m));
    ctx.setLineDash([]);

    const landmarks = scene.landmarks;
    if (!landmarks || landmarks.length < 21) {
        return;
    }
    const pts = landmarks.map((p) => landmarkToCanvas(p, fit));

    ctx.lineWidth = 2.5;
    ctx.strokeStyle = 'rgba(246, 242, 233, 0.9)';
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
        ctx.moveTo(pts[a].x, pts[a].y);
        ctx.lineTo(pts[b].x, pts[b].y);
    }
    ctx.stroke();

    ctx.fillStyle = COLORS.paper;
    for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2);
        ctx.fill();
    }

    const thumb = pts[LANDMARK.THUMB_TIP];
    const index = pts[LANDMARK.INDEX_TIP];
    ctx.lineWidth = 3;
    ctx.strokeStyle = COLORS.accent;
    ctx.fillStyle = COLORS.accent;
    ctx.beginPath();
    ctx.moveTo(thumb.x, thumb.y);
    ctx.lineTo(index.x, index.y);
    ctx.stroke();
    const mid = { x: (thumb.x + index.x) / 2, y: (thumb.y + index.y) / 2 };
    ctx.beginPath();
    ctx.arc(mid.x, mid.y, scene.pinched ? 9 : 14, 0, Math.PI * 2);
    if (scene.pinched) {
        ctx.fill();
    } else {
        ctx.stroke();
    }
}
