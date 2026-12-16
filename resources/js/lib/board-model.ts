import { pathLength, type Point } from './geometry';
import { appendPoint, countPoints, type Stroke } from './strokes';

export type InputSource = 'pointer' | 'hand';

/**
 * Mutable stroke store shared by every input source. Only one source may own the in-progress
 * stroke at a time (a pinch cannot hijack a mouse stroke and vice versa).
 */
export class BoardModel {
    strokes: Stroke[] = [];
    current: Stroke | null = null;
    source: InputSource | null = null;

    get isDrawing(): boolean {
        return this.current !== null;
    }

    isDrawingWith(source: InputSource): boolean {
        return this.current !== null && this.source === source;
    }

    begin(point: Point, source: InputSource): boolean {
        if (this.current) {
            return false;
        }
        this.current = [];
        this.source = source;
        appendPoint(this.current, point);
        return true;
    }

    /** Returns true when a new point was recorded. */
    extend(point: Point, source: InputSource): boolean {
        if (!this.isDrawingWith(source)) {
            return false;
        }
        return appendPoint(this.current as Stroke, point);
    }

    /** Commits the in-progress stroke; one shorter than `minLength` (logical px) is dropped instead. */
    end(source: InputSource, minLength = 0): boolean {
        if (!this.isDrawingWith(source)) {
            return false;
        }
        const stroke = this.current as Stroke;
        this.current = null;
        this.source = null;
        if (stroke.length > 0 && (minLength <= 0 || pathLength(stroke) >= minLength)) {
            this.strokes.push(stroke);
        }
        return true;
    }

    /** Reopens `stroke` as the in-progress one, provided it is still the last committed stroke. */
    resume(stroke: Stroke, source: InputSource): boolean {
        if (this.current || this.strokes[this.strokes.length - 1] !== stroke) {
            return false;
        }
        this.current = this.strokes.pop() as Stroke;
        this.source = source;
        return true;
    }

    /** Drops the in-progress stroke if any, otherwise the last committed one. */
    undo(): boolean {
        if (this.current) {
            this.current = null;
            this.source = null;
            return true;
        }
        return this.strokes.pop() !== undefined;
    }

    clear(): boolean {
        const changed = this.strokes.length > 0 || this.current !== null;
        this.strokes = [];
        this.current = null;
        this.source = null;
        return changed;
    }

    /** Committed strokes plus the in-progress one. */
    snapshot(): Stroke[] {
        return this.current ? [...this.strokes, this.current] : [...this.strokes];
    }

    get pointCount(): number {
        return countPoints(this.snapshot());
    }
}
