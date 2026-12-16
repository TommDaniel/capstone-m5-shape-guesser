import { useCallback, useMemo, useRef, useState } from 'react';
import { BoardModel, type InputSource } from '@/lib/board-model';
import type { Point } from '@/lib/geometry';
import type { Stroke } from '@/lib/strokes';

export interface BoardCallbacks {
    /** Any visual change (redraw). */
    onChange?: () => void;
    /** A stroke started or grew: all strokes including the in-progress one. */
    onStrokeProgress?: (strokes: Stroke[]) => void;
    /** A stroke was committed. */
    onStrokeEnd?: (strokes: Stroke[]) => void;
    /** Undo / clear. */
    onEdit?: (strokes: Stroke[]) => void;
}

export interface BoardController {
    model: BoardModel;
    strokeCount: number;
    isDrawing: boolean;
    begin: (point: Point, source: InputSource) => void;
    extend: (point: Point, source: InputSource) => void;
    end: (source: InputSource, minLength?: number) => void;
    resume: (stroke: Stroke, source: InputSource) => boolean;
    undo: () => void;
    clear: () => void;
}

export function useBoard(callbacks: BoardCallbacks): BoardController {
    const model = useRef(new BoardModel()).current;
    const cb = useRef(callbacks);
    cb.current = callbacks;
    const [strokeCount, setStrokeCount] = useState(0);
    const [isDrawing, setIsDrawing] = useState(false);

    const sync = useCallback(() => {
        setStrokeCount(model.strokes.length);
        setIsDrawing(model.isDrawing);
        cb.current.onChange?.();
    }, [model]);

    const begin = useCallback(
        (point: Point, source: InputSource) => {
            if (model.begin(point, source)) {
                sync();
                cb.current.onStrokeProgress?.(model.snapshot());
            }
        },
        [model, sync],
    );

    const extend = useCallback(
        (point: Point, source: InputSource) => {
            if (model.extend(point, source)) {
                cb.current.onChange?.();
                cb.current.onStrokeProgress?.(model.snapshot());
            }
        },
        [model],
    );

    const end = useCallback(
        (source: InputSource, minLength?: number) => {
            if (model.end(source, minLength)) {
                sync();
                cb.current.onStrokeEnd?.(model.snapshot());
            }
        },
        [model, sync],
    );

    const resume = useCallback(
        (stroke: Stroke, source: InputSource) => {
            if (!model.resume(stroke, source)) {
                return false;
            }
            sync();
            cb.current.onStrokeProgress?.(model.snapshot());
            return true;
        },
        [model, sync],
    );

    const undo = useCallback(() => {
        if (model.undo()) {
            sync();
            cb.current.onEdit?.(model.snapshot());
        }
    }, [model, sync]);

    const clear = useCallback(() => {
        if (model.clear()) {
            sync();
            cb.current.onEdit?.(model.snapshot());
        }
    }, [model, sync]);

    return useMemo(
        () => ({ model, strokeCount, isDrawing, begin, extend, end, resume, undo, clear }),
        [model, strokeCount, isDrawing, begin, extend, end, resume, undo, clear],
    );
}
