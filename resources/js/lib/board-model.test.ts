import { describe, expect, it } from 'vite-plus/test';
import { BoardModel } from './board-model';

describe('BoardModel', () => {
    it('records a stroke from a single source', () => {
        const board = new BoardModel();
        expect(board.begin({ x: 0, y: 0 }, 'pointer')).toBe(true);
        expect(board.begin({ x: 9, y: 9 }, 'hand')).toBe(false);
        expect(board.extend({ x: 5, y: 0 }, 'hand')).toBe(false);
        expect(board.extend({ x: 5, y: 0 }, 'pointer')).toBe(true);
        expect(board.isDrawing).toBe(true);
        expect(board.isDrawingWith('hand')).toBe(false);
        expect(board.snapshot()).toHaveLength(1);
        expect(board.pointCount).toBe(2);
        expect(board.end('hand')).toBe(false);
        expect(board.end('pointer')).toBe(true);
        expect(board.strokes).toHaveLength(1);
        expect(board.isDrawing).toBe(false);
        expect(board.end('pointer')).toBe(false);
    });

    it('undoes the in-progress stroke first, then committed strokes', () => {
        const board = new BoardModel();
        board.begin({ x: 0, y: 0 }, 'hand');
        board.end('hand');
        board.begin({ x: 10, y: 0 }, 'hand');
        expect(board.undo()).toBe(true);
        expect(board.isDrawing).toBe(false);
        expect(board.strokes).toHaveLength(1);
        expect(board.undo()).toBe(true);
        expect(board.undo()).toBe(false);
    });

    it('clears everything', () => {
        const board = new BoardModel();
        expect(board.clear()).toBe(false);
        board.begin({ x: 0, y: 0 }, 'pointer');
        expect(board.clear()).toBe(true);
        expect(board.snapshot()).toEqual([]);
    });

    it('drops empty strokes on end', () => {
        const board = new BoardModel();
        board.begin({ x: 0, y: 0 }, 'pointer');
        (board.current as unknown[]).length = 0;
        board.end('pointer');
        expect(board.strokes).toHaveLength(0);
    });

    it('drops strokes shorter than minLength on end', () => {
        const board = new BoardModel();
        board.begin({ x: 0, y: 0 }, 'hand');
        board.extend({ x: 3, y: 0 }, 'hand');
        expect(board.end('hand', 6)).toBe(true);
        expect(board.strokes).toHaveLength(0);
        expect(board.isDrawing).toBe(false);

        board.begin({ x: 0, y: 0 }, 'hand');
        board.extend({ x: 6, y: 0 }, 'hand');
        board.end('hand', 6);
        expect(board.strokes).toHaveLength(1);

        board.begin({ x: 50, y: 50 }, 'pointer');
        board.end('pointer');
        expect(board.strokes).toHaveLength(2);
    });

    it('resumes the last committed stroke only', () => {
        const board = new BoardModel();
        board.begin({ x: 0, y: 0 }, 'hand');
        board.extend({ x: 10, y: 0 }, 'hand');
        board.end('hand');
        const first = board.strokes[0];
        expect(board.resume(first, 'hand')).toBe(true);
        expect(board.current).toBe(first);
        expect(board.strokes).toHaveLength(0);
        expect(board.resume(first, 'hand')).toBe(false);
        board.extend({ x: 20, y: 0 }, 'hand');
        board.end('hand');
        expect(board.strokes).toEqual([
            [
                { x: 0, y: 0 },
                { x: 10, y: 0 },
                { x: 20, y: 0 },
            ],
        ]);

        board.begin({ x: 0, y: 50 }, 'pointer');
        board.end('pointer');
        expect(board.resume(first, 'hand')).toBe(false);
    });
});
