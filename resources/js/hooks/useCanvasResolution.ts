import { useEffect, useRef, type RefObject } from 'react';
import { BOARD_HEIGHT, BOARD_WIDTH } from '@/lib/geometry';

/** Sizes the canvas backing store to its CSS size × devicePixelRatio and redraws on change. */
export function useCanvasResolution(ref: RefObject<HTMLCanvasElement | null>, redraw: () => void): void {
    const redrawRef = useRef(redraw);
    redrawRef.current = redraw;

    useEffect(() => {
        const canvas = ref.current;
        if (!canvas) {
            return;
        }
        const apply = () => {
            const dpr = window.devicePixelRatio || 1;
            const rect = canvas.getBoundingClientRect();
            const width = Math.max(1, Math.round((rect.width || BOARD_WIDTH) * dpr));
            const height = Math.max(1, Math.round((rect.height || BOARD_HEIGHT) * dpr));
            if (canvas.width !== width || canvas.height !== height) {
                canvas.width = width;
                canvas.height = height;
            }
            redrawRef.current();
        };
        apply();
        window.addEventListener('resize', apply);
        const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(apply);
        observer?.observe(canvas);
        return () => {
            window.removeEventListener('resize', apply);
            observer?.disconnect();
        };
    }, [ref]);
}
