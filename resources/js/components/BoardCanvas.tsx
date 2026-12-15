import type { PointerEvent as ReactPointerEvent, RefObject } from 'react';
import type { BoardController } from '@/hooks/useBoard';
import { clientToBoard } from '@/lib/geometry';

type Actions = Pick<BoardController, 'begin' | 'extend' | 'end'>;

/** White board canvas; mouse, touch and pen draw through Pointer Events. */
export function BoardCanvas({ canvasRef, board }: { canvasRef: RefObject<HTMLCanvasElement | null>; board: Actions }) {
    const toBoard = (event: ReactPointerEvent<HTMLCanvasElement>) =>
        clientToBoard(event.clientX, event.clientY, event.currentTarget.getBoundingClientRect());

    const onPointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
        if (event.pointerType === 'mouse' && event.button !== 0) {
            return;
        }
        event.preventDefault();
        try {
            event.currentTarget.setPointerCapture(event.pointerId);
        } catch {
            // Capture is a nicety (keeps the stroke when leaving the canvas); drawing works without it.
        }
        board.begin(toBoard(event), 'pointer');
    };

    const onPointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
        const native = event.nativeEvent;
        const samples = typeof native.getCoalescedEvents === 'function' ? native.getCoalescedEvents() : [];
        const rect = event.currentTarget.getBoundingClientRect();
        for (const sample of samples.length > 0 ? samples : [event]) {
            board.extend(clientToBoard(sample.clientX, sample.clientY, rect), 'pointer');
        }
    };

    const onPointerEnd = () => board.end('pointer');

    return (
        <canvas
            ref={canvasRef}
            data-testid="board-canvas"
            role="img"
            aria-label="Lousa de desenho. Desenhe com a pinça diante da câmera, com o mouse, o dedo ou a caneta."
            className="block aspect-[4/3] w-full cursor-crosshair touch-none bg-white"
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerEnd}
            onPointerCancel={onPointerEnd}
            onLostPointerCapture={onPointerEnd}
        />
    );
}
