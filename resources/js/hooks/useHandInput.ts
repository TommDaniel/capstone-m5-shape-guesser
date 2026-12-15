import { useCallback, useEffect, useRef, useState } from 'react';
import { BOARD_HEIGHT, BOARD_WIDTH, type Point } from '@/lib/geometry';
import { HAND_LOST_MS, HandCursor } from '@/lib/hand-cursor';
import type { HandFrame, HandLandmark } from '@/tracking/types';
import type { BoardController } from './useBoard';

export type PinchState = 'none' | 'open' | 'closed';

export interface HandView {
    landmarks: HandLandmark[] | null;
    pinched: boolean;
}

export interface HandInputCallbacks {
    /** Board-space cursor (logical px) or null when the hand is gone. */
    onCursor: (cursor: (Point & { pinched: boolean }) | null) => void;
    /** Latest landmarks for the webcam overlay. */
    onHand: (hand: HandView) => void;
}

export interface HandInput {
    handleFrame: (frame: HandFrame) => void;
    pinch: PinchState;
    ratio: number | null;
}

/**
 * Converts tracker frames into board actions. The real and fake trackers both feed this, so the
 * pinch → stroke logic is identical in production and E2E.
 */
export function useHandInput(
    board: Pick<BoardController, 'begin' | 'extend' | 'end'>,
    callbacks: HandInputCallbacks,
    lostMs = HAND_LOST_MS,
): HandInput {
    const cursor = useRef(new HandCursor()).current;
    const cb = useRef(callbacks);
    cb.current = callbacks;
    const boardRef = useRef(board);
    boardRef.current = board;
    const lostTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
    const [pinch, setPinch] = useState<PinchState>('none');
    const [ratio, setRatio] = useState<number | null>(null);

    const handLost = useCallback(() => {
        lostTimer.current = null;
        boardRef.current.end('hand');
        cursor.reset();
        cb.current.onCursor(null);
        setPinch('none');
        setRatio(null);
    }, [cursor]);

    const handleFrame = useCallback(
        (frame: HandFrame) => {
            if (!frame.landmarks) {
                cb.current.onHand({ landmarks: null, pinched: false });
                if (lostTimer.current === null) {
                    lostTimer.current = setTimeout(handLost, lostMs);
                }
                return;
            }
            if (lostTimer.current !== null) {
                clearTimeout(lostTimer.current);
                lostTimer.current = null;
            }

            const state = cursor.update(frame.landmarks, frame.timestamp);
            const point = { x: state.cursor.x * BOARD_WIDTH, y: state.cursor.y * BOARD_HEIGHT };
            const actions = boardRef.current;
            if (state.pinched) {
                actions.begin(point, 'hand');
                actions.extend(point, 'hand');
            } else {
                actions.end('hand');
            }

            cb.current.onCursor({ ...point, pinched: state.pinched });
            cb.current.onHand({ landmarks: frame.landmarks, pinched: state.pinched });
            setPinch(state.pinched ? 'closed' : 'open');
            setRatio(state.ratio === null ? null : Math.round(state.ratio * 100) / 100);
        },
        [cursor, handLost, lostMs],
    );

    useEffect(
        () => () => {
            if (lostTimer.current !== null) {
                clearTimeout(lostTimer.current);
            }
        },
        [],
    );

    return { handleFrame, pinch, ratio };
}
