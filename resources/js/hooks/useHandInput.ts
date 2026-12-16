import { useCallback, useEffect, useRef, useState } from 'react';
import { BOARD_HEIGHT, BOARD_WIDTH, type Point } from '@/lib/geometry';
import { HAND_LOST_MS, HandCursor } from '@/lib/hand-cursor';
import { isOpenPalm, PalmHold } from '@/lib/palm';
import { canRejoin, MIN_HAND_STROKE_PX, type StrokeRelease } from '@/lib/pinch-flicker';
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
    /** Open palm held long enough: clear the board. */
    onPalmClear?: () => void;
}

export interface HandInput {
    handleFrame: (frame: HandFrame) => void;
    pinch: PinchState;
    ratio: number | null;
    /** 0–1 progress of the open-palm "clear" gesture. */
    palmProgress: number;
}

type HandBoard = Pick<BoardController, 'model' | 'begin' | 'extend' | 'end' | 'resume'>;

/**
 * Converts tracker frames into board actions. The real and fake trackers both feed this, so the
 * pinch → stroke logic (flicker filtering, palm gesture) is identical in production and E2E.
 */
export function useHandInput(board: HandBoard, callbacks: HandInputCallbacks, lostMs = HAND_LOST_MS): HandInput {
    const cursor = useRef(new HandCursor()).current;
    const palm = useRef(new PalmHold()).current;
    const cb = useRef(callbacks);
    cb.current = callbacks;
    const boardRef = useRef(board);
    boardRef.current = board;
    const lostTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
    const wasPinched = useRef(false);
    const lastPoint = useRef<Point | null>(null);
    const release = useRef<StrokeRelease | null>(null);
    const [pinch, setPinch] = useState<PinchState>('none');
    const [ratio, setRatio] = useState<number | null>(null);
    const [palmProgress, setPalmProgress] = useState(0);

    /** Ends the hand stroke, dropping flicker dots, and remembers it in case the pinch re-closes. */
    const lift = useCallback((at: number) => {
        const actions = boardRef.current;
        const committed = actions.model.strokes.length;
        actions.end('hand', MIN_HAND_STROKE_PX);
        const strokes = actions.model.strokes;
        const end = lastPoint.current;
        release.current = strokes.length > committed && end ? { stroke: strokes[strokes.length - 1], at, end } : null;
    }, []);

    const handLost = useCallback(() => {
        lostTimer.current = null;
        boardRef.current.end('hand', MIN_HAND_STROKE_PX);
        release.current = null;
        wasPinched.current = false;
        lastPoint.current = null;
        cursor.reset();
        palm.reset();
        cb.current.onCursor(null);
        setPinch('none');
        setRatio(null);
        setPalmProgress(0);
    }, [cursor, palm]);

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

            const state = cursor.update(frame.landmarks, frame.timestamp, frame.aspect);
            const point = { x: state.cursor.x * BOARD_WIDTH, y: state.cursor.y * BOARD_HEIGHT };
            const actions = boardRef.current;
            if (state.pinched) {
                const rejoin = !wasPinched.current && canRejoin(release.current, point, frame.timestamp);
                if (!(rejoin && actions.resume(release.current!.stroke, 'hand'))) {
                    actions.begin(point, 'hand');
                }
                actions.extend(point, 'hand');
                lastPoint.current = point;
            } else if (wasPinched.current) {
                lift(frame.timestamp);
            }
            wasPinched.current = state.pinched;

            const hold = palm.update(!state.pinched && isOpenPalm(frame.landmarks), frame.timestamp);
            if (hold.fired) {
                release.current = null;
                cb.current.onPalmClear?.();
            }

            cb.current.onCursor({ ...point, pinched: state.pinched });
            cb.current.onHand({ landmarks: frame.landmarks, pinched: state.pinched });
            setPinch(state.pinched ? 'closed' : 'open');
            setRatio(state.ratio === null ? null : Math.round(state.ratio * 100) / 100);
            setPalmProgress(Math.round(hold.progress * 100) / 100);
        },
        [cursor, palm, handLost, lift, lostMs],
    );

    useEffect(
        () => () => {
            if (lostTimer.current !== null) {
                clearTimeout(lostTimer.current);
            }
        },
        [],
    );

    return { handleFrame, pinch, ratio, palmProgress };
}
