import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';
import { throttle } from './throttle';

describe('throttle', () => {
    beforeEach(() => {
        vi.useFakeTimers();
    });
    afterEach(() => {
        vi.useRealTimers();
    });

    it('runs leading and trailing calls with the latest arguments', () => {
        const fn = vi.fn();
        const t = throttle(fn, 100);
        t(1);
        expect(fn).toHaveBeenCalledWith(1);
        t(2);
        t(3);
        expect(fn).toHaveBeenCalledTimes(1);
        vi.advanceTimersByTime(100);
        expect(fn).toHaveBeenCalledTimes(2);
        expect(fn).toHaveBeenLastCalledWith(3);
        vi.advanceTimersByTime(200);
        expect(fn).toHaveBeenCalledTimes(2);
        t(4);
        expect(fn).toHaveBeenLastCalledWith(4);
    });

    it('cancels and flushes pending calls', () => {
        const fn = vi.fn();
        const t = throttle(fn, 100);
        t('a');
        t('b');
        t.cancel();
        vi.advanceTimersByTime(200);
        expect(fn).toHaveBeenCalledTimes(1);

        vi.advanceTimersByTime(50);
        t('c');
        t('d');
        t.flush();
        expect(fn).toHaveBeenLastCalledWith('d');
        t.flush();
        expect(fn).toHaveBeenCalledTimes(3);
        t.cancel();
    });
});
