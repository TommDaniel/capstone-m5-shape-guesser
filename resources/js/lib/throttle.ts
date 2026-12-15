export interface Throttled<A extends unknown[]> {
    (...args: A): void;
    /** Runs the pending trailing call now (if any). */
    flush(): void;
    /** Drops the pending trailing call. */
    cancel(): void;
}

/**
 * Leading + trailing throttle: the first call runs immediately, calls during the window are
 * coalesced and the latest arguments run once when the window ends.
 */
export function throttle<A extends unknown[]>(fn: (...args: A) => void, wait: number): Throttled<A> {
    let timer: ReturnType<typeof setTimeout> | null = null;
    let pending: A | null = null;
    let lastRun = -Infinity;

    const run = (args: A) => {
        lastRun = Date.now();
        fn(...args);
    };

    const onTimer = () => {
        timer = null;
        if (pending) {
            const args = pending;
            pending = null;
            run(args);
        }
    };

    const throttled = ((...args: A) => {
        const remaining = wait - (Date.now() - lastRun);
        if (remaining <= 0 && timer === null) {
            run(args);
            return;
        }
        pending = args;
        if (timer === null) {
            timer = setTimeout(onTimer, Math.max(0, remaining));
        }
    }) as Throttled<A>;

    throttled.flush = () => {
        if (timer !== null) {
            clearTimeout(timer);
        }
        onTimer();
    };

    throttled.cancel = () => {
        if (timer !== null) {
            clearTimeout(timer);
        }
        timer = null;
        pending = null;
    };

    return throttled;
}
