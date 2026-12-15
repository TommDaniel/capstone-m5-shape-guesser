import { useEffect, useRef } from 'react';

export interface Shortcuts {
    onClear: () => void;
    onUndo: () => void;
}

function isEditable(target: EventTarget | null): boolean {
    if (!(target instanceof HTMLElement)) {
        return false;
    }
    return target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName);
}

/** C / Esc clears the board; Z (or Ctrl/⌘+Z) undoes the last stroke. */
export function useKeyboardShortcuts(shortcuts: Shortcuts): void {
    const ref = useRef(shortcuts);
    ref.current = shortcuts;

    useEffect(() => {
        const onKeyDown = (event: KeyboardEvent) => {
            if (event.defaultPrevented || event.altKey || isEditable(event.target)) {
                return;
            }
            const key = event.key.toLowerCase();
            const modified = event.ctrlKey || event.metaKey;
            if (key === 'z') {
                event.preventDefault();
                ref.current.onUndo();
            } else if (!modified && (key === 'c' || key === 'escape')) {
                event.preventDefault();
                ref.current.onClear();
            }
        };
        window.addEventListener('keydown', onKeyDown);
        return () => window.removeEventListener('keydown', onKeyDown);
    }, []);
}
