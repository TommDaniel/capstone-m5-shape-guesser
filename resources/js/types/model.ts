/**
 * Payload of GET /api/model, also passed as the `model` Inertia prop (see docs/CONTRACTS.md):
 * models/metrics.json merged with `classes`, metrics at the top level.
 */
export interface ModelInfo {
    classes?: string[];
    architecture?: string;
    parameters?: number;
    test_accuracy?: number;
    val_accuracy?: number;
    train_accuracy?: number;
    by_completion?: Record<string, number>;
    early_guess?: { mean_completion?: number; median_completion?: number; [key: string]: unknown };
    trained_at?: string;
    seed?: number;
    epochs_run?: number;
    /** Legacy nested shape; top-level fields win when both exist. */
    metrics?: {
        test_accuracy?: number;
        by_completion?: Record<string, number>;
        early_guess_mean_completion?: number;
        [key: string]: unknown;
    };
    [key: string]: unknown;
}

export interface ModelSummary {
    testAccuracy: number | null;
    byCompletion: Array<[string, number]>;
    earlyGuessCompletion: number | null;
}

function num(value: unknown): number | null {
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** Reads metrics from the canonical top level, falling back to the legacy nested `metrics` object. */
export function summarizeModel(model: ModelInfo): ModelSummary {
    const nested = model.metrics ?? {};
    const byCompletion = model.by_completion ?? nested.by_completion ?? {};
    return {
        testAccuracy: num(model.test_accuracy) ?? num(nested.test_accuracy),
        byCompletion: Object.entries(byCompletion)
            .filter((entry): entry is [string, number] => num(entry[1]) !== null)
            .sort(([a], [b]) => a.localeCompare(b)),
        earlyGuessCompletion: num(model.early_guess?.mean_completion) ?? num(nested.early_guess_mean_completion),
    };
}
