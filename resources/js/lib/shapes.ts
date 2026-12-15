export const SHAPES = ['circle', 'square', 'triangle'] as const;
export type Shape = (typeof SHAPES)[number];

export const SHAPE_LABELS: Record<Shape, string> = {
    circle: 'Círculo',
    square: 'Quadrado',
    triangle: 'Triângulo',
};

export const EMPTY_LABEL = 'Desenhe algo…';

export function isShape(value: unknown): value is Shape {
    return typeof value === 'string' && (SHAPES as readonly string[]).includes(value);
}

export function formatPercent(value: number, digits = 0): string {
    return `${(value * 100).toFixed(digits)}%`;
}
