import type { TrackerStatus as Status } from '@/tracking/types';

export const STATUS_TEXT: Record<Status, string> = {
    loading: 'carregando',
    active: 'ativo',
    'no-camera': 'sem câmera',
    error: 'erro',
    fake: 'fake',
};

const DOT: Record<Status, string> = {
    loading: 'bg-graphite motion-safe:animate-pulse',
    active: 'bg-accent',
    'no-camera': 'bg-danger',
    error: 'bg-danger',
    fake: 'bg-ink',
};

export function TrackerStatus({ status }: { status: Status }) {
    return (
        <p className="flex items-center gap-2 text-sm text-graphite">
            <span aria-hidden="true" className={`inline-block size-2 rounded-full ${DOT[status]}`} />
            <span>
                Rastreamento:{' '}
                <span data-testid="tracker-status" data-status={status} className="font-medium text-ink">
                    {STATUS_TEXT[status]}
                </span>
            </span>
        </p>
    );
}
