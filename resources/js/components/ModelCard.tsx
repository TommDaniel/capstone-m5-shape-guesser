import { formatPercent } from '@/lib/shapes';
import { summarizeModel, type ModelInfo } from '@/types/model';

const integer = new Intl.NumberFormat('pt-BR');

function formatDate(value: string): string | null {
    const date = new Date(value);
    return Number.isNaN(date.getTime())
        ? null
        : new Intl.DateTimeFormat('pt-BR', { dateStyle: 'medium', timeZone: 'UTC' }).format(date);
}

function completionLabel(range: string): string {
    const [from, to] = range.split('-').map(Number);
    if (!Number.isFinite(from) || !Number.isFinite(to)) {
        return range;
    }
    return `${Math.round(from * 100)}–${Math.round(to * 100)}%`;
}

export function ModelCard({ model }: { model: ModelInfo | null }) {
    if (!model) {
        return (
            <aside data-testid="model-card" aria-labelledby="modelo-titulo" className="grid content-start gap-2">
                <h2 id="modelo-titulo" className="font-serif text-xl text-ink">
                    Sobre o modelo
                </h2>
                <p className="text-sm text-graphite">
                    Os metadados do modelo não chegaram do servidor. Os palpites funcionam se o modelo estiver carregado
                    na API.
                </p>
            </aside>
        );
    }

    const { testAccuracy: accuracy, byCompletion, earlyGuessCompletion } = summarizeModel(model);
    const trained = typeof model.trained_at === 'string' ? formatDate(model.trained_at) : null;

    return (
        <aside data-testid="model-card" aria-labelledby="modelo-titulo" className="grid content-start gap-3">
            <h2 id="modelo-titulo" className="font-serif text-xl text-ink">
                Sobre o modelo
            </h2>
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
                <dt className="text-graphite">Arquitetura</dt>
                <dd className="text-ink">{model.architecture ?? 'não informada'}</dd>
                <dt className="text-graphite">Acurácia no teste</dt>
                <dd className="font-mono tabular-nums text-ink">
                    {accuracy === null ? 'n/d' : formatPercent(accuracy, 1)}
                </dd>
                <dt className="text-graphite">Parâmetros</dt>
                <dd className="font-mono tabular-nums text-ink">
                    {typeof model.parameters === 'number' ? integer.format(model.parameters) : 'n/d'}
                </dd>
                {earlyGuessCompletion !== null && (
                    <>
                        <dt className="text-graphite">Palpite estável</dt>
                        <dd data-testid="model-early-guess" className="text-ink">
                            com <span className="font-mono tabular-nums">{formatPercent(earlyGuessCompletion)}</span> do
                            desenho, em média
                        </dd>
                    </>
                )}
                {trained && (
                    <>
                        <dt className="text-graphite">Treinado em</dt>
                        <dd className="text-ink">{trained}</dd>
                    </>
                )}
            </dl>
            {byCompletion.length > 0 && (
                <div className="grid gap-1 text-sm">
                    <p className="text-graphite">Acurácia por quanto do desenho já foi feito</p>
                    <ul className="grid gap-1">
                        {byCompletion.map(([range, value]) => (
                            <li key={range} className="flex justify-between gap-4 border-b border-rule pb-1">
                                <span className="text-graphite">{completionLabel(range)}</span>
                                <span className="font-mono tabular-nums text-ink">{formatPercent(value, 1)}</span>
                            </li>
                        ))}
                    </ul>
                </div>
            )}
        </aside>
    );
}
