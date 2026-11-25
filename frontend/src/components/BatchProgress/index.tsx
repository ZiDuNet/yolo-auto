interface Props {
  current: number;
  total: number;
  completed: number;
  onCancel: () => void;
  failed?: number;
  onRetry?: () => void;
}

export function BatchProgress({
  current,
  total,
  completed,
  onCancel,
  failed = 0,
  onRetry,
}: Props) {
  const { t } = useTranslation();
  const running = total > 0;
  if (total <= 1 && failed <= 0) return null;

  return (
    <div className="space-y-2">
      {total > 1 && (
        <div className="rounded border border-gray-100 p-2">
          <p className="text-xs text-gray-500">{t("batchProgress.title")}</p>
          <div className="mt-1 h-1.5 rounded-full bg-gray-100 overflow-hidden">
            <div
              className="h-full rounded-full bg-primary-500 transition-all"
              style={{ width: `${(current / total) * 100}%` }}
            />
          </div>
          <p className="text-xs text-gray-400 mt-1">
            {t("batchProgress.status", { completed, total })}
          </p>
        </div>
      )}
      {failed > 0 && !running && (
        <div className="flex items-center justify-between gap-2 rounded border border-red-200 bg-red-50 px-2 py-1.5 text-xs text-red-600">
          <span>{t("batchProgress.failed", { count: failed })}</span>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="rounded border border-red-300 px-2 py-0.5 font-medium text-red-600 transition-colors hover:bg-red-100"
            >
              {t("common.retry")}
            </button>
          )}
        </div>
      )}
      {total > 1 && current < total && (
        <button
          type="button"
          onClick={onCancel}
          className="w-full rounded border border-red-200 py-1.5 text-xs font-medium text-red-500 hover:bg-red-50 transition-colors"
        >
          {t("batchProgress.cancel")}
        </button>
      )}
    </div>
  );
}
