import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import { Modal } from "@/components/ui/ant-compat";
import { Button } from "@/components/ui/button";
import { reidSearch } from "@/services/api";
import type { ReidMatch } from "@/services/api";
import type { TrainingJob } from "@/types";

interface Props {
  job: TrainingJob;
  open: boolean;
  onClose: () => void;
}

export function ReidSearchModal({ job, open, onClose }: Props) {
  const { t } = useTranslation();
  const [query, setQuery] = useState<File | null>(null);
  const [gallery, setGallery] = useState<File[]>([]);
  const [matches, setMatches] = useState<ReidMatch[]>([]);
  const [running, setRunning] = useState(false);
  const [info, setInfo] = useState<{ gallerySize: number; embeddingSize: number } | null>(null);

  const queryUrl = useMemo(() => (query ? URL.createObjectURL(query) : null), [query]);
  const galleryUrls = useMemo(
    () => gallery.map((file) => URL.createObjectURL(file)),
    [gallery],
  );

  useEffect(
    () => () => {
      if (queryUrl) URL.revokeObjectURL(queryUrl);
      galleryUrls.forEach((url) => URL.revokeObjectURL(url));
    },
    [galleryUrls, queryUrl],
  );

  const run = async () => {
    if (!query) {
      toast.error(t("reid.selectQuery"));
      return;
    }
    if (gallery.length === 0) {
      toast.error(t("reid.selectGallery"));
      return;
    }
    setRunning(true);
    try {
      const result = await reidSearch(job.id, query, gallery, Math.min(20, gallery.length));
      setMatches(result.matches);
      setInfo({ gallerySize: result.gallerySize, embeddingSize: result.embeddingSize });
    } catch (error) {
      toast.error(error instanceof Error ? error.message : t("reid.failed"));
    } finally {
      setRunning(false);
    }
  };

  return (
    <Modal open={open} onCancel={onClose} footer={null} width={760} title={t("reid.title")}>
      <div className="space-y-3 text-xs">
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="rounded-lg border border-dashed border-border p-3">
            <span className="mb-1 block font-medium">{t("reid.query")}</span>
            <input
              type="file"
              accept="image/*"
              onChange={(event) => {
                setQuery(event.target.files?.[0] ?? null);
                setMatches([]);
              }}
              className="w-full text-[11px]"
            />
            {queryUrl && (
              <img src={queryUrl} alt="query" className="mt-2 h-32 w-full rounded object-contain bg-muted" />
            )}
          </label>
          <label className="rounded-lg border border-dashed border-border p-3">
            <span className="mb-1 block font-medium">{t("reid.gallery")}</span>
            <input
              type="file"
              accept="image/*"
              multiple
              onChange={(event) => {
                setGallery(Array.from(event.target.files ?? []));
                setMatches([]);
              }}
              className="w-full text-[11px]"
            />
            <span className="mt-1 block text-muted-foreground">
              {t("reid.gallerySelected", { count: gallery.length })}
            </span>
          </label>
        </div>

        <div className="flex items-center gap-2">
          <Button type="button" onClick={run} disabled={running}>
            {running ? t("reid.searching") : t("reid.search")}
          </Button>
          {info && (
            <span className="text-muted-foreground">
              {t("reid.summary", {
                gallery: info.gallerySize,
                dim: info.embeddingSize,
              })}
            </span>
          )}
        </div>

        {matches.length > 0 && (
          <ul className="max-h-80 space-y-1.5 overflow-y-auto pr-1">
            {matches.map((match, rank) => {
              const file = gallery[match.index];
              return (
                <li
                  key={`${match.index}-${rank}`}
                  className="flex items-center gap-3 rounded-lg border border-border bg-card p-2"
                >
                  <span className="w-6 text-center font-mono text-muted-foreground">
                    {rank + 1}
                  </span>
                  {galleryUrls[match.index] && (
                    <img
                      src={galleryUrls[match.index]}
                      alt={match.name}
                      className="h-12 w-12 rounded object-cover"
                    />
                  )}
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-medium">{file?.name ?? match.name}</p>
                    <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-muted">
                      <div
                        className="h-full rounded-full bg-primary"
                        style={{ width: `${Math.max(0, Math.min(1, match.score)) * 100}%` }}
                      />
                    </div>
                  </div>
                  <span className="font-mono text-sm font-semibold">
                    {(match.score * 100).toFixed(1)}%
                  </span>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </Modal>
  );
}
