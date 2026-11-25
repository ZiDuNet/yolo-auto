import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Download, FileBox, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Empty } from "@/components/ui/empty";
import { Skeleton } from "@/components/ui/skeleton";
import { apiErrorMessage } from "@/lib/errors";
import { formatBytes, formatRelativeTime } from "@/lib/toolsFormat";
import { artifactDownloadUrl, deleteArtifact } from "@/services/toolsApi";
import type { Artifact } from "@/types/tools";

export function ArtifactList({
  artifacts,
  isLoading = false,
  isError = false,
  onDeleted,
}: {
  artifacts: Artifact[];
  isLoading?: boolean;
  isError?: boolean;
  onDeleted?: (id: string) => void;
}) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const remove = useMutation({
    mutationFn: deleteArtifact,
    onSuccess: async (_result, id) => {
      toast.success(t("tools.artifacts.deleted"));
      onDeleted?.(id);
      await queryClient.invalidateQueries({ queryKey: ["artifacts"] });
    },
    onError: (error) => toast.error(apiErrorMessage(error, t("tools.artifacts.deleteFailed"))),
  });

  if (isLoading) {
    return (
      <div className="grid gap-2">
        {[0, 1, 2].map((item) => <Skeleton key={item} className="h-16 w-full rounded-lg" />)}
      </div>
    );
  }

  if (isError) {
    return <p className="text-sm text-destructive">{t("tools.artifacts.loadFailed")}</p>;
  }

  if (artifacts.length === 0) {
    return <Empty className="min-h-32" title={t("tools.artifacts.empty")} description={t("tools.artifacts.emptyHint")} />;
  }

  return (
    <ul className="grid grid-cols-1 gap-2">
      {artifacts.map((artifact) => {
        const deleting = remove.isPending && remove.variables === artifact.id;
        return (
          <li
            key={artifact.id}
            className="flex min-w-0 items-start gap-3 rounded-lg border border-border/80 bg-muted/15 p-3 transition-colors hover:bg-muted/30"
          >
            <div className="mt-0.5 grid size-9 shrink-0 place-items-center rounded-lg bg-background text-muted-foreground ring-1 ring-border/70">
              <FileBox className="size-4" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex min-w-0 items-center gap-2">
                <span className="truncate text-sm font-medium" title={artifact.name}>{artifact.name}</span>
                <Badge variant="muted" className="shrink-0">{artifact.format || artifact.kind}</Badge>
              </div>
              <p className="mt-1 text-xs text-muted-foreground">
                {formatBytes(artifact.sizeBytes)} · {formatRelativeTime(artifact.createdAt, t)}
              </p>
            </div>
            <div className="flex shrink-0 items-center">
              <Button variant="ghost" size="icon" asChild title={t("tools.artifacts.download")}>
                <a href={artifactDownloadUrl(artifact)} download={artifact.name} aria-label={t("tools.artifacts.download")}>
                  <Download />
                </a>
              </Button>
              <Button
                variant="ghost"
                size="icon"
                className="text-muted-foreground hover:text-destructive"
                disabled={deleting}
                title={t("tools.artifacts.delete")}
                aria-label={t("tools.artifacts.delete")}
                onClick={() => {
                  if (window.confirm(t("tools.artifacts.deleteConfirm", { name: artifact.name }))) {
                    remove.mutate(artifact.id);
                  }
                }}
              >
                <Trash2 />
              </Button>
            </div>
          </li>
        );
      })}
    </ul>
  );
}
