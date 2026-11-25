import { useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, GitMerge, Pencil, X } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  getProject,
  listDetections,
  mergeProjectCategories,
  renameProjectCategory,
} from "@/services/api";
import { useAppStore } from "@/store/useAppStore";
import type { Project } from "@/types";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  projectId: string | null;
  fallbackCategories: string[];
}

export function CategoryManagerDialog({
  open,
  onOpenChange,
  projectId,
  fallbackCategories,
}: Props) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const setCategories = useAppStore((state) => state.setCategories);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [mergeTarget, setMergeTarget] = useState("");
  const [renaming, setRenaming] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [busy, setBusy] = useState(false);

  const projectQuery = useQuery({
    queryKey: ["project", projectId],
    queryFn: () => getProject(projectId ?? ""),
    enabled: open && Boolean(projectId),
  });
  const detectionsQuery = useQuery({
    queryKey: ["detections", "category-counts", projectId],
    queryFn: () => listDetections(1, 100000, projectId ?? undefined),
    enabled: open && Boolean(projectId),
  });

  const counts = useMemo(() => {
    const map = new Map<string, number>();
    for (const detection of detectionsQuery.data?.items ?? []) {
      for (const box of detection.boxes) {
        map.set(box.className, (map.get(box.className) ?? 0) + 1);
      }
    }
    return map;
  }, [detectionsQuery.data]);

  const categories = useMemo(() => {
    const values = [
      ...(projectQuery.data?.categories ?? []),
      ...fallbackCategories,
      ...counts.keys(),
    ];
    return Array.from(new Set(values.filter(Boolean)));
  }, [counts, fallbackCategories, projectQuery.data?.categories]);

  const selectedBoxCount = useMemo(
    () => Array.from(selected).reduce((total, name) => total + (counts.get(name) ?? 0), 0),
    [counts, selected],
  );

  const applyProject = (project: Project) => {
    if (projectId) queryClient.setQueryData(["project", projectId], project);
    setCategories(project.categories);
    void queryClient.invalidateQueries({ queryKey: ["projects"] });
    void queryClient.invalidateQueries({ queryKey: ["detections"] });
  };

  const toggleSelected = (name: string) => {
    const next = new Set(selected);
    if (next.has(name)) next.delete(name);
    else next.add(name);
    setSelected(next);
    if (!mergeTarget.trim() && next.size > 0) {
      setMergeTarget(next.values().next().value ?? "");
    }
  };

  const submitRename = async () => {
    if (!projectId || !renaming) return;
    const nextName = renameValue.trim();
    if (!nextName || nextName === renaming) {
      setRenaming(null);
      return;
    }
    setBusy(true);
    try {
      const project = await renameProjectCategory(projectId, renaming, nextName);
      applyProject(project);
      toast.success(t("categories.renameSuccess"));
      setSelected(new Set());
      setMergeTarget("");
      setRenaming(null);
    } catch (error) {
      console.error("Rename category failed:", error);
      toast.error(t("categories.renameFailed"));
    } finally {
      setBusy(false);
    }
  };

  const submitMerge = async () => {
    if (!projectId) return;
    const target = mergeTarget.trim();
    const sources = Array.from(selected);
    if (sources.length < 2) {
      toast.error(t("categories.selectToMerge"));
      return;
    }
    if (!target) {
      toast.error(t("categories.targetRequired"));
      return;
    }
    setBusy(true);
    try {
      const project = await mergeProjectCategories(projectId, sources, target);
      applyProject(project);
      toast.success(t("categories.mergeSuccess"));
      setSelected(new Set());
      setMergeTarget("");
    } catch (error) {
      console.error("Merge categories failed:", error);
      toast.error(t("categories.mergeFailed"));
    } finally {
      setBusy(false);
    }
  };

  const handleOpenChange = (next: boolean) => {
    if (!next) {
      setSelected(new Set());
      setMergeTarget("");
      setRenaming(null);
    }
    onOpenChange(next);
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>{t("categories.title")}</DialogTitle>
          <DialogDescription>{t("categories.description")}</DialogDescription>
        </DialogHeader>

        {!projectId ? (
          <p className="text-sm text-muted-foreground">{t("categories.empty")}</p>
        ) : (
          <>
            <ul className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
              {categories.length === 0 && (
                <li className="py-6 text-center text-sm text-muted-foreground">
                  {t("categories.empty")}
                </li>
              )}
              {categories.map((name) => (
                <li
                  key={name}
                  className="flex items-center gap-2 rounded-lg border border-border px-2 py-1.5"
                >
                  <input
                    type="checkbox"
                    checked={selected.has(name)}
                    onChange={() => toggleSelected(name)}
                    aria-label={name}
                    className="size-3.5 accent-primary"
                  />
                  {renaming === name ? (
                    <div className="flex min-w-0 flex-1 items-center gap-1">
                      <input
                        autoFocus
                        type="text"
                        value={renameValue}
                        maxLength={256}
                        onChange={(event) => setRenameValue(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key === "Enter") {
                            event.preventDefault();
                            void submitRename();
                          }
                          if (event.key === "Escape") setRenaming(null);
                        }}
                        className="h-7 min-w-0 flex-1 rounded border border-input bg-background px-2 text-xs outline-none focus:ring-1 focus:ring-ring"
                      />
                      <Button
                        size="icon"
                        variant="ghost"
                        className="size-7"
                        disabled={busy}
                        onClick={() => void submitRename()}
                        aria-label={t("categories.save")}
                      >
                        <Check className="size-3.5" />
                      </Button>
                      <Button
                        size="icon"
                        variant="ghost"
                        className="size-7"
                        onClick={() => setRenaming(null)}
                        aria-label={t("categories.cancel")}
                      >
                        <X className="size-3.5" />
                      </Button>
                    </div>
                  ) : (
                    <>
                      <span className="min-w-0 flex-1 truncate text-sm">{name}</span>
                      <span className="shrink-0 text-[11px] text-muted-foreground">
                        {t("categories.boxes", { count: counts.get(name) ?? 0 })}
                      </span>
                      <Button
                        size="icon"
                        variant="ghost"
                        className="size-7"
                        onClick={() => {
                          setRenaming(name);
                          setRenameValue(name);
                        }}
                        title={t("categories.rename")}
                        aria-label={t("categories.rename")}
                      >
                        <Pencil className="size-3.5" />
                      </Button>
                    </>
                  )}
                </li>
              ))}
            </ul>

            <div className="space-y-2 rounded-lg border border-dashed border-border p-2.5">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="text-muted-foreground">{t("categories.mergeTo")}</span>
                <input
                  type="text"
                  list="category-merge-targets"
                  value={mergeTarget}
                  maxLength={256}
                  onChange={(event) => setMergeTarget(event.target.value)}
                  placeholder={t("categories.mergeTargetPlaceholder")}
                  className="h-8 min-w-0 flex-1 rounded border border-input bg-background px-2 text-xs outline-none focus:ring-1 focus:ring-ring"
                />
                <datalist id="category-merge-targets">
                  {categories.map((name) => (
                    <option key={name} value={name} />
                  ))}
                </datalist>
                <Button
                  size="sm"
                  disabled={busy || selected.size < 2 || !mergeTarget.trim()}
                  onClick={() => void submitMerge()}
                >
                  <GitMerge className="size-3.5" />
                  {t("categories.merge")}
                </Button>
              </div>
              <p className="text-[11px] text-muted-foreground">
                {selected.size >= 2
                  ? `${t("categories.mergeSummary", { count: selected.size })} · ${t(
                      "categories.boxes",
                      { count: selectedBoxCount },
                    )}`
                  : t("categories.selectToMerge")}
              </p>
            </div>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
