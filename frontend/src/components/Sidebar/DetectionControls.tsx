import { useState } from "react";
import { Loader2 } from "lucide-react";

import { CategoryManagerDialog } from "@/components/CategoryManagerDialog";
import { Alert, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { useAppStore } from "@/store/useAppStore";

interface Props {
  recentCategories: string[];
  loading: boolean;
  filesCount: number;
  batchProgress: { current: number; total: number };
  onDetect: () => void;
  validationOnly?: boolean;
}

export function DetectionControls({
  recentCategories,
  loading,
  filesCount,
  batchProgress,
  onDetect,
  validationOnly = false,
}: Props) {
  const { t } = useTranslation();
  const {
    appMode,
    currentProjectId,
    detectionModel,
    categories,
    setCategories,
    isTraining,
    useSam2,
    setUseSam2,
    useSam3,
    useSam3Seg,
    setUseSam3Seg,
    sam3Threshold,
    setSam3Threshold,
    sam3MaskThreshold,
    setSam3MaskThreshold,
    sam2ScoreThreshold,
    setSam2ScoreThreshold,
    annotationConcurrency,
    setAnnotationConcurrency,
    disableThinking,
    setDisableThinking,
  } = useAppStore();
  const [managerOpen, setManagerOpen] = useState(false);

  return (
    <>
      {!validationOnly ? (
        <div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">{t("common.categories")}</p>
          <CategoryInput
            categories={categories}
            onChange={setCategories}
            disabled={loading}
            recentCategories={recentCategories}
          />
          {currentProjectId && (
            <div className="mt-2 flex justify-end">
              <button
                type="button"
                onClick={() => setManagerOpen(true)}
                className="text-[11px] font-medium text-primary hover:underline"
              >
                {t("categories.manage")}
              </button>
            </div>
          )}
          <CategoryManagerDialog
            open={managerOpen}
            onOpenChange={setManagerOpen}
            projectId={currentProjectId}
            fallbackCategories={categories}
          />
          {detectionModel === "yolo" && (
            <p className="mt-1 text-[10px] leading-relaxed text-muted-foreground/80">
              {t("yoloPrelabel.categoryInputHint")}
            </p>
          )}
        </div>
      ) : null}

      {appMode === "annotate" && !useSam3 && detectionModel !== "yolo" && (
        <>
          <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
            <Checkbox checked={useSam2} onCheckedChange={(value) => setUseSam2(value === true)} />
            {t("home.useSam2")}
          </label>
          {useSam2 && (
            <div className="flex items-center gap-2 text-xs text-gray-500">
              <span className="flex-shrink-0">{`Score ≥ ${sam2ScoreThreshold.toFixed(1)}`}</span>
              <input
                type="range" min="0" max="1" step="0.1"
                value={sam2ScoreThreshold}
                onChange={(e) => setSam2ScoreThreshold(parseFloat(e.target.value))}
                className="flex-1 h-1 accent-primary-600 cursor-pointer"
              />
            </div>
          )}
        </>
      )}
      {appMode === "annotate" && useSam3 && (
        <>
          <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
            <Checkbox checked={useSam3Seg} onCheckedChange={(value) => setUseSam3Seg(value === true)} />
            {t("home.useSam3Seg")}
          </label>
          <div className="flex items-center gap-2 text-xs text-gray-500">
            <span className="flex-shrink-0">{`Conf ≥ ${sam3Threshold.toFixed(1)}`}</span>
            <input
              type="range" min="0" max="1" step="0.05"
              value={sam3Threshold}
              onChange={(e) => setSam3Threshold(parseFloat(e.target.value))}
              className="flex-1 h-1 accent-primary-600 cursor-pointer"
            />
          </div>
          <div className="flex items-center gap-2 text-xs text-gray-500">
            <span className="flex-shrink-0">{`Mask ≥ ${sam3MaskThreshold.toFixed(1)}`}</span>
            <input
              type="range" min="0" max="1" step="0.05"
              value={sam3MaskThreshold}
              onChange={(e) => setSam3MaskThreshold(parseFloat(e.target.value))}
              className="flex-1 h-1 accent-primary-600 cursor-pointer"
            />
          </div>
        </>
      )}

      {appMode === "annotate" && (
        <div className="space-y-1.5 rounded-lg border border-border/60 p-2.5">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="text-muted-foreground">{t("home.batchConcurrency")}</span>
            <select
              value={annotationConcurrency}
              disabled={loading}
              onChange={(e) => setAnnotationConcurrency(Number(e.target.value))}
              className="h-6 rounded-md border border-input bg-background px-1.5 text-xs"
            >
              {[1, 2, 3, 4, 6, 8].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </div>
          {detectionModel !== "yolo" && (
            <>
              <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
                <Checkbox
                  checked={disableThinking}
                  disabled={loading}
                  onCheckedChange={(value) => setDisableThinking(value === true)}
                />
                {t("home.disableThinking")}
              </label>
              <p className="text-[11px] text-muted-foreground/70">
                {t("home.disableThinkingHint")}
              </p>
            </>
          )}
        </div>
      )}

      {isTraining && (
        <Alert variant="warning"><span className="inline-block size-2 animate-pulse rounded-full bg-amber-500" /><AlertTitle>{t("trainingPanel.trainingInProgress")}</AlertTitle></Alert>
      )}

      <Button
        size="lg"
        disabled={
          isTraining || loading || filesCount === 0
          || (appMode !== "validate" && detectionModel !== "yolo" && categories.length === 0)
        }
        onClick={onDetect}
        className="w-full"
      >
        {loading ? (
          <>
            <Loader2 className="animate-spin" />
            {batchProgress.total > 1
              ? t("home.detectingCount", { current: batchProgress.current, total: batchProgress.total })
              : t("home.detectingDefault")}
          </>
        ) : appMode === "validate" ? (
          t("home.yoloValidation")
        ) : detectionModel === "yolo" ? (
          filesCount > 1
            ? t("yoloPrelabel.startCount", { count: filesCount })
            : t("yoloPrelabel.start")
        ) : filesCount > 1 ? (
          t("home.detectBtnImageCount", { count: filesCount })
        ) : (
          t("home.detectBtnImage")
        )}
      </Button>
    </>
  );
}
