import { useCallback, useEffect, useMemo, useState } from "react";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { HotkeyHelpDialog } from "@/components/HotkeyHelpDialog";
import { Sidebar } from "@/components/Sidebar";
import { CategoryChangeDialog } from "@/components/CategoryChangeDialog";
import { VideoValidator } from "@/components/VideoValidator";
import { DetectionResult } from "@/components/DetectionResult";
import { useTranslation } from "react-i18next";
import { useAppStore } from "@/store/useAppStore";
import { useDetectionProcess } from "@/hooks/useDetectionProcess";
import { useDetectionHistory } from "@/hooks/useDetectionHistory";
import { useDetectionAnnotation } from "@/hooks/useDetectionAnnotation";
import { useHotkeys } from "@/hooks/useHotkeys";
import type { HotkeyDefinition, HotkeyHelpItem } from "@/hooks/useHotkeys";
import { deleteDetection, markDetectionEmpty } from "@/services/api";

const ARROW_STEPS: Record<string, { x: number; y: number }> = {
  ArrowUp: { x: 0, y: -1 },
  ArrowDown: { x: 0, y: 1 },
  ArrowLeft: { x: -1, y: 0 },
  ArrowRight: { x: 1, y: 0 },
};

export function Home({ simple = false, validationOnly = false }: { simple?: boolean; validationOnly?: boolean }) {
  const { t } = useTranslation();
  const {
    appMode,
    validateModelSource,
    selectedTrainedJobId,
    externalModelFile,
    validateConf,
    validateIou,
    validateVideoId,
    validateRunKey,
    previewUrl,
    setPreviewUrl,
    files,
    setFiles,
    categories,
    canvasMode,
    drawCategory,
    hiddenIndices,
    setCanvasMode,
    setDrawCategory,
    result,
    setResult,
    batchResults,
    setBatchResults,
    setAppMode,
  } = useAppStore();

  const {
    elapsedMs,
    batchProgress,
    handleFiles,
    handleSelectKeyframe,
    handleBatchSelect,
    handleDetect,
    handleReDetect,
    cancel,
    failedFiles,
    retryFailed,
    loading,
    isRedetecting,
  } = useDetectionProcess();

  const queryClient = useQueryClient();

  const { historyQuery, allItems, total, recentCategories, handleSelectHistory } = useDetectionHistory();

  const {
    handleDrawBox,
    handleDrawPolygon,
    handleDeleteBox,
    handleUpdateBox,
    handleChangeBoxClass,
    handleSaveBoxes,
    toggleBoxVisibility,
    displayResult,
  } = useDetectionAnnotation();

  const [selectedBoxId, setSelectedBoxId] = useState<string | null>(null);
  const [categoryBoxId, setCategoryBoxId] = useState<string | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);

  const selectedBox = useMemo(
    () => (selectedBoxId ? result?.boxes.find((box) => box.id === selectedBoxId) ?? null : null),
    [result, selectedBoxId],
  );
  const activeSelectedBoxId = selectedBox?.id ?? null;
  const categoryBox = useMemo(
    () => (categoryBoxId ? result?.boxes.find((box) => box.id === categoryBoxId) ?? null : null),
    [categoryBoxId, result],
  );

  const categoryChoices = useMemo(
    () => [...new Set((categories.length ? categories : recentCategories).filter(Boolean))],
    [categories, recentCategories],
  );

  const nudgeSelected = useCallback(
    (dx: number, dy: number) => {
      if (!result || !selectedBox) return false;
      const width = selectedBox.x2 - selectedBox.x1;
      const height = selectedBox.y2 - selectedBox.y1;
      const x1 = Math.min(
        Math.max(selectedBox.x1 + dx, 0),
        Math.max(0, result.imageWidth - width),
      );
      const y1 = Math.min(
        Math.max(selectedBox.y1 + dy, 0),
        Math.max(0, result.imageHeight - height),
      );
      const patch: BBoxPatch = {
        x1: Math.round(x1),
        y1: Math.round(y1),
        x2: Math.round(x1 + width),
        y2: Math.round(y1 + height),
      };
      if (selectedBox.maskPolygon && selectedBox.maskPolygon.length >= 3) {
        patch.maskPolygon = selectedBox.maskPolygon.map(([x, y]) => [
          Math.round(x + dx),
          Math.round(y + dy),
        ]);
      }
      handleUpdateBox(selectedBox.id, patch);
      return true;
    },
    [handleUpdateBox, result, selectedBox],
  );

  const navigateImage = useCallback(
    (delta: number) => {
      if (batchResults.length > 1 && result) {
        const index = batchResults.findIndex((item) => item.id === result.id);
        const target = index >= 0 ? batchResults[index + delta] : undefined;
        if (target) {
          handleBatchSelect(target, files[index + delta]);
          setSelectedBoxId(null);
          return;
        }
      }
      if (allItems.length > 1 && result) {
        const index = allItems.findIndex((item) => item.id === result.id);
        const target = index >= 0 ? allItems[index + delta] : undefined;
        if (target) {
          void handleSelectHistory(target);
          setSelectedBoxId(null);
        }
      }
    },
    [allItems, batchResults, files, handleBatchSelect, handleSelectHistory, result],
  );

  const handleDeleteSelected = useCallback(
    (boxId: string) => {
      if (activeSelectedBoxId === boxId) setSelectedBoxId(null);
      void handleDeleteBox(boxId);
    },
    [activeSelectedBoxId, handleDeleteBox],
  );

  const handleMarkEmpty = useCallback(async () => {
    if (!result) return;
    try {
      const updated = await markDetectionEmpty(result.id, true);
      setResult(updated);
      setBatchResults((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
      queryClient.invalidateQueries({ queryKey: ["detections"] });
      toast.success(t("detection.markEmptySuccess"));
    } catch (error) {
      toast.error(error instanceof Error ? error.message : t("detection.markEmptyFailed"));
    }
  }, [queryClient, result, setBatchResults, setResult, t]);

  const handleDeleteResult = useCallback(async () => {
    if (!result) return;
    const deletedId = result.id;
    const deletedFile = batchFileMap.get(deletedId);
    const index = batchResults.findIndex((item) => item.id === deletedId);
    const remaining = batchResults.filter((item) => item.id !== deletedId);
    const next =
      remaining.length > 0
        ? remaining[Math.min(index < 0 ? 0 : index, remaining.length - 1)]
        : null;
    try {
      await deleteDetection(deletedId);
      batchFileMap.delete(deletedId);
      if (deletedFile) setFiles(files.filter((file) => file !== deletedFile));
      setBatchResults(remaining);
      if (next) {
        setResult(next);
        const nextFile = batchFileMap.get(next.id);
        setPreviewUrl(
          nextFile
            ? getFileUrl(nextFile)
            : `${API_BASE}/detections/${next.id}/image`,
        );
      } else {
        setResult(null);
        setPreviewUrl(null);
      }
      queryClient.invalidateQueries({ queryKey: ["detections"] });
      toast.success(t("detection.deleteSuccess"));
    } catch (error) {
      toast.error(error instanceof Error ? error.message : t("detection.deleteFailed"));
    }
  }, [
    batchResults,
    files,
    queryClient,
    result,
    setBatchResults,
    setFiles,
    setPreviewUrl,
    setResult,
    t,
  ]);

  const hotkeys = useMemo<HotkeyDefinition[]>(
    () => [
      {
        id: "save",
        keys: "mod+s",
        group: t("hotkeys.groupSystem"),
        description: t("hotkeys.save"),
        handler: () => {
          if (result) void handleSaveBoxes();
        },
      },
      {
        id: "delete-box",
        keys: ["delete", "backspace"],
        group: t("hotkeys.groupAnnotation"),
        description: t("hotkeys.deleteBox"),
        enabled: Boolean(activeSelectedBoxId),
        handler: () => {
          if (!activeSelectedBoxId) return;
          void handleDeleteBox(activeSelectedBoxId);
          setSelectedBoxId(null);
        },
      },
      {
        id: "nudge",
        keys: [
          "arrowleft",
          "shift+arrowleft",
          "arrowright",
          "shift+arrowright",
          "arrowup",
          "shift+arrowup",
          "arrowdown",
          "shift+arrowdown",
        ],
        helpKeys: "arrows",
        group: t("hotkeys.groupAnnotation"),
        description: t("hotkeys.arrows"),
        allowRepeat: true,
        handler: (event) => {
          const step = ARROW_STEPS[event.key];
          if (!step) return;
          const multiplier = event.shiftKey ? 10 : 1;
          if (selectedBox) {
            nudgeSelected(step.x * multiplier, step.y * multiplier);
          } else {
            if (event.key === "ArrowLeft" || event.key === "ArrowUp") navigateImage(-1);
            else navigateImage(1);
          }
        },
      },
      {
        id: "select-category",
        keys: "1-9",
        group: t("hotkeys.groupAnnotation"),
        description: t("hotkeys.selectCategory"),
        handler: (event) => {
          const category = categoryChoices[Number(event.key) - 1];
          if (category) setDrawCategory(category);
        },
      },
      {
        id: "page-navigation",
        keys: ["pageup", "pagedown"],
        group: t("hotkeys.groupNavigation"),
        description: t("hotkeys.pageNavigation"),
        allowRepeat: true,
        handler: (event) => {
          navigateImage(event.key === "PageUp" ? -1 : 1);
        },
      },
      {
        id: "cancel-selection",
        keys: "escape",
        group: t("hotkeys.groupAnnotation"),
        description: t("hotkeys.cancelSelection"),
        handler: () => setSelectedBoxId(null),
      },
      {
        id: "toggle-help",
        keys: "?",
        group: t("hotkeys.groupSystem"),
        description: t("hotkeys.toggleHelp"),
        handler: () => setHelpOpen((open) => !open),
      },
    ],
    [
      categoryChoices,
      activeSelectedBoxId,
      handleDeleteBox,
      handleSaveBoxes,
      navigateImage,
      nudgeSelected,
      result,
      selectedBox,
      setDrawCategory,
      t,
    ],
  );

  const { helpItems } = useHotkeys(hotkeys, { enabled: !helpOpen });

  const canvasHelpItems = useMemo<HotkeyHelpItem[]>(
    () => [
      {
        id: "canvas-drag",
        keys: t("hotkeys.dragKey"),
        description: t("hotkeys.dragBox"),
        group: t("hotkeys.groupView"),
      },
      {
        id: "canvas-wheel",
        keys: t("hotkeys.wheelKey"),
        description: t("hotkeys.zoomWheel"),
        group: t("hotkeys.groupView"),
      },
      {
        id: "canvas-pan",
        keys: t("hotkeys.spaceDragKey"),
        description: t("hotkeys.panSpace"),
        group: t("hotkeys.groupView"),
      },
      {
        id: "canvas-compare",
        keys: "`",
        description: t("hotkeys.compareHold"),
        group: t("hotkeys.groupView"),
      },
    ],
    [t],
  );

  const allHelpItems = useMemo(
    () => [...helpItems, ...canvasHelpItems],
    [canvasHelpItems, helpItems],
  );

  useEffect(() => {
    if (validationOnly) setAppMode("validate");
  }, [validationOnly, setAppMode]);

  const sidebarProps = {
    recentCategories,
    handleFiles,
    handleDetect,
    handleSelectHistory,
    loading,
    batchProgress,
    batchResults,
    cancel,
    historyQuery: {
      hasNextPage: historyQuery.hasNextPage ?? false,
      isFetchingNextPage: historyQuery.isFetchingNextPage,
      fetchNextPage: () => historyQuery.fetchNextPage(),
    } as const,
    allItems,
    total,
    result,
    setResult,
    handleSelectKeyframe,
    failedCount: failedFiles.length,
    onRetry: retryFailed,
  };

  return (
    <div className="flex h-full min-h-0 flex-col lg:flex-row">
      <Sidebar {...sidebarProps} simple={simple} validationOnly={validationOnly} />

      <main className="min-h-0 flex-1 overflow-y-auto p-4 lg:p-6">
        <div className="flex min-h-full flex-col rounded-2xl border border-border bg-card p-4 shadow-sm">
        {validateVideoId && appMode === "validate" && (
          <VideoValidator
            key={validateRunKey}
            videoId={validateVideoId}
            jobId={
              validateModelSource === "trained" ? (selectedTrainedJobId ?? undefined) : undefined
            }
            modelFile={
              validateModelSource === "upload" ? (externalModelFile ?? undefined) : undefined
            }
            conf={validateConf}
            iou={validateIou}
          />
        )}

        {!validateVideoId && !displayResult && !previewUrl && (
          <div className="grid min-h-[60vh] flex-1 place-items-center rounded-xl border border-dashed border-border bg-card/60 p-8 text-center text-sm text-muted-foreground">
            {validationOnly ? t("home.placeholderValidation") : t("home.placeholderDefault")}
          </div>
        )}
        
        {previewUrl && !validateVideoId && (
          <ErrorBoundary>
            <DetectionResult
              result={displayResult}
              previewUrl={previewUrl}
              batchResults={batchResults}
              batchFiles={files}
              loading={loading}
              elapsedMs={elapsedMs}
              categories={categories}
              canvasMode={canvasMode}
              drawCategory={drawCategory}
              recentCategories={recentCategories}
              hiddenIndices={hiddenIndices}
              onToggleVisibility={toggleBoxVisibility}
              isValidation={appMode === "validate"}
              onCanvasModeChange={setCanvasMode}
              onDrawCategoryChange={setDrawCategory}
              onDeleteBox={handleDeleteSelected}
              onSelectBatch={handleBatchSelect}
              onSelectPending={(url) => {
                setPreviewUrl(url);
                setResult(null);
              }}
              onReDetect={handleReDetect}
              onSaveBoxes={handleSaveBoxes}
              onDrawBox={handleDrawBox}
              onDrawPolygon={handleDrawPolygon}
              onChangeBoxClass={setCategoryBoxId}
              selectedId={activeSelectedBoxId}
              onSelectBox={setSelectedBoxId}
              onUpdateBox={handleUpdateBox}
              onShowHotkeys={() => setHelpOpen(true)}
              onMarkEmpty={handleMarkEmpty}
              onDeleteResult={handleDeleteResult}
              isRedetecting={isRedetecting}
            />
          </ErrorBoundary>
        )}
        </div>
      </main>
      {categoryBox && (
        <CategoryChangeDialog
          open
          onOpenChange={(open) => {
            if (!open) setCategoryBoxId(null);
          }}
          box={categoryBox}
          categoryChoices={categoryChoices}
          onConfirm={async (className) => {
            const ok = await handleChangeBoxClass(categoryBox.id, className);
            if (ok) setCategoryBoxId(null);
            return ok;
          }}
        />
      )}
      <HotkeyHelpDialog open={helpOpen} onOpenChange={setHelpOpen} items={allHelpItems} />
    </div>
  );
}
