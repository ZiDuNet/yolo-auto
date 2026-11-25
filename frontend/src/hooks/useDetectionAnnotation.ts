import { useCallback, useEffect, useMemo, useRef } from "react";
import { toast } from "sonner";
import { useTranslation } from "react-i18next";
import { useAppStore } from "@/store/useAppStore";
import { addBox, deleteBox, saveFilterSettings, updateBox } from "@/services/api";
import { applyFilter } from "@/lib/filterBoxes";
import type { BBox, BBoxPatch } from "@/types";

type BoxPatch = BBoxPatch;

interface PendingUpdate {
  boxId: string;
  detectionId: string;
  patch: BoxPatch;
  timer: ReturnType<typeof setTimeout>;
}

export function useDetectionAnnotation() {
  const { t } = useTranslation();
  const { drawCategory, filterMode, nmsIou, setHiddenIndices, result, setResult, setBatchResults } = useAppStore();
  const pendingUpdatesRef = useRef(new Map<string, PendingUpdate>());

  useEffect(
    () => () => {
      for (const pending of pendingUpdatesRef.current.values()) clearTimeout(pending.timer);
      pendingUpdatesRef.current.clear();
    },
    [],
  );

  const flushPendingUpdates = useCallback(async () => {
    const pending = [...pendingUpdatesRef.current.values()];
    pendingUpdatesRef.current.clear();
    if (pending.length === 0) return true;
    for (const item of pending) clearTimeout(item.timer);
    const results = await Promise.allSettled(
      pending.map((item) => updateBox(item.detectionId, item.boxId, item.patch)),
    );
    return results.every((result) => result.status === "fulfilled");
  }, []);

  const handleDrawBox = useCallback(
    async (raw: { x1: number; y1: number; x2: number; y2: number }) => {
      if (!result || !drawCategory.trim()) {
        toast.error(t("home.drawCategoryRequired"));
        return;
      }
      const className = drawCategory.trim();
      try {
        const saved = await addBox(result.id, { ...raw, className });
        const newBox: BBox = {
          id: saved?.id ?? `manual-${Date.now()}`,
          className: saved?.className ?? className,
          ...raw,
          confidence: null,
          angle: saved?.angle ?? null,
          keypoints: saved?.keypoints ?? null,
        };
        const updated = { ...result, boxes: [...result.boxes, newBox] };
        setResult(updated);
        setBatchResults((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
      } catch (e) {
        console.error("Draw box failed:", e);
        toast.error(t("home.drawBoxFailed") || "Failed to save box");
      }
    },
    [result, drawCategory, setBatchResults, setResult, t],
  );

  const handleDrawPolygon = useCallback(
    async (raw: {
      points: number[][];
      x1: number;
      y1: number;
      x2: number;
      y2: number;
    }) => {
      if (!result || !drawCategory.trim()) {
        toast.error(t("home.drawCategoryRequired"));
        return;
      }
      if (raw.points.length < 3) return;
      const className = drawCategory.trim();
      try {
        const saved = await addBox(result.id, {
          className,
          x1: raw.x1,
          y1: raw.y1,
          x2: raw.x2,
          y2: raw.y2,
          maskPolygon: raw.points,
        });
        const newBox: BBox = {
          id: saved?.id ?? `manual-${Date.now()}`,
          className: saved?.className ?? className,
          x1: raw.x1,
          y1: raw.y1,
          x2: raw.x2,
          y2: raw.y2,
          confidence: null,
          maskPolygon: saved?.maskPolygon ?? raw.points,
          angle: saved?.angle ?? null,
          keypoints: saved?.keypoints ?? null,
        };
        const updated = { ...result, boxes: [...result.boxes, newBox] };
        setResult(updated);
        setBatchResults((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
      } catch (e) {
        console.error("Draw polygon failed:", e);
        toast.error(t("home.drawBoxFailed") || "Failed to save polygon");
      }
    },
    [result, drawCategory, setBatchResults, setResult, t],
  );

  const handleDeleteBox = useCallback(
    async (boxId: string) => {
      if (!result) return;
      const box = result.boxes.find((b) => b.id === boxId);
      if (!box) return;
      const pending = pendingUpdatesRef.current.get(boxId);
      if (pending) {
        clearTimeout(pending.timer);
        pendingUpdatesRef.current.delete(boxId);
      }
      try {
        await deleteBox(result.id, box.id);
        const updated = { ...result, boxes: result.boxes.filter((b) => b.id !== boxId) };
        setResult(updated);
        setBatchResults((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
      } catch (e) {
        console.error("Delete box failed:", e);
        toast.error(t("home.deleteBoxFailed") || "Failed to delete box");
      }
    },
    [result, setBatchResults, setResult, t],
  );

  const handleUpdateBox = useCallback(
    (boxId: string, patch: BoxPatch) => {
      const current = useAppStore.getState().result;
      if (!current) return;
      const updated = {
        ...current,
        boxes: current.boxes.map((box) => (box.id === boxId ? { ...box, ...patch } : box)),
      };
      setResult(updated);
      setBatchResults((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));

      const existing = pendingUpdatesRef.current.get(boxId);
      if (existing) clearTimeout(existing.timer);
      const detectionId = current.id;
      const timer = setTimeout(() => {
        pendingUpdatesRef.current.delete(boxId);
        void updateBox(detectionId, boxId, patch).catch((error) => {
          console.error("Update box failed:", error);
          toast.error(t("home.saveFailed"));
        });
      }, 250);
      pendingUpdatesRef.current.set(boxId, { boxId, detectionId, patch, timer });
    },
    [setBatchResults, setResult, t],
  );

  const handleChangeBoxClass = useCallback(
    async (boxId: string, className: string): Promise<boolean> => {
      const current = useAppStore.getState().result;
      if (!current) return false;
      const name = className.trim();
      if (!name) return false;
      try {
        await updateBox(current.id, boxId, { className: name });
        const updated = {
          ...current,
          boxes: current.boxes.map((box) =>
            box.id === boxId ? { ...box, className: name } : box,
          ),
        };
        setResult(updated);
        setBatchResults((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
        toast.success(t("detectionResult.changeCategorySuccess"));
        return true;
      } catch (error) {
        console.error("Change box category failed:", error);
        toast.error(t("detectionResult.changeCategoryFailed"));
        return false;
      }
    },
    [setBatchResults, setResult, t],
  );

  const handleSaveBoxes = useCallback(async () => {
    if (!result) return;

    try {
      const flushed = await flushPendingUpdates();
      await saveFilterSettings(result.id, filterMode, filterMode === "nms" ? nmsIou : null);
      if (flushed) toast.success(t("home.savedSuccessfully"));
      else toast.error(t("home.saveFailed"));
      setResult({
        ...result,
        filterMode: filterMode,
        filterNmsIou: filterMode === "nms" ? nmsIou : null,
      });
    } catch (e) {
      console.error("Save boxes failed:", e);
      toast.error(t("home.saveFailed"));
    }
  }, [result, filterMode, nmsIou, setResult, t, flushPendingUpdates]);

  const toggleBoxVisibility = useCallback(
    (id: string) => {
      setHiddenIndices((prev) => {
        const next = new Set(prev);
        if (next.has(id)) next.delete(id);
        else next.add(id);
        return next;
      });
    },
    [setHiddenIndices],
  );

  const displayResult = useMemo(
    () => (result ? { ...result, boxes: applyFilter(filterMode, result.boxes, nmsIou) } : null),
    [result, filterMode, nmsIou],
  );

  return {
    handleDrawBox,
    handleDrawPolygon,
    handleDeleteBox,
    handleUpdateBox,
    handleChangeBoxClass,
    handleSaveBoxes,
    toggleBoxVisibility,
    displayResult,
  };
}
