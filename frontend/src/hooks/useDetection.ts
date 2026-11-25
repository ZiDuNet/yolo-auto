import { useAppStore } from "@/store/useAppStore";
import type { YoloPrelabelConfig } from "@/types";
export function useDetectionListInfiniteQuery() {
  const projectId = useAppStore((s) => s.currentProjectId);
  return useInfiniteQuery({
    queryKey: ["detections", projectId],
    queryFn: ({ pageParam }) => listDetections(pageParam, PAGE_SIZE_DETECTIONS, projectId ?? undefined),
    getNextPageParam: (lastPage, allPages) => {
      const totalFetched = allPages.reduce((sum, p) => sum + p.items.length, 0);
      return totalFetched < lastPage.total ? allPages.length + 1 : undefined;
    },
    initialPageParam: 1,
    staleTime: 30_000,
  });
}

const PAGE_SIZE_DETECTIONS = 10000;

export function useDetectMutation() {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const projectId = useAppStore((s) => s.currentProjectId);
  return useMutation({
    mutationFn: ({
      file,
      categories,
      useSam2,
      sam2ScoreThreshold,
      useSam3,
      useVlm,
      modelProvider,
      extraState,
      extraInstructions,
      categoryInstructions,
      promptTemplate,
      sam3Text,
      useSam3Seg,
      sam3Threshold,
      sam3MaskThreshold,
      signal,
      yoloConfig,
    }: {
      file: File;
      categories: string[];
      useSam2?: boolean;
      sam2ScoreThreshold?: number;
      useSam3?: boolean;
      useVlm?: boolean;
      modelProvider?: string;
      extraState?: string;
      extraInstructions?: string;
      categoryInstructions?: Record<string, string>;
      promptTemplate?: string;
      sam3Text?: string;
      useSam3Seg?: boolean;
      sam3Threshold?: number;
      sam3MaskThreshold?: number;
      signal?: AbortSignal;
      yoloConfig?: YoloPrelabelConfig;
    }) =>
      detectImage(
        file,
        categories,
        useSam2,
        sam2ScoreThreshold,
        useSam3,
        useVlm,
        modelProvider,
        sam3Text,
        useSam3Seg,
        sam3Threshold,
        sam3MaskThreshold,
        extraState,
        extraInstructions,
        categoryInstructions,
        promptTemplate,
        signal,
        projectId ?? undefined,
        true,
        yoloConfig,
      ),
    onMutate: ({ useSam2 }) => {
      qc.invalidateQueries({ queryKey: ["model-status"] });
      if (useSam2) qc.invalidateQueries({ queryKey: ["sam2-status"] });
    },
    onSuccess: (data, { useSam2 }) => {
      toast.success(t("detection.detectSuccess", { count: data.boxes.length }));
      qc.invalidateQueries({ queryKey: ["detections"] });
      qc.invalidateQueries({ queryKey: ["model-status"] });
      if (useSam2) qc.invalidateQueries({ queryKey: ["sam2-status"] });
    },
    onError: (err: Error) => toast.error(err.message || t("detection.detectFailed")),
  });
}

export function useDeleteDetectionMutation() {
  const { t } = useTranslation();
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => deleteDetection(id),
    onSuccess: () => {
      toast.success(t("historyList.deleteSuccess"));
      qc.invalidateQueries({ queryKey: ["detections"] });
    },
    onError: () => toast.error(t("historyList.deleteFailed")),
  });
}

export function useExportBatchMutation() {
  const { t } = useTranslation();
  return useMutation({
    mutationFn: (ids: string[]) => exportBatch(ids),
    onSuccess: (blob) => {
      downloadBlob(blob, "yolo_labels.zip");
      toast.success(t("detection.exportSuccess"));
    },
    onError: () => toast.error(t("detection.exportFailed")),
  });
}
