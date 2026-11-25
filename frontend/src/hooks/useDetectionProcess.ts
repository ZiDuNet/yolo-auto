import { useCallback, useEffect, useMemo, useRef } from "react";
import { toast } from "sonner";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { useAppStore } from "@/store/useAppStore";
import { batchFileMap, getFileUrl } from "@/lib/cache";
import { useDetectionTimer } from "./useDetectionTimer";
import { useBatchDetection } from "./useBatchDetection";
import { useYoloValidation } from "./useYoloValidation";
import { useDetectMutation } from "./useDetection";
import { optimisticModelLoading } from "./useModelEvents";
import { API_BASE, tokenCache, uploadCache } from "@/lib/constants";
import type { Detection } from "@/types";
import type { YoloPrelabelConfig } from "@/types";

interface FailedFile {
  file: File;
  error: Error;
}

interface BatchRunParams {
  categories: string[];
  useSam2: boolean;
  sam2ScoreThreshold: number;
  useSam3: boolean;
  useVlm: boolean;
  modelProvider: string;
  extraState: string;
  extraInstructions: string;
  categoryInstructions: Record<string, string>;
  promptTemplate: string;
  sam3Text: string;
  useSam3Seg: boolean;
  sam3Threshold: number;
  sam3MaskThreshold: number;
  concurrency: number;
  disableThinking: boolean;
  yoloConfig?: YoloPrelabelConfig;
}

export function useDetectionProcess() {
  const { t } = useTranslation();
  const {
    appMode,
    setAppMode,
    validateModelSource,
    selectedTrainedJobId,
    externalModelFile,
    useSam2,
    sam2ScoreThreshold,
    useSam3,
    useVlm,
    detectionModel,
    extraState,
    extraInstructions,
    categoryInstructions,
    promptTemplates,
    sam3Text,
    useSam3Seg,
    sam3Threshold,
    sam3MaskThreshold,
    annotationConcurrency,
    disableThinking,
    yoloModelSource,
    yoloJobId,
    yoloToken,
    yoloConf,
    yoloIou,
    files,
    setFiles,
    setPreviewUrl,
    categories,
    result,
    setResult,
    setBatchResults,
  } = useAppStore();

  const timer = useDetectionTimer();
  const queryClient = useQueryClient();
  const detectMut = useDetectMutation();
  const abortRef = useRef<AbortController | null>(null);
  const [failedFiles, setFailedFiles] = useState<FailedFile[]>([]);
  const failedFilesRef = useRef<FailedFile[]>([]);
  const failureOrderRef = useRef(new Map<File, number>());
  const lastBatchParamsRef = useRef<BatchRunParams | null>(null);
  const retryActionRef = useRef<() => void>(() => {});
  const promptFlavor = useSam3
    ? "sam3"
    : detectionModel === "locate_anything"
      ? "locate"
      : detectionModel === "modelscope"
        ? "modelscope"
        : detectionModel === "vlm"
          ? "vlm"
          : "jev";
  const promptTemplate = useSam3 ? "" : (promptTemplates[promptFlavor] ?? "");

  const { batchProgress, runBatch, cancelBatch, setBatchProgress } =
    useBatchDetection();
  const { validating, runValidation } = useYoloValidation();
  const yoloConfig = useMemo<YoloPrelabelConfig | undefined>(() => {
    if (detectionModel !== "yolo") return undefined;
    return {
      jobId: yoloModelSource === "trained" ? (yoloJobId ?? undefined) : undefined,
      token: yoloModelSource === "upload" ? (yoloToken ?? undefined) : undefined,
      conf: yoloConf,
      iou: yoloIou,
    };
  }, [detectionModel, yoloModelSource, yoloJobId, yoloToken, yoloConf, yoloIou]);

  const cancel = useCallback(() => {
    abortRef.current?.abort();
    cancelBatch();
  }, [cancelBatch]);

  // Create fresh AbortController for each operation
  const newAbortController = useCallback(() => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    return ctrl;
  }, []);

  const clearFailures = useCallback(() => {
    failedFilesRef.current = [];
    failureOrderRef.current.clear();
    setFailedFiles([]);
  }, []);

  const applyFailures = useCallback((failures: FailedFile[]) => {
    const next = failures.map(({ file, error }) => ({ file, error }));
    failedFilesRef.current = next;
    setFailedFiles(next);
  }, []);

  const recordFailure = useCallback((file: File, index: number, error: Error) => {
    failureOrderRef.current.set(file, index);
    const next = failedFilesRef.current.filter((item) => item.file !== file);
    next.push({ file, error });
    next.sort(
      (left, right) =>
        (failureOrderRef.current.get(left.file) ?? 0) -
        (failureOrderRef.current.get(right.file) ?? 0),
    );
    failedFilesRef.current = next;
    setFailedFiles(next);
  }, []);

  const handleBatchItem = useCallback(
    (data: Detection, file: File) => {
      batchFileMap.set(data.id, file);
      setBatchResults((prev) => {
        const exists = prev.some((item) => item.id === data.id);
        return exists ? prev : [...prev, data];
      });
      if (failedFilesRef.current.some((item) => item.file === file)) {
        const remaining = failedFilesRef.current.filter((item) => item.file !== file);
        failedFilesRef.current = remaining;
        setFailedFiles(remaining);
      }
      if (!useAppStore.getState().result) {
        setResult(data);
        setPreviewUrl(getFileUrl(file));
      }
    },
    [setBatchResults, setPreviewUrl, setResult],
  );

  const retryFailed = useCallback(async () => {
    const failed = failedFilesRef.current;
    const params = lastBatchParamsRef.current;
    if (failed.length === 0 || !params) return;
    const filesToRetry = failed.map((item) => item.file);
    const ctrl = newAbortController();
    timer.startTimer();
    try {
      const outcome = await runBatch(
        filesToRetry,
        params.categories,
        params.useSam2,
        params.sam2ScoreThreshold,
        params.useSam3,
        params.useVlm,
        params.modelProvider,
        params.extraState,
        params.extraInstructions,
        params.categoryInstructions,
        params.promptTemplate,
        params.sam3Text,
        params.useSam3Seg,
        params.sam3Threshold,
        params.sam3MaskThreshold,
        handleBatchItem,
        ctrl.signal,
        params.concurrency,
        params.disableThinking,
        params.yoloConfig,
        recordFailure,
      );
      if (ctrl.signal.aborted) return;
      applyFailures(outcome.failures);
      queryClient.invalidateQueries({ queryKey: ["detections"] });
      if (outcome.failures.length > 0) {
        toast.error(t("detection.batchPartialFailed", { count: outcome.failures.length }), {
          action: { label: t("common.retry"), onClick: () => retryActionRef.current() },
        });
      } else {
        toast.success(t("detection.retrySuccess", { count: filesToRetry.length }));
      }
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") return;
      const error = e instanceof Error ? e : new Error(String(e));
      applyFailures(filesToRetry.map((file) => ({ file, error })));
      toast.error(error.message || t("detection.detectFailed"));
    } finally {
      timer.stopTimer();
    }
  }, [
    applyFailures,
    handleBatchItem,
    newAbortController,
    queryClient,
    recordFailure,
    runBatch,
    t,
    timer,
  ]);

  useEffect(() => {
    retryActionRef.current = () => {
      void retryFailed();
    };
  }, [retryFailed]);

  // ── YOLO event listener ──────────────────────────
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent).detail;
      setAppMode("validate");
      useAppStore.setState({ validateModelSource: "trained", selectedTrainedJobId: detail.jobId });
    };
    window.addEventListener("yolo-validate", handler);
    return () => window.removeEventListener("yolo-validate", handler);
  }, [setAppMode]);

  const handleFiles = useCallback(
    (fs: File[]) => {
      setFiles(fs);
      setBatchResults([]);
      setResult(null);
      setPreviewUrl(fs.length === 1 ? getFileUrl(fs[0]) : null);
    },
    [setBatchResults, setFiles, setPreviewUrl, setResult],
  );

  const handleSelectKeyframe = useCallback(
    (fs: File[]) => {
      setFiles(fs);
      setPreviewUrl(fs.length === 1 ? getFileUrl(fs[0]) : null);
      setBatchResults([]);
      setResult(null);
    },
    [setBatchResults, setFiles, setPreviewUrl, setResult],
  );

  const handleBatchSelect = useCallback(
    (det: Detection, file?: File) => {
      setResult(det);
      if (file) setPreviewUrl(getFileUrl(file));
    },
    [setPreviewUrl, setResult],
  );

  const handleDetect = useCallback(async () => {
    if (files.length === 0) return;
    if (useSam2) optimisticModelLoading("sam2");
    if (useVlm) optimisticModelLoading("vlm");
    if (detectionModel === "locate_anything") optimisticModelLoading("vlm");
    else if (
      detectionModel !== "modelscope" &&
      detectionModel !== "yolo" &&
      !useSam3
    ) {
      optimisticModelLoading("jev");
    }
    timer.startTimer();
    batchFileMap.clear();
    clearFailures();
    const ctrl = newAbortController();
    // Clear old result, show first new image immediately
    setResult(null);
    setBatchResults([]);
    setPreviewUrl(getFileUrl(files[0]));

    try {
      if (appMode === "validate") {
        let token: string | undefined;
        if (validateModelSource === "upload") {
          if (!externalModelFile) {
            toast.error(t("home.modelUploadRequired"));
            return;
          }
          let cachedToken = tokenCache.get(externalModelFile);
          if (!cachedToken) {
            let promise = uploadCache.get(externalModelFile);
            if (!promise) {
              const form = new FormData();
              form.append("file", externalModelFile);
              promise = (async () => {
                const resp = await fetch(`${API_BASE}/train/upload-model`, {
                  method: "POST",
                  body: form,
                  signal: ctrl.signal,
                });
                const json = await resp.json();
                if (json.data?.token) {
                  tokenCache.set(externalModelFile, json.data.token);
                  return json.data.token;
                }
                throw new Error("No token returned");
              })();
              uploadCache.set(externalModelFile, promise);
            }
            try {
              cachedToken = await promise;
            } catch (e) {
              if (e instanceof DOMException && e.name === "AbortError") return;
              console.error("Upload model failed:", e);
              tokenCache.delete(externalModelFile);
              uploadCache.delete(externalModelFile);
              toast.error(t("home.uploadModelFailed"));
              return;
            }
          }
          token = cachedToken;
        } else if (!selectedTrainedJobId) {
          toast.error(t("home.modelSelectionRequired"));
          return;
        }

        const results: Detection[] = [];
        setBatchProgress({ current: 0, total: files.length });
        for (let i = 0; i < files.length; i++) {
          if (ctrl.signal.aborted) break;
          const data = await runValidation(files[i], selectedTrainedJobId || undefined, token, ctrl.signal);
          if (data) {
            results.push(data);
            setBatchResults([...results]);
            if (i === 0) {
              setResult(data);
              setPreviewUrl(getFileUrl(files[i]));
            }
          }
          setBatchProgress({ current: i + 1, total: files.length });
        }
        setBatchProgress({ current: 0, total: 0 });
        return;
      }

      if (categories.length === 0 && detectionModel !== "yolo") return;
      if (detectionModel === "yolo" && !yoloConfig?.jobId && !yoloConfig?.token) {
        toast.error(t("yoloPrelabel.modelRequired"));
        return;
      }
      const params: BatchRunParams = {
        categories,
        useSam2,
        sam2ScoreThreshold,
        useSam3,
        useVlm,
        modelProvider: detectionModel,
        extraState,
        extraInstructions,
        categoryInstructions,
        promptTemplate,
        sam3Text,
        useSam3Seg,
        sam3Threshold,
        sam3MaskThreshold,
        concurrency: annotationConcurrency,
        disableThinking,
        yoloConfig,
      };
      lastBatchParamsRef.current = params;
      const outcome = await runBatch(
        files,
        params.categories,
        params.useSam2,
        params.sam2ScoreThreshold,
        params.useSam3,
        params.useVlm,
        params.modelProvider,
        params.extraState,
        params.extraInstructions,
        params.categoryInstructions,
        params.promptTemplate,
        params.sam3Text,
        params.useSam3Seg,
        params.sam3Threshold,
        params.sam3MaskThreshold,
        handleBatchItem,
        ctrl.signal,
        params.concurrency,
        params.disableThinking,
        params.yoloConfig,
        recordFailure,
      );
      if (ctrl.signal.aborted) return;
      applyFailures(outcome.failures);
      queryClient.invalidateQueries({ queryKey: ["detections"] });
      if (outcome.failures.length > 0) {
        toast.error(t("detection.batchPartialFailed", { count: outcome.failures.length }), {
          action: { label: t("common.retry"), onClick: () => retryActionRef.current() },
        });
      }
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") return;
      toast.error(e instanceof Error ? e.message : t("detection.detectFailed"));
    } finally {
      timer.stopTimer();
    }
  }, [
    files,
    categories,
    appMode,
    useSam2,
    sam2ScoreThreshold,
    useSam3,
    useVlm,
    detectionModel,
    extraState,
    extraInstructions,
    categoryInstructions,
    promptTemplate,
    sam3Text,
    useSam3Seg,
    sam3Threshold,
    sam3MaskThreshold,
    annotationConcurrency,
    disableThinking,
    yoloConfig,
    validateModelSource,
    externalModelFile,
    selectedTrainedJobId,
    newAbortController,
    applyFailures,
    clearFailures,
    handleBatchItem,
    recordFailure,
    runValidation,
    runBatch,
    timer,
    queryClient,
    setBatchResults,
    setBatchProgress,
    setPreviewUrl,
    setResult,
    t,
  ]);

  const handleReDetect = useCallback(async () => {
    if (!result) return;
    const ctrl = newAbortController();
    timer.startTimer();
    try {
      let file: File;
      const cached = batchFileMap.get(result.id);
      if (cached) {
        file = cached;
      } else {
        const blob = await fetch(`${API_BASE}/detections/${result.id}/image`, { signal: ctrl.signal }).then((r) => r.blob());
        file = new File([blob], result.imageName, { type: blob.type });
      }
      const data = await detectMut.mutateAsync({
        file,
        categories,
        useSam2,
        sam2ScoreThreshold,
        useSam3,
        useVlm,
        modelProvider: detectionModel,
        extraState,
        extraInstructions,
        categoryInstructions,
        promptTemplate,
        sam3Text,
        useSam3Seg,
        sam3Threshold,
        sam3MaskThreshold,
        signal: ctrl.signal,
        yoloConfig,
      });
      if (data) batchFileMap.set(data.id, file);
      setResult(data);
      setBatchResults((prev) => prev.map((r) => (r.id === result.id ? data : r)));
    } catch (e) {
      console.error("Re-detect failed:", e);
      toast.error(t("home.redetectFailed") || "Re-detect failed");
    } finally {
      timer.stopTimer();
    }
  }, [
    result,
    categories,
    useSam2,
    sam2ScoreThreshold,
    useSam3,
    useVlm,
    detectionModel,
    extraState,
    extraInstructions,
    categoryInstructions,
    promptTemplate,
    sam3Text,
    useSam3Seg,
    sam3Threshold,
    sam3MaskThreshold,
    yoloConfig,
    newAbortController,
    detectMut,
    timer,
    setBatchResults,
    setResult,
    t,
  ]);

  const loading = detectMut.isPending || batchProgress.total > 0 || validating;

  return {
    elapsedMs: timer.elapsedMs,
    batchProgress,
    setBatchProgress,
    handleFiles,
    handleSelectKeyframe,
    handleBatchSelect,
    handleDetect,
    handleReDetect,
    cancel,
    failedFiles,
    retryFailed,
    loading,
    isRedetecting: detectMut.isPending,
  };
}
