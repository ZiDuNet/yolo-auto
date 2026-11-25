import { useAppStore } from "@/store/useAppStore";
import type { YoloPrelabelConfig } from "@/types";

export interface BatchFailure {
  file: File;
  index: number;
  error: Error;
}

export function useBatchDetection() {
  const projectId = useAppStore((s) => s.currentProjectId);
  const [batchProgress, setBatchProgress] = useState({ current: 0, total: 0 });
  const batchRef = useRef(false);

  const runBatch = useCallback(
    async (
      files: File[],
      categories: string[],
      useSam2: boolean,
      sam2ScoreThreshold: number,
      useSam3: boolean,
      useVlm: boolean,
      modelProvider: string,
      extraState: string,
      extraInstructions: string,
      categoryInstructions: Record<string, string>,
      promptTemplate: string,
      sam3Text: string,
      useSam3Seg: boolean,
      sam3Threshold: number,
      sam3MaskThreshold: number,
      onEach: (result: Detection, file: File, index: number, elapsed: number) => void,
      signal?: AbortSignal,
      concurrency = 1,
      disableThinking = true,
      yoloConfig?: YoloPrelabelConfig,
      onError?: (file: File, index: number, error: Error) => void,
    ) => {
      const results: (Detection | undefined)[] = new Array(files.length);
      const failures: BatchFailure[] = [];
      setBatchProgress({ current: 0, total: files.length });
      batchRef.current = true;
      const t0 = performance.now();
      let completed = 0;
      let nextIndex = 0;
      const limit = Math.max(1, Math.min(concurrency || 1, 8, files.length));

      try {
        const worker = async () => {
          while (true) {
            if (!batchRef.current || signal?.aborted) return;
            const index = nextIndex++;
            if (index >= files.length) return;
            try {
              const data = await detectImage(
                files[index],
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
                disableThinking,
                yoloConfig,
              );
              if (!batchRef.current) return;
              results[index] = data;
              completed += 1;
              setBatchProgress({ current: completed, total: files.length });
              onEach(data, files[index], index, Math.round(performance.now() - t0));
            } catch (error) {
              if (
                !batchRef.current ||
                signal?.aborted ||
                (error instanceof DOMException && error.name === "AbortError")
              ) {
                return;
              }
              const normalized = error instanceof Error ? error : new Error(String(error));
              failures.push({ file: files[index], index, error: normalized });
              onError?.(files[index], index, normalized);
              completed += 1;
              setBatchProgress({ current: completed, total: files.length });
            }
          }
        };

        await Promise.all(Array.from({ length: limit }, () => worker()));
      } catch (e) {
        setBatchProgress({ current: 0, total: 0 });
        if (e instanceof DOMException && e.name === "AbortError") {
          return {
            results: results.filter((item): item is Detection => Boolean(item)),
            failures: failures.sort((a, b) => a.index - b.index),
            elapsed: Math.round(performance.now() - t0),
          };
        }
        throw e;
      }
      setBatchProgress({ current: 0, total: 0 });
      return {
        results: results.filter((item): item is Detection => Boolean(item)),
        failures: failures.sort((a, b) => a.index - b.index),
        elapsed: Math.round(performance.now() - t0),
      };
    },
    [projectId],
  );

  const cancelBatch = useCallback(() => {
    batchRef.current = false;
    setBatchProgress({ current: 0, total: 0 });
  }, []);

  return { batchProgress, runBatch, cancelBatch, setBatchProgress };
}
