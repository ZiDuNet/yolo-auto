import { useAppStore } from "@/store/useAppStore";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import type { ImportProgress } from "@/services/api";

const FORMATS = [
  { value: "auto", label: "自动识别 (Auto)" },
  { value: "yolo", label: "YOLO" },
  { value: "yolo-seg", label: "YOLO Segmentation" },
  { value: "yolo-obb", label: "YOLO OBB" },
  { value: "yolo-pose", label: "YOLO Pose" },
  { value: "coco", label: "COCO JSON" },
  { value: "voc", label: "Pascal VOC" },
  { value: "createml", label: "CreateML JSON" },
  { value: "labelme", label: "LabelMe JSON" },
];

type UploadStatus = "idle" | "uploading" | "assembling" | "importing" | "completed" | "failed";

interface Props {
  open: boolean;
  onClose: () => void;
  defaultProjectId?: string;
}

const MAX_FILE_SIZE = 10 * 1024 * 1024 * 1024; // 10GB

export function DatasetImportModal({ open, onClose, defaultProjectId }: Props) {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const projectId = useAppStore((s) => s.currentProjectId);
  const setCurrentProjectId = useAppStore((s) => s.setCurrentProjectId);
  const projects = useQuery({ queryKey: ["projects"], queryFn: listProjects, enabled: open });
  const [fmt, setFmt] = useState("auto");
  const [targetOverride, setTargetOverride] = useState<string | null>(null);
  const target =
    targetOverride ?? defaultProjectId ?? projectId ?? projects.data?.[0]?.id ?? "";
  const [newProjectName, setNewProjectName] = useState("");
  const [markReviewed, setMarkReviewed] = useState(true);
  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [status, setStatus] = useState<UploadStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [chunkProgress, setChunkProgress] = useState({ current: 0, total: 0 });
  const [uploadId, setUploadId] = useState<string | null>(null);
  const [importProgress, setImportProgress] = useState({ total: 0, completed: 0 });
  const [result, setResult] = useState<ImportProgress | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const workerRef = useRef<Worker | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // ── Cleanup ──────────────────────────────────────
  const reset = useCallback(() => {
    workerRef.current?.terminate();
    workerRef.current = null;
    if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null; }
    setFile(null);
    setStatus("idle");
    setError(null);
    setChunkProgress({ current: 0, total: 0 });
    setUploadId(null);
    setImportProgress({ total: 0, completed: 0 });
    setResult(null);
    setTargetOverride(null);
  }, []);

  useEffect(() => () => {
    workerRef.current?.terminate();
    if (pollRef.current) clearInterval(pollRef.current);
  }, []);

  // ── File selection ───────────────────────────────
  const handleFile = useCallback((f: File | null) => {
    setError(null);
    if (f && !f.name.endsWith(".zip")) {
      setError(t("datasetImport.invalidZip"));
      return;
    }
    if (f && f.size > MAX_FILE_SIZE) {
      setError(t("datasetImport.fileTooLarge"));
      return;
    }
    setFile(f);
    if (f) {
      setNewProjectName((current) => current || f.name.replace(/\.zip$/i, ""));
    }
    setStatus("idle");
    setChunkProgress({ current: 0, total: 0 });
    setUploadId(null);
  }, [t]);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    handleFile(e.dataTransfer.files[0] ?? null);
  }, [handleFile]);

  // ── Worker upload ────────────────────────────────
  const pollImport = useCallback((importId: string) => {
    pollRef.current = setInterval(async () => {
      try {
        const p = await fetchImportProgress(importId);
        setImportProgress({ total: p.total, completed: p.completed });
        if (p.status === "completed") {
          setStatus("completed");
          setResult(p);
          if (pollRef.current) clearInterval(pollRef.current);
          qc.invalidateQueries({ queryKey: ["detections"] });
          qc.invalidateQueries({ queryKey: ["project-detections"] });
          qc.invalidateQueries({ queryKey: ["projects"] });
          if (p.projectId) setCurrentProjectId(p.projectId);
          toast.success(t("datasetImport.importSuccess", { count: p.total }));
        } else if (p.status === "cancelled") {
          setStatus("idle");
          setError(t("datasetImport.importCancelled"));
          if (pollRef.current) clearInterval(pollRef.current);
          qc.invalidateQueries({ queryKey: ["project-detections"] });
          qc.invalidateQueries({ queryKey: ["projects"] });
        } else if (p.status === "failed") {
          setStatus("failed");
          setError(p.error || t("datasetImport.importFailed"));
          if (pollRef.current) clearInterval(pollRef.current);
        }
      } catch { /* polling error */ }
    }, 500);
  }, [qc, setCurrentProjectId, t]);


  const startUpload = useCallback(() => {
    if (!file) return;
    setStatus("uploading");
    setError(null);

    const worker = new Worker(
      new URL("@/workers/uploadChunks.ts", import.meta.url),
      { type: "module" },
    );
    workerRef.current = worker;

    worker.onmessage = (e: MessageEvent) => {
      const msg = e.data;
      switch (msg.type) {
        case "init":
          setUploadId(msg.uploadId);
          break;
        case "progress":
          setChunkProgress({ current: msg.chunk + 1, total: msg.totalChunks });
          break;
        case "complete":
          setUploadId(msg.uploadId);
          setStatus("assembling");
          // Signal backend to assemble and import
          importChunkComplete(msg.uploadId).then((started) => {
            setUploadId(started.importId);
            setStatus("importing");
            pollImport(started.importId);
          }).catch((err) => {
            setStatus("failed");
            setError(err instanceof Error ? err.message : t("datasetImport.importFailed"));
          });
          break;
        case "error":
          setStatus("failed");
          setError(msg.message);
          break;
        case "cancelled":
          setStatus("idle");
          break;
      }
    };

    worker.onerror = () => {
      setStatus("failed");
      setError(t("datasetImport.importFailed"));
    };

    const isNewProject = target === "__new__";
    worker.postMessage({
      type: "upload",
      file,
      format: fmt,
      projectId: isNewProject ? undefined : target,
      newProjectName: isNewProject ? newProjectName.trim() : undefined,
      markReviewed,
    });
  }, [file, fmt, t, pollImport, target, newProjectName, markReviewed]);


  const handleCancel = useCallback(async () => {
    workerRef.current?.postMessage({ type: "cancel" });
    if (uploadId) {
      try {
        if (status === "uploading" || status === "assembling") {
          await importChunkCancel(uploadId);
        } else {
          await cancelImport(uploadId);
        }
      } catch { /* ignore */ }
    }
    reset();
  }, [uploadId, status, reset]);

  const handleClose = useCallback(() => {
    if (status === "uploading" || status === "importing") return;
    reset();
    onClose();
  }, [status, onClose, reset]);

  // ── Render helpers ───────────────────────────────
  const showProgress = status === "uploading" || status === "assembling" || status === "importing";
  const isBusy = status === "uploading" || status === "assembling" || status === "importing";

  const progressLabel = () => {
    if (status === "uploading") return t("datasetImport.uploading");
    if (status === "assembling") return t("datasetImport.assembling");
    if (status === "importing") return t("datasetImport.importing");
    return "";
  };

  const progressPercent = () => {
    if (status === "uploading" && chunkProgress.total > 0) {
      return (chunkProgress.current / chunkProgress.total) * 100;
    }
    if ((status === "assembling" || status === "importing") && importProgress.total > 0) {
      return (importProgress.completed / importProgress.total) * 100;
    }
    return 0;
  };

  return (
    <Dialog open={open} onOpenChange={(next) => { if (!next) handleClose(); }}>
      <DialogContent className="max-w-xl">
        <DialogHeader><DialogTitle>{t("datasetImport.title")}</DialogTitle></DialogHeader>
        <div className="space-y-4">
        {/* Format selector */}
        <div>
          <label className="text-xs text-gray-500 mb-1 block">{t("datasetImport.format")}</label>
          <Select value={fmt} onChange={(event) => setFmt(event.target.value)} className="w-full" disabled={isBusy}>
            {FORMATS.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
          </Select>
          <p className="mt-1 text-[11px] leading-relaxed text-gray-400">
            {t("datasetImport.formatHint")}
          </p>
        </div>

        {/* Destination */}
        <div className="grid gap-3 sm:grid-cols-2">
          <div>
            <label className="text-xs text-gray-500 mb-1 block">{t("datasetImport.target")}</label>
            <Select
              value={target}
              onChange={(event) => setTargetOverride(event.target.value)}
              className="w-full"
              disabled={isBusy}
            >
              <option value="" disabled>{t("datasetImport.selectProject")}</option>
              {projects.data?.map((project) => (
                <option key={project.id} value={project.id}>{project.name}</option>
              ))}
              <option value="__new__">{t("datasetImport.newProject")}</option>
            </Select>
          </div>
          {target === "__new__" && (
            <div>
              <label className="text-xs text-gray-500 mb-1 block">
                {t("datasetImport.projectName")}
              </label>
              <Input
                value={newProjectName}
                onChange={(event) => setNewProjectName(event.target.value)}
                placeholder={t("datasetImport.projectNamePlaceholder")}
                disabled={isBusy}
              />
            </div>
          )}
        </div>

        <label className="flex items-start gap-2 rounded-lg border border-gray-200 bg-gray-50 px-3 py-2 text-xs text-gray-600">
          <Checkbox
            checked={markReviewed}
            onCheckedChange={(checked) => setMarkReviewed(checked === true)}
            disabled={isBusy}
            className="mt-0.5"
          />
          <span>
            <span className="block font-medium">{t("datasetImport.markReviewed")}</span>
            <span className="block text-[11px] text-gray-400">
              {t("datasetImport.markReviewedHint")}
            </span>
          </span>
        </label>

        {/* Drop zone */}
        {!file ? (
          <div
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
            onClick={() => inputRef.current?.click()}
            className={`cursor-pointer rounded-lg border-2 border-dashed p-8 text-center transition-colors ${
              dragOver ? "border-primary-500 bg-primary-50" : "border-gray-300 hover:border-gray-400 bg-gray-50"
            }`}
          >
            <p className="text-sm text-gray-500">{t("datasetImport.dropZip")}</p>
            <p className="mt-1 text-xs text-gray-400">.zip (max 10GB, resume support)</p>
            <input ref={inputRef} type="file" accept=".zip" className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0] ?? null)} />
          </div>
        ) : (
          <div className="rounded-lg border border-gray-200 bg-gray-50 p-3 flex items-center justify-between">
            <div className="min-w-0">
              <p className="text-sm text-gray-700 truncate">{file.name}</p>
              <p className="text-xs text-gray-400">{(file.size / 1024 / 1024).toFixed(1)} MB</p>
            </div>
            {!isBusy && (
              <button type="button" onClick={() => setFile(null)}
                className="text-xs text-red-400 hover:text-red-600 ml-2 flex-shrink-0">
                {t("common.delete")}
              </button>
            )}
          </div>
        )}

        {/* Error */}
        {error && (
          <div className="rounded bg-red-50 border border-red-200 px-3 py-2 text-xs text-red-600">{error}</div>
        )}

        {/* Progress */}
        {showProgress && (
          <div className="space-y-1">
            <div className="flex justify-between text-xs text-gray-500">
              <span>{progressLabel()}</span>
              {chunkProgress.total > 0 && status === "uploading" && (
                <span>{chunkProgress.current} / {chunkProgress.total} chunks</span>
              )}
              {importProgress.total > 0 && (status === "importing" || status === "assembling") && (
                <span>{importProgress.completed} / {importProgress.total}</span>
              )}
            </div>
            <div className="h-2 rounded-full bg-gray-100 overflow-hidden">
              <div className="h-full rounded-full bg-primary-500 transition-all duration-300"
                style={{ width: `${progressPercent()}%` }} />
            </div>
          </div>
        )}

        {/* Completed */}
        {status === "completed" && (
          <div className="space-y-2 rounded border border-green-200 bg-green-50 px-3 py-2 text-xs text-green-700">
            <p className="font-medium">
              {t("datasetImport.importSuccess", { count: importProgress.total })}
            </p>
            <p>
              {t("datasetImport.importSummary", {
                images: importProgress.total,
                boxes: result?.boxCount ?? 0,
                empty: result?.emptyCount ?? 0,
                format: (result?.detectedFormat ?? fmt).toUpperCase(),
              })}
            </p>
            {result?.projectId && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => {
                  const destination = result.projectId;
                  handleClose();
                  window.location.assign(`/projects/${destination}?tab=datasets`);
                }}
              >
                {t("datasetImport.viewDataset")}
              </Button>
            )}
          </div>
        )}

        {/* Actions */}
        <div className="flex justify-end gap-2">
          {isBusy ? (
            <Button type="button" variant="outline" onClick={handleCancel}>{t("common.cancel")}</Button>
          ) : status === "completed" || status === "failed" ? (
            <Button type="button" onClick={handleClose}>{t("common.close")}</Button>
          ) : (
            <Button
              type="button"
              disabled={!file || !target || (target === "__new__" && !newProjectName.trim())}
              onClick={startUpload}
            >
              {t("datasetImport.import")}
            </Button>
          )}
        </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
