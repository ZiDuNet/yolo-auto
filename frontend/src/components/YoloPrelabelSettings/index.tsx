import { useMemo, useRef, useState } from "react";
import { Upload } from "lucide-react";
import { toast } from "sonner";

import { useAppStore } from "@/store/useAppStore";
import { fetchTrainingJobs, uploadYoloModel } from "@/services/api";
import type { TrainingJob } from "@/types";

export function YoloPrelabelSettings() {
  const { t } = useTranslation();
  const projectId = useAppStore((state) => state.currentProjectId);
  const modelSource = useAppStore((state) => state.yoloModelSource);
  const setModelSource = useAppStore((state) => state.setYoloModelSource);
  const jobId = useAppStore((state) => state.yoloJobId);
  const setJobId = useAppStore((state) => state.setYoloJobId);
  const token = useAppStore((state) => state.yoloToken);
  const setToken = useAppStore((state) => state.setYoloToken);
  const uploadedName = useAppStore((state) => state.yoloUploadedName);
  const setUploadedName = useAppStore((state) => state.setYoloUploadedName);
  const conf = useAppStore((state) => state.yoloConf);
  const setConf = useAppStore((state) => state.setYoloConf);
  const iou = useAppStore((state) => state.yoloIou);
  const setIou = useAppStore((state) => state.setYoloIou);
  const [uploading, setUploading] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const jobsQuery = useQuery({
    queryKey: ["yolo-prelabel-jobs", projectId],
    queryFn: () => fetchTrainingJobs(1, 100, projectId ?? undefined),
    staleTime: 5_000,
  });
  const completedJobs = useMemo<TrainingJob[]>(() => {
    return (jobsQuery.data?.items ?? [])
      .filter((job) => job.status === "completed" && Boolean(job.modelPath))
      .sort((a, b) => {
        const aTime = new Date(a.completedAt || a.createdAt).getTime();
        const bTime = new Date(b.completedAt || b.createdAt).getTime();
        return bTime - aTime;
      });
  }, [jobsQuery.data?.items]);

  const formatJobTime = (job: TrainingJob) => {
    const raw = job.completedAt || job.createdAt;
    if (!raw) return "";
    const date = new Date(raw);
    if (Number.isNaN(date.getTime())) return "";
    return date.toLocaleString(undefined, {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  };

  const jobLabel = (job: TrainingJob, latest: boolean) => {
    const name = job.name?.trim()
      ? `${job.name.trim()} (${job.modelVariant})`
      : job.modelVariant;
    const time = formatJobTime(job);
    const prefix = latest ? `${t("yoloPrelabel.latest")} · ` : "";
    return `${prefix}${name}${time ? ` · ${time}` : ""}`;
  };

  const selectedJob = completedJobs.find((job) => job.id === jobId) ?? null;

  useEffect(() => {
    if (modelSource !== "trained" || completedJobs.length === 0) return;
    if (!jobId || !completedJobs.some((job) => job.id === jobId)) {
      setJobId(completedJobs[0].id);
    }
  }, [completedJobs, jobId, modelSource, setJobId]);

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pt")) {
      toast.error(t("yoloPrelabel.ptOnly"));
      return;
    }
    setUploading(true);
    try {
      const uploaded = await uploadYoloModel(file);
      setToken(uploaded.token);
      setUploadedName(uploaded.fileName);
      setModelSource("upload");
      toast.success(t("yoloPrelabel.uploadSuccess"));
    } catch (error) {
      const message = error instanceof Error ? error.message : t("yoloPrelabel.uploadFailed");
      toast.error(message);
      setToken(null);
      setUploadedName(null);
    } finally {
      setUploading(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  };

  return (
    <div className="space-y-2 rounded-lg border border-border/70 bg-card p-2.5 text-xs">
      <div className="flex items-center justify-between">
        <span className="font-semibold text-foreground">{t("yoloPrelabel.title")}</span>
        <span
          className="max-w-[210px] truncate text-[10px] text-muted-foreground"
          title={
            modelSource === "upload" && token
              ? uploadedName || t("yoloPrelabel.uploaded")
              : selectedJob
                ? jobLabel(selectedJob, completedJobs[0]?.id === selectedJob.id)
                : t("yoloPrelabel.notSelected")
          }
        >
          {modelSource === "upload" && token
            ? uploadedName || t("yoloPrelabel.uploaded")
            : selectedJob
              ? jobLabel(selectedJob, completedJobs[0]?.id === selectedJob.id)
              : t("yoloPrelabel.notSelected")}
        </span>
      </div>

      <div className="flex rounded-md bg-muted p-0.5">
        {(["trained", "upload"] as const).map((source) => (
          <button
            key={source}
            type="button"
            onClick={() => setModelSource(source)}
            className={`flex-1 rounded px-2 py-1 text-[11px] font-medium transition-colors ${
              modelSource === source
                ? "bg-background text-primary shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            }`}
          >
            {source === "trained"
              ? t("yoloPrelabel.trained")
              : t("yoloPrelabel.upload")}
          </button>
        ))}
      </div>

      {modelSource === "trained" ? (
        completedJobs.length > 0 ? (
          <select
            value={jobId ?? ""}
            onChange={(event) => setJobId(event.target.value || null)}
            className="h-8 w-full rounded-md border border-input bg-background px-2 text-xs"
          >
            {completedJobs.map((job, index) => (
              <option key={job.id} value={job.id}>
                {jobLabel(job, index === 0)}
              </option>
            ))}
          </select>
        ) : (
          <p className="rounded-md bg-muted/60 px-2 py-1.5 text-[11px] text-muted-foreground">
            {t("yoloPrelabel.noTrainedModels")}
          </p>
        )
      ) : (
        <>
          <input
            ref={inputRef}
            type="file"
            accept=".pt"
            className="hidden"
            onChange={(event) => void handleUpload(event.target.files?.[0])}
          />
          <button
            type="button"
            disabled={uploading}
            onClick={() => inputRef.current?.click()}
            className="flex h-8 w-full items-center justify-center gap-1.5 rounded-md border border-dashed border-border bg-muted/40 px-2 text-[11px] text-muted-foreground hover:border-primary/50 hover:text-foreground disabled:opacity-50"
          >
            <Upload className="size-3" />
            {uploading
              ? t("yoloPrelabel.uploading")
              : token
                ? t("yoloPrelabel.replacePt")
                : t("yoloPrelabel.choosePt")}
          </button>
        </>
      )}

      <div className="flex items-center gap-2 text-[11px] text-muted-foreground">
        <span className="w-12 flex-shrink-0">{`Conf ≥ ${conf.toFixed(2)}`}</span>
        <input
          type="range"
          min="0"
          max="1"
          step="0.05"
          value={conf}
          onChange={(event) => setConf(parseFloat(event.target.value))}
          className="h-1 flex-1 cursor-pointer accent-primary-600"
        />
      </div>
      <div className="flex items-center gap-2 text-[11px] text-muted-foreground">
        <span className="w-12 flex-shrink-0">{`IoU ${iou.toFixed(2)}`}</span>
        <input
          type="range"
          min="0"
          max="1"
          step="0.05"
          value={iou}
          onChange={(event) => setIou(parseFloat(event.target.value))}
          className="h-1 flex-1 cursor-pointer accent-primary-600"
        />
      </div>
      <p className="text-[10px] leading-relaxed text-muted-foreground/80">
        {t("yoloPrelabel.categoryHint")}
      </p>
    </div>
  );
}
