import { useQuery } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  ExternalLink,
  ListChecks,
  Loader2,
  RefreshCw,
  Square,
  Timer,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";
import { toast } from "sonner";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { useJobs } from "@/hooks/useJobs";
import { apiErrorMessage } from "@/lib/errors";
import { formatDuration } from "@/lib/toolsFormat";
import { artifactDownloadUrl, listArtifacts, retryJob } from "@/services/toolsApi";
import type { Artifact, Job, JobStatus } from "@/types/tools";

const RECENT_COMPLETION_MS = 30_000;
const ACTIVE_STATUSES = new Set<JobStatus>(["pending", "running"]);

function statusVariant(status: JobStatus): "info" | "success" | "destructive" | "warning" | "muted" {
  switch (status) {
    case "running":
      return "info";
    case "succeeded":
      return "success";
    case "failed":
      return "destructive";
    case "canceled":
      return "muted";
    default:
      return "warning";
  }
}

function statusRank(status: JobStatus): number {
  switch (status) {
    case "running":
      return 0;
    case "pending":
      return 1;
    case "failed":
      return 2;
    case "succeeded":
      return 3;
    default:
      return 4;
  }
}

function jobTimestamp(job: Job): number {
  const value = job.createdAt ? new Date(job.createdAt).getTime() : 0;
  return Number.isNaN(value) ? 0 : value;
}

function JobRow({
  job,
  artifacts,
  now,
  onCancel,
  onRetry,
}: {
  job: Job;
  artifacts: Artifact[];
  now: number;
  onCancel: (id: string) => Promise<Job>;
  onRetry: (job: Job) => Promise<Job>;
}) {
  const { t } = useTranslation();
  const [cancelling, setCancelling] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const active = ACTIVE_STATUSES.has(job.status);
  const started = job.startedAt ?? job.createdAt;
  const finished = active ? now : job.finishedAt ?? job.createdAt ?? null;
  const startedAt = started ? new Date(started).getTime() : now;
  const finishedAt = finished ? new Date(finished).getTime() : now;
  const elapsed = Math.max(0, (Number.isNaN(finishedAt) ? now : finishedAt) - (Number.isNaN(startedAt) ? now : startedAt)) / 1000;
  const progress = job.status === "succeeded" ? 100 : Math.max(0, Math.min(100, job.progress || 0));
  const indicator =
    job.status === "failed"
      ? "bg-destructive"
      : job.status === "succeeded"
        ? "bg-emerald-500"
        : job.status === "canceled"
          ? "bg-amber-500"
          : undefined;
  const stage = job.stage || job.message || t(`jobs.status.${job.status}`);

  const handleCancel = async () => {
    setCancelling(true);
    try {
      await onCancel(job.id);
      toast.success(t("jobs.cancelRequested"));
    } catch (error) {
      toast.error(apiErrorMessage(error, t("jobs.cancelFailed")));
    } finally {
      setCancelling(false);
    }
  };

  const handleRetry = async () => {
    setRetrying(true);
    try {
      await onRetry(job);
      toast.success(t("jobs.retryRequested"));
    } catch (error) {
      toast.error(apiErrorMessage(error, t("jobs.retryFailed")));
    } finally {
      setRetrying(false);
    }
  };

  return (
    <div
      className={
        job.status === "failed"
          ? "rounded-lg border border-destructive/40 bg-destructive/5 p-3"
          : "rounded-lg border border-border/80 bg-muted/15 p-3"
      }
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="truncate text-sm font-medium" title={job.title || job.kind}>
            {job.title || job.kind}
          </p>
          <p className="mt-0.5 truncate text-[11px] text-muted-foreground" title={stage}>
            {stage}
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-1">
          {job.cancelRequested && active ? (
            <Badge variant="warning">{t("jobs.cancelling")}</Badge>
          ) : (
            <Badge variant={statusVariant(job.status)}>{t(`jobs.status.${job.status}`)}</Badge>
          )}
        </div>
      </div>

      <div className="mt-2 space-y-1.5">
        <Progress className="h-1.5" value={progress} indicatorClassName={indicator} />
        <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
          <span className="flex items-center gap-1">
            <Timer className="size-3" />
            {formatDuration(elapsed)}
          </span>
          <span className="flex items-center gap-1">
            {job.total > 0 ? `${job.current} / ${job.total}` : t("jobs.progressValue", { value: Math.round(progress) })}
            {active && !job.cancelRequested ? (
              <Button
                variant="ghost"
                size="sm"
                className="ml-1 h-6 px-1.5 text-[11px] text-destructive"
                disabled={cancelling}
                onClick={() => void handleCancel()}
              >
                {cancelling ? <Loader2 className="animate-spin" /> : <Square />}
                {cancelling ? t("jobs.cancelling") : t("jobs.cancel")}
              </Button>
            ) : null}
          </span>
        </div>
      </div>

      {job.status === "failed" && job.error ? (
        <p className="mt-2 line-clamp-2 text-[11px] text-destructive" title={job.error}>
          {job.error}
        </p>
      ) : null}

      {job.status === "failed" && job.params != null ? (
        <div className="mt-2 flex justify-end">
          <Button
            variant="outline"
            size="sm"
            className="h-7 px-2 text-xs"
            disabled={retrying}
            onClick={() => void handleRetry()}
          >
            {retrying ? <Loader2 className="animate-spin" /> : <RefreshCw />}
            {retrying ? t("jobs.retrying") : t("jobs.retry")}
          </Button>
        </div>
      ) : null}

      {job.status === "succeeded" ? (
        <div className="mt-2 flex flex-wrap items-center gap-1 border-t border-border/60 pt-2">
          {artifacts.slice(0, 2).map((artifact) => (
            <Button key={artifact.id} variant="ghost" size="sm" className="h-7 px-2 text-xs" asChild>
              <a
                href={artifactDownloadUrl(artifact)}
                download={artifact.name}
                title={artifact.name}
              >
                <Download /> {artifact.format || t("jobs.download")}
              </a>
            </Button>
          ))}
          <Button variant="ghost" size="sm" className="ml-auto h-7 px-2 text-xs" asChild>
            <Link to="/tools">
              <ExternalLink /> {t("jobs.view")}
            </Link>
          </Button>
        </div>
      ) : null}
    </div>
  );
}

export function JobDock() {
  const { t } = useTranslation();
  const { jobs, connected, cancel, refresh } = useJobs();
  const [collapsed, setCollapsed] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const hasJobs = jobs.length > 0;

  useEffect(() => {
    if (!hasJobs) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [hasJobs]);

  const visibleJobs = useMemo(() => {
    return jobs
      .filter((job) => {
        if (ACTIVE_STATUSES.has(job.status)) return true;
        const finished = job.finishedAt ?? job.createdAt;
        if (!finished) return false;
        const timestamp = new Date(finished).getTime();
        return !Number.isNaN(timestamp) && now - timestamp <= RECENT_COMPLETION_MS;
      })
      .sort((left, right) => statusRank(left.status) - statusRank(right.status) || jobTimestamp(right) - jobTimestamp(left));
  }, [jobs, now]);

  const succeededSignature = visibleJobs
    .filter((job) => job.status === "succeeded")
    .map((job) => `${job.id}:${job.finishedAt ?? ""}`)
    .join("|");
  const artifactsQuery = useQuery({
    queryKey: ["artifacts", "job-dock", succeededSignature],
    queryFn: () => listArtifacts({ limit: 50 }),
    enabled: succeededSignature.length > 0,
    staleTime: 30_000,
  });
  const artifactsByJob = useMemo(() => {
    const grouped = new Map<string, Artifact[]>();
    (artifactsQuery.data?.items ?? []).forEach((artifact) => {
      if (!artifact.jobId) return;
      const list = grouped.get(artifact.jobId) ?? [];
      list.push(artifact);
      grouped.set(artifact.jobId, list);
    });
    return grouped;
  }, [artifactsQuery.data]);

  if (visibleJobs.length === 0) return null;

  const activeCount = visibleJobs.filter((job) => ACTIVE_STATUSES.has(job.status)).length;
  const failedCount = visibleJobs.filter((job) => job.status === "failed").length;
  const successCount = visibleJobs.filter((job) => job.status === "succeeded").length;

  const handleRetry = async (job: Job) => {
    const next = await retryJob(job.id);
    await refresh();
    return next;
  };

  return (
    <div className="fixed bottom-4 right-4 z-40 w-[min(420px,calc(100vw-2rem))]">
      <div className="overflow-hidden rounded-xl border border-border bg-popover/95 text-popover-foreground shadow-2xl backdrop-blur-xl">
        <div className="flex items-center gap-1 border-b border-border/70 px-2.5 py-2">
          <button
            type="button"
            className="flex min-w-0 flex-1 items-center gap-2 rounded-md px-1 py-0.5 text-left"
            onClick={() => setCollapsed((value) => !value)}
            aria-expanded={!collapsed}
          >
            <span
              className={
                failedCount > 0
                  ? "grid size-7 place-items-center rounded-md bg-destructive/10 text-destructive"
                  : activeCount > 0
                    ? "grid size-7 place-items-center rounded-md bg-sky-500/10 text-sky-600 dark:text-sky-300"
                    : "grid size-7 place-items-center rounded-md bg-emerald-500/10 text-emerald-600 dark:text-emerald-300"
              }
            >
              {failedCount > 0 ? (
                <AlertTriangle className="size-4" />
              ) : activeCount > 0 ? (
                <Loader2 className="size-4 animate-spin" />
              ) : successCount > 0 ? (
                <CheckCircle2 className="size-4" />
              ) : (
                <ListChecks className="size-4" />
              )}
            </span>
            <span className="truncate text-sm font-semibold">{t("jobs.title")}</span>
            {activeCount > 0 ? <Badge variant="info">{activeCount}</Badge> : null}
            {failedCount > 0 ? (
              <Badge variant="destructive">{t("jobs.failedCount", { count: failedCount })}</Badge>
            ) : null}
          </button>
          <span
            className={connected ? "size-1.5 rounded-full bg-emerald-500" : "size-1.5 rounded-full bg-amber-500"}
            title={connected ? t("jobs.connected") : t("jobs.disconnected")}
          />
          <Button
            variant="ghost"
            size="icon"
            className="size-7"
            onClick={() => setCollapsed((value) => !value)}
            aria-label={collapsed ? t("jobs.expand") : t("jobs.collapse")}
          >
            {collapsed ? <ChevronUp /> : <ChevronDown />}
          </Button>
        </div>

        {collapsed ? null : (
          <>
            <div className="max-h-[min(60vh,480px)] space-y-2 overflow-y-auto p-2">
              {visibleJobs.map((job) => (
                <JobRow
                  key={job.id}
                  job={job}
                  artifacts={artifactsByJob.get(job.id) ?? []}
                  now={now}
                  onCancel={cancel}
                  onRetry={handleRetry}
                />
              ))}
            </div>
            <div className="border-t border-border/60 px-3 py-1.5 text-[10px] text-muted-foreground">
              {t("jobs.retention")}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
