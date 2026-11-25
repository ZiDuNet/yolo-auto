import { useSyncExternalStore } from "react";

import { API_BASE } from "@/lib/constants";
import { cancelJob as cancelJobRequest, listJobs } from "@/services/toolsApi";
import type { Job } from "@/types/tools";

interface JobsSnapshot {
  jobs: Job[];
  loading: boolean;
  connected: boolean;
  error: string | null;
}

export interface UseJobsResult extends JobsSnapshot {
  refresh: () => Promise<void>;
  cancel: (id: string) => Promise<Job>;
}

const RECONNECT_MS = 3000;
const TERMINAL_STATUSES = new Set<Job["status"]>(["succeeded", "failed", "canceled"]);

let snapshot: JobsSnapshot = {
  jobs: [],
  loading: true,
  connected: false,
  error: null,
};
const subscribers = new Set<() => void>();
let eventSource: EventSource | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let loadPromise: Promise<void> | null = null;

function emit(next: JobsSnapshot) {
  snapshot = next;
  subscribers.forEach((subscriber) => subscriber());
}

function sortJobs(jobs: Job[]): Job[] {
  return jobs.sort((a, b) => {
    const left = a.createdAt ? new Date(a.createdAt).getTime() : 0;
    const right = b.createdAt ? new Date(b.createdAt).getTime() : 0;
    return right - left;
  });
}

function mergeJobs(incoming: Job[]) {
  const byId = new Map(snapshot.jobs.map((job) => [job.id, job]));
  incoming.forEach((job) => {
    if (!job?.id) return;
    const current = byId.get(job.id);
    if (current && TERMINAL_STATUSES.has(current.status) && !TERMINAL_STATUSES.has(job.status)) {
      return;
    }
    byId.set(job.id, job);
  });
  emit({ ...snapshot, jobs: sortJobs(Array.from(byId.values())) });
}

async function refreshJobs(): Promise<void> {
  if (loadPromise) return loadPromise;
  if (snapshot.jobs.length === 0) {
    emit({ ...snapshot, loading: true, error: null });
  }
  loadPromise = listJobs(30, 0)
    .then((result) => {
      mergeJobs(result.items);
      emit({ ...snapshot, loading: false, error: null });
    })
    .catch((error: unknown) => {
      emit({
        ...snapshot,
        loading: false,
        error: error instanceof Error ? error.message : "Failed to load jobs",
      });
    })
    .finally(() => {
      loadPromise = null;
    });
  return loadPromise;
}

function scheduleReconnect() {
  if (reconnectTimer || subscribers.size === 0) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connect();
  }, RECONNECT_MS);
}

function connect() {
  if (subscribers.size === 0 || eventSource || reconnectTimer) return;
  if (typeof EventSource === "undefined") return;

  void refreshJobs();
  try {
    eventSource = new EventSource(`${API_BASE}/jobs/events`);
  } catch {
    scheduleReconnect();
    return;
  }

  eventSource.onopen = () => {
    emit({ ...snapshot, connected: true });
  };
  eventSource.onmessage = (event) => {
    try {
      const job = JSON.parse(event.data) as Job;
      if (job?.id) {
        mergeJobs([job]);
        if (!snapshot.connected) emit({ ...snapshot, connected: true });
      }
    } catch {
      // Ignore malformed SSE payloads and keep the stream alive.
    }
  };
  eventSource.onerror = () => {
    eventSource?.close();
    eventSource = null;
    emit({ ...snapshot, connected: false });
    scheduleReconnect();
  };
}

function subscribe(subscriber: () => void): () => void {
  subscribers.add(subscriber);
  if (subscribers.size === 1) connect();
  return () => {
    subscribers.delete(subscriber);
    if (subscribers.size === 0) {
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      eventSource?.close();
      eventSource = null;
      emit({ ...snapshot, connected: false });
    }
  };
}

function getSnapshot(): JobsSnapshot {
  return snapshot;
}

async function cancelAndStore(id: string): Promise<Job> {
  const job = await cancelJobRequest(id);
  mergeJobs([job]);
  return job;
}

export function useJobs(): UseJobsResult {
  const state = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  return {
    ...state,
    refresh: refreshJobs,
    cancel: cancelAndStore,
  };
}
