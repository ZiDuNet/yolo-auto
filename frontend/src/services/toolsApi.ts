import { API_BASE } from "@/lib/constants";
import { request, UPLOAD_TIMEOUT } from "@/services/request";
import type { Artifact, ArtifactListResult, Job, JobList, Tool, ToolParams } from "@/types/tools";

export async function listTools(): Promise<Tool[]> {
  const { data } = await request.get<{ data: Tool[] }>("/tools");
  return data.data ?? [];
}

export async function uploadToolFile(file: File, kind = "upload"): Promise<Artifact> {
  const form = new FormData();
  form.append("file", file);
  form.append("kind", kind);
  const { data } = await request.post<{ data: Artifact }>("/tools/upload", form, {
    timeout: UPLOAD_TIMEOUT,
  });
  return data.data;
}

export async function runTool(name: string, params: ToolParams): Promise<Job> {
  const { data } = await request.post<{ data: Job }>(`/tools/${name}/run`, { params });
  return data.data;
}

export async function listJobs(limit = 30, offset = 0): Promise<JobList> {
  const { data } = await request.get<{ data: Job[]; total?: number }>("/jobs", {
    params: { limit, offset },
  });
  return { items: data.data ?? [], total: data.total ?? 0 };
}

export async function cancelJob(id: string): Promise<Job> {
  const { data } = await request.post<{ data: Job }>(`/jobs/${id}/cancel`);
  return data.data;
}

export async function retryJob(id: string): Promise<Job> {
  const { data } = await request.post<{ data: Job }>(`/jobs/${id}/retry`);
  return data.data;
}

export async function listArtifacts(params: {
  kind?: string;
  jobId?: string;
  limit?: number;
  offset?: number;
} = {}): Promise<ArtifactListResult> {
  const { data } = await request.get<{ data: Artifact[]; total?: number }>("/artifacts", {
    params: {
      kind: params.kind || undefined,
      job_id: params.jobId || undefined,
      limit: params.limit ?? 20,
      offset: params.offset ?? 0,
    },
  });
  return { items: data.data ?? [], total: data.total ?? 0 };
}

export async function deleteArtifact(id: string): Promise<void> {
  await request.delete(`/artifacts/${id}`);
}

export function artifactDownloadUrl(artifactOrId: Artifact | string): string {
  if (typeof artifactOrId === "string") {
    return `${API_BASE}/artifacts/${artifactOrId}/download`;
  }
  return artifactOrId.downloadUrl || `${API_BASE}/artifacts/${artifactOrId.id}/download`;
}
