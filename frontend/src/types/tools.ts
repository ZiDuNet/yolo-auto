export type ToolParamType =
  | "text"
  | "textarea"
  | "number"
  | "boolean"
  | "select"
  | "artifact";

export interface ToolParamOption {
  value: string;
  label?: string;
}

export interface ToolParam {
  name: string;
  label: string;
  type: ToolParamType | string;
  required?: boolean;
  default?: string | number | boolean | null;
  options?: Array<string | ToolParamOption> | null;
  accept?: string | null;
  help?: string | null;
  description?: string | null;
  placeholder?: string | null;
  min?: number | null;
  max?: number | null;
  step?: number | null;
}

export interface Tool {
  name: string;
  title: string;
  description: string;
  category: string;
  icon: string;
  params: ToolParam[];
}

export type JobStatus = "pending" | "running" | "succeeded" | "failed" | "canceled";

export interface Job {
  id: string;
  projectId?: string | null;
  kind: string;
  title: string;
  status: JobStatus;
  stage: string;
  progress: number;
  current: number;
  total: number;
  message: string;
  params?: Record<string, unknown> | null;
  result?: Record<string, unknown> | null;
  error?: string | null;
  cancelRequested: boolean;
  createdAt?: string | null;
  startedAt?: string | null;
  finishedAt?: string | null;
}

export interface Artifact {
  id: string;
  jobId?: string | null;
  projectId?: string | null;
  kind: string;
  name: string;
  format: string;
  sizeBytes: number;
  sha256: string;
  meta?: Record<string, unknown> | null;
  downloadUrl?: string;
  createdAt: string;
}

export type ToolParamValue = string | number | boolean | null | undefined;
export type ToolParams = Record<string, ToolParamValue>;

export interface JobList {
  items: Job[];
  total: number;
}

export interface ArtifactListResult {
  items: Artifact[];
  total: number;
}
