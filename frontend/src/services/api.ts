import type { BBox, BBoxPatch, Project, YoloPrelabelConfig } from "@/types";
// ── Projects ─────────────────────────────────────

export async function getPromptDefaults(): Promise<Record<string, string>> {
  const { data } = await request.get<{ data: Record<string, string> }>(
    "/prompts/defaults",
  );
  return data.data;
}

export async function listProjects(): Promise<Project[]> {
  const { data } = await request.get<{ data: Project[] }>("/projects");
  return data.data;
}

export async function getProject(id: string): Promise<Project> {
  const { data } = await request.get<{ data: Project }>(`/projects/${id}`);
  return data.data;
}

export async function createProject(body: { name: string; description?: string; categories?: string[] }): Promise<Project> {
  const { data } = await request.post<{ data: Project }>("/projects", body);
  return data.data;
}

export async function updateProject(id: string, body: { name?: string; description?: string; categories?: string[] }): Promise<Project> {
  const { data } = await request.patch<{ data: Project }>(`/projects/${id}`, body);
  return data.data;
}

export async function deleteProject(id: string): Promise<void> {
  await request.post(`/projects/${id}/delete`);
}

export async function renameProjectCategory(
  projectId: string,
  fromName: string,
  toName: string,
): Promise<Project> {
  const { data } = await request.post<{ data: Project }>(
    `/projects/${projectId}/categories/rename`,
    { fromName, toName },
  );
  return data.data;
}

export async function mergeProjectCategories(
  projectId: string,
  fromNames: string[],
  toName: string,
): Promise<Project> {
  const { data } = await request.post<{ data: Project }>(
    `/projects/${projectId}/categories/merge`,
    { fromNames, toName },
  );
  return data.data;
}

// Using auto-imported centralized request helper

export async function detectImage(
  file: File,
  categories: string[],
  useSam2?: boolean,
  sam2ScoreThreshold?: number,
  useSam3?: boolean,
  useVlm?: boolean,
  modelProvider?: string,
  sam3Text?: string,
  useSam3Seg?: boolean,
  sam3Threshold?: number,
  sam3MaskThreshold?: number,
  extraState?: string,
  extraInstructions?: string,
  categoryInstructions?: Record<string, string>,
  promptTemplate?: string,
  signal?: AbortSignal,
  projectId?: string,
  disableThinking = true,
  yoloConfig?: YoloPrelabelConfig,
): Promise<DetectResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("categories", JSON.stringify(categories));
  if (projectId) form.append("project_id", projectId);
  if (extraState?.trim()) form.append("extra_state", extraState.trim());
  if (extraInstructions?.trim()) form.append("extra_instructions", extraInstructions.trim());
  if (promptTemplate?.trim()) form.append("prompt_template", promptTemplate.trim());
  const filteredCategoryInstructions = Object.fromEntries(
    Object.entries(categoryInstructions ?? {}).filter(([, value]) => value.trim()),
  );
  if (Object.keys(filteredCategoryInstructions).length > 0) {
    form.append("category_instructions", JSON.stringify(filteredCategoryInstructions));
  }
  if (useVlm) form.append("use_vlm", "true");
  if (modelProvider) form.append("model_provider", modelProvider);
  if (yoloConfig?.jobId) form.append("yolo_job_id", yoloConfig.jobId);
  if (yoloConfig?.token) form.append("yolo_token", yoloConfig.token);
  if (yoloConfig) {
    form.append("yolo_conf", String(yoloConfig.conf));
    form.append("yolo_iou", String(yoloConfig.iou));
  }
  if (!disableThinking) form.append("disable_thinking", "false");
  if (useSam3) {
    form.append("use_sam3", "true");
    if (sam3Text) form.append("sam3_text", sam3Text);
    if (useSam3Seg === false) form.append("use_sam3_seg", "false");
    if (sam3Threshold != null) form.append("sam3_threshold", String(sam3Threshold));
    if (sam3MaskThreshold != null) form.append("sam3_mask_threshold", String(sam3MaskThreshold));
  } else if (useSam2) {
    form.append("use_sam2", "true");
    if (sam2ScoreThreshold != null) form.append("sam2_score_threshold", String(sam2ScoreThreshold));
  }
  const { data } = await request.post<{ data: DetectResponse }>("/detect", form, {
    signal,
    timeout: DETECT_TIMEOUT,
  });
  return data.data;
}

export async function listDetections(
  page = 1,
  pageSize = 50,
  projectId?: string,
  reviewStatus?: string,
  empty?: "true" | "false",
): Promise<{ items: Detection[]; total: number }> {
  const params: Record<string, unknown> = { page, pageSize, projectId, reviewStatus };
  if (empty) params.empty = empty;
  const { data } = await request.get<ListResponse<Detection>>("/detections", {
    params,
  });
  return { items: data.data, total: data.total };
}

export async function getDetection(id: string): Promise<Detection> {
  const { data } = await request.get<{ data: Detection }>(`/detections/${id}`);
  return data.data;
}

export async function reviewDetection(id: string, status: string): Promise<Detection> {
  const { data } = await request.post<{ data: Detection }>(`/detections/${id}/review`, { status });
  return data.data;
}

export async function deleteDetection(id: string): Promise<void> {
  await request.post(`/detections/${id}/delete`);
}

export async function markDetectionEmpty(id: string, isEmpty = true): Promise<Detection> {
  const { data } = await request.post<{ data: Detection }>(`/detections/${id}/empty`, {
    isEmpty,
  });
  return data.data;
}

export async function deleteDetectionsBulk(
  ids: string[],
): Promise<{ deleted: number; missing: string[] }> {
  const { data } = await request.post<{
    data: { deleted: number; missing: string[] };
  }>("/detections/delete-bulk", { detectionIds: ids });
  return data.data;
}

export async function deleteBox(detectionId: string, boxId: string): Promise<void> {
  await request.post(`/detections/${detectionId}/boxes/${boxId}/delete`);
}

export async function updateBox(
  detectionId: string,
  boxId: string,
  box: BBoxPatch,
): Promise<void> {
  await request.put(`/detections/${detectionId}/boxes/${boxId}`, box);
}

export interface ReidMatch {
  index: number;
  name: string;
  score: number;
}

export async function reidSearch(
  jobId: string,
  query: File,
  gallery: File[],
  topK = 10,
): Promise<{ matches: ReidMatch[]; gallerySize: number; embeddingSize: number }> {
  const form = new FormData();
  form.append("query", query);
  gallery.forEach((file) => form.append("gallery", file));
  form.append("top_k", String(topK));
  const { data } = await request.post<{
    data: { matches: ReidMatch[]; gallerySize: number; embeddingSize: number };
  }>(`/train/jobs/${jobId}/reid-search`, form, {
    timeout: UPLOAD_TIMEOUT,
  });
  return data.data;
}

export async function addBox(
  detectionId: string,
  box: {
    className: string;
    x1?: number;
    y1?: number;
    x2?: number;
    y2?: number;
    maskPolygon?: number[][] | null;
    angle?: number | null;
    keypoints?: number[][] | null;
  },
): Promise<BBox> {
  const { data } = await request.post<{ data: BBox }>(`/detections/${detectionId}/boxes`, box);
  return data.data;
}

export async function redetectDetection(
  detectionId: string,
  params: {
    categories?: string[];
    useVlm?: boolean;
    modelProvider?: string;
    useSam2?: boolean;
    useSam3?: boolean;
    useSam3Seg?: boolean;
    sam2ScoreThreshold?: number;
    sam3Text?: string;
    sam3Threshold?: number;
    sam3MaskThreshold?: number;
    extraState?: string;
    extraInstructions?: string;
    categoryInstructions?: Record<string, string>;
  },
): Promise<Detection> {
  const { data } = await request.post<{ data: Detection }>(`/detections/${detectionId}/redetect`, params);
  return data.data;
}

export function exportSingleUrl(id: string): string {
  return `${API_BASE}/detections/${id}/export`;
}

export async function exportBatch(
  ids: string[],
  format = "yolo",
  options: { excludeEmpty?: boolean } = {},
): Promise<Blob> {
  const body: Record<string, unknown> = { detectionIds: ids, format };
  if (options.excludeEmpty !== undefined) body.excludeEmpty = options.excludeEmpty;
  const { data } = await request.post(
    "/detections/export-batch",
    body,
    { responseType: "blob" },
  );
  return data;
}

export async function exportAll(
  format = "yolo-seg",
  projectId?: string,
  options: { excludeEmpty?: boolean } = {},
): Promise<Blob> {
  const body: Record<string, unknown> = { format, projectId };
  if (options.excludeEmpty !== undefined) body.excludeEmpty = options.excludeEmpty;
  const { data } = await request.post(
    "/detections/export-all",
    body,
    { responseType: "blob" },
  );
  return data;
}

// ── Training ────────────────────────────────────

export type YoloSeries = Record<string, { label: string; variants: Record<string, string> }>;

export async function fetchYoloSeries(): Promise<YoloSeries> {
  const { data } = await request.get<{ data: YoloSeries }>("/train/variants");
  return data.data;
}

export async function startTraining(params: {
  projectId?: string;
  detectionIds: string[];
  modelVariant: string;
  epochs: number;
  imgsz: number;
  batch: number;
  trainRatio: number;
  valRatio: number;
  taskType: string;
  framework?: string;
}): Promise<TrainingJob> {
  const { data } = await request.post<{ data: TrainingJob }>("/train/jobs", params);
  return data.data;
}

export async function fetchTrainingJobs(
  page = 1,
  pageSize = 30,
  projectId?: string,
): Promise<{ items: TrainingJob[]; total: number }> {
  const { data } = await request.get<ListResponse<TrainingJob>>("/train/jobs", {
    params: { page, pageSize, projectId },
  });
  return { items: data.data ?? [], total: data.total };
}

export async function cancelTrainingJob(id: string): Promise<TrainingJob> {
  const { data } = await request.post<{ data: TrainingJob }>(`/train/jobs/${id}/cancel`);
  return data.data;
}

export async function renameTrainingJob(id: string, name: string): Promise<TrainingJob> {
  const { data } = await request.post<{ data: TrainingJob }>(`/train/jobs/${id}/rename`, { name });
  return data.data;
}

export async function deleteTrainingJob(id: string): Promise<void> {
  await request.post(`/train/jobs/${id}/delete`);
}

export async function uploadYoloModel(
  file: File,
): Promise<{ token: string; fileName: string }> {
  const form = new FormData();
  form.append("file", file);
  const { data } = await request.post<{
    data: { token: string; fileName: string };
  }>("/train/upload-model", form, { timeout: UPLOAD_TIMEOUT });
  return data.data;
}

// ── Utils ───────────────────────────────────────

export async function saveFilterSettings(
  detectionId: string,
  filterMode: string,
  filterNmsIou: number | null,
): Promise<void> {
  await request.put(`/detections/${detectionId}/filter-settings`, {
    filterMode,
    filterNmsIou,
  });
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// ── Video ───────────────────────────────────────

export async function uploadVideo(file: File, projectId?: string): Promise<VideoInfo> {
  const form = new FormData();
  form.append("file", file);
  if (projectId) form.append("project_id", projectId);
  const { data } = await request.post<{ data: VideoInfo }>("/videos/upload", form, {
    timeout: UPLOAD_TIMEOUT,
  });
  return data.data;
}

export async function listVideos(
  page = 1,
  pageSize = 30,
  projectId?: string,
): Promise<{ items: VideoInfo[]; total: number }> {
  const { data } = await request.get<ListResponse<VideoInfo>>("/videos", {
    params: { page, pageSize, projectId },
  });
  return { items: data.data, total: data.total };
}

export async function getVideo(id: string): Promise<VideoInfo> {
  const { data } = await request.get<{ data: VideoInfo }>(`/videos/${id}`);
  return data.data;
}

export async function extractKeyframes(
  videoId: string,
  params: {
    method: string;
    threshold?: number;
    intervalSeconds?: number;
    maxFrames?: number;
    ssimThreshold?: number;
  },
): Promise<VideoInfo> {
  const { data } = await request.post<{ data: VideoInfo }>(
    `/videos/${videoId}/extract-keyframes`,
    params,
  );
  return data.data;
}

export async function deleteVideo(id: string): Promise<void> {
  await request.post(`/videos/${id}/delete`);
}

export async function deleteAllVideos(projectId?: string): Promise<void> {
  await request.post("/videos/delete-bulk", null, { params: { projectId } });
}

export function keyframeImageUrl(videoId: string, keyframeId: string): string {
  return `${API_BASE}/videos/${videoId}/keyframes/${keyframeId}/image`;
}

export function downloadModelUrl(jobId: string): string {
  return `${API_BASE}/train/jobs/${jobId}/download`;
}

export function chartUrl(jobId: string): string {
  return `${API_BASE}/train/jobs/${jobId}/charts/results.png`;
}

export function downloadOnnxUrl(jobId: string): string {
  return `${API_BASE}/train/jobs/${jobId}/export-onnx`;
}

export function downloadDatasetUrl(jobId: string): string {
  return `${API_BASE}/train/jobs/${jobId}/dataset`;
}

// ── Runtime config ───────────────────────────────

export interface AppConfig {
  annotationOnly: boolean;
  trainingEnabled: boolean;
  validationEnabled: boolean;
  samEnabled: boolean;
  device: string;
  devicePreference: string;
  availableDevices: string[];
  gpuAvailable: boolean;
  rocm: boolean;
  gpuName: string;
  jevProvider: string;
  jevConfigured: boolean;
  jevModel: string;
  providerBaseUrl?: string;
}

export async function getAppConfig(): Promise<AppConfig> {
  const { data } = await request.get<AppConfig>("/config");
  return data;
}

export async function setInferenceDevice(device: string): Promise<AppConfig> {
  const { data } = await request.post<AppConfig>("/config/device", { device });
  return data;
}

// ── Model providers ─────────────────────────────

export type ProviderId =
  | "typesafe"
  | "openrouter"
  | "openai_compat"
  | "locate_anything"
  | "modelscope";
export type ProviderMode = "off" | "api" | "local";

export interface ProviderProfile {
  provider: ProviderId;
  label: string;
  baseUrl: string;
  model: string;
  hasApiKey: boolean;
  active: boolean;
  enabled: boolean;
  supportsLocal: boolean;
  supportsModelList: boolean;
  configured: boolean;
  mode: ProviderMode;
}

export interface ProviderState {
  activeProvider: ProviderId | "";
  activeLabel: string;
  configured: boolean;
  baseUrl: string;
  model: string;
  mode?: ProviderMode;
  profiles: ProviderProfile[];
}

export interface ProviderModel {
  id: string;
  ownedBy: string;
  inputModalities: string[];
  vision: boolean;
}

export async function getProviderSettings(): Promise<ProviderState> {
  const { data } = await request.get<{ data: ProviderState }>("/providers");
  return data.data;
}

export async function saveProviderSettings(body: {
  provider: ProviderId;
  mode: ProviderMode;
  baseUrl: string;
  apiKey?: string;
  model: string;
}): Promise<ProviderState> {
  const { data } = await request.put<{ data: ProviderState }>("/providers", body);
  return data.data;
}

export async function discoverProviderModels(
  provider: ProviderId,
  baseUrl: string,
  apiKey = "",
  mode?: ProviderMode,
): Promise<{ models: ProviderModel[]; endpoint: string; resolvedBaseUrl: string }> {
  const { data } = await request.post<{
    data: { models: ProviderModel[]; endpoint: string; resolvedBaseUrl: string };
  }>(
    "/providers/models",
    { provider, baseUrl, apiKey, mode },
    { timeout: 45_000 },
  );
  return data.data;
}

export async function testProviderConnection(body: {
  provider: ProviderId;
  mode?: ProviderMode;
  baseUrl: string;
  apiKey?: string;
  model: string;
}): Promise<{
  ok: boolean;
  modelCount: number;
  resolvedBaseUrl?: string;
  endpoint?: string;
  message: string;
  model?: string;
  reachable?: boolean;
  statusCode?: number;
  mode?: ProviderMode;
}> {
  const { data } = await request.post<{ data: {
    ok: boolean;
    modelCount: number;
    resolvedBaseUrl?: string;
    endpoint?: string;
    message: string;
    model?: string;
    reachable?: boolean;
    statusCode?: number;
    mode?: ProviderMode;
  } }>("/providers/test", body, { timeout: 45_000 });
  return data.data;
}

// ── Model ────────────────────────────────────────

export interface ModelStatus {
  loaded: boolean;
  state: "unloaded" | "downloading" | "loading" | "loaded" | "error";
  stage: string;
  progress: number;
  error: string;
}

export async function getModelStatus(): Promise<ModelStatus> {
  const { data } = await request.get<{ data: ModelStatus }>("/model/status");
  return data.data;
}

export async function unloadModel(): Promise<void> {
  await request.post("/model/unload");
}

export type ModelKind = "vlm" | "sam2" | "sam3";

export interface ModelDownloadStatus {
  state: string;
  stage: string;
  progress: number;
  error: string;
  source: string;
}

export async function downloadModel(kind: ModelKind): Promise<ModelDownloadStatus> {
  const { data } = await request.post<{ data: ModelDownloadStatus }>(
    `/model/${kind}/download`,
  );
  return data.data;
}

export async function getSam2Status(): Promise<ModelStatus> {
  const { data } = await request.get<{ data: ModelStatus }>("/model/sam2/status");
  return data.data;
}

export async function unloadSam2(): Promise<void> {
  await request.post("/model/sam2/unload");
}

export interface Sam3Status {
  loaded: boolean;
  status: string; // "starting" | "loading" | "loaded" | "unloaded"
}

export async function checkSam3Health(): Promise<Sam3Status> {
  try {
    const resp = await request.get("/model/sam3/status");
    const inner = resp.data?.data;
    return {
      loaded: inner?.loaded === true,
      status: inner?.status || "unloaded",
    };
  } catch {
    return { loaded: false, status: "unloaded" };
  }
}

export async function unloadSam3(): Promise<void> {
  await request.post("/model/sam3/unload");
}

// ── Dataset Import ────────────────────────────────

export interface ImportResult {
  importId: string;
  status: string;
}

export interface ImportProgress {
  total: number;
  completed: number;
  status: string;
  detectionIds?: string[];
  error?: string | null;
  projectId?: string;
  detectedFormat?: string;
  boxCount?: number;
  emptyCount?: number;
}

export interface ChunkInitResult {
  uploadId: string;
  totalChunks: number;
  uploadedChunks: number[];
}

export async function importChunkInit(
  fileName: string,
  totalSize: number,
  format: string,
  projectId?: string,
  newProjectName?: string,
  markReviewed?: boolean,
): Promise<ChunkInitResult> {
  const { data } = await request.post<{ data: ChunkInitResult }>(
    "/datasets/import/chunk/init",
    {
      fileName,
      totalSize,
      chunkSize: 5 * 1024 * 1024,
      format,
      projectId,
      newProjectName,
      markReviewed,
    },
  );
  return data.data;
}

export async function importChunkComplete(uploadId: string): Promise<ImportResult> {
  const { data } = await request.post<{ data: ImportResult }>(
    `/datasets/import/chunk/${uploadId}/complete`,
    null,
  );
  return data.data;
}

export async function importChunkCancel(uploadId: string): Promise<void> {
  await request.post(`/datasets/import/chunk/${uploadId}/cancel`);
}

export async function importDataset(
  file: File,
  format: string,
  projectId?: string,
): Promise<ImportResult> {
  const form = new FormData();
  form.append("file", file);
  form.append("format", format);
  if (projectId) form.append("project_id", projectId);
  const { data } = await request.post<{ data: ImportResult }>("/datasets/import", form, {
    timeout: UPLOAD_TIMEOUT,
  });
  return data.data;
}

export async function fetchImportProgress(importId: string): Promise<ImportProgress> {
  const { data } = await request.get<{ data: ImportProgress }>(
    `/datasets/import/${importId}/progress`,
  );
  return data.data;
}

export async function cancelImport(importId: string): Promise<void> {
  await request.post(`/datasets/import/${importId}/cancel`);
}
