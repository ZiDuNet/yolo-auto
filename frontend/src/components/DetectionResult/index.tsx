import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { batchFileMap, getFileUrl } from "@/lib/cache";
import { API_BASE } from "@/lib/constants";

interface Props {
  result: Detection | null;
  previewUrl: string;
  batchResults: Detection[];
  batchFiles: File[];
  loading: boolean;
  elapsedMs: number;
  categories: string[];
  canvasMode: CanvasMode;
  drawCategory: string;
  recentCategories: string[];
  hiddenIndices: Set<string>;
  onToggleVisibility: (boxId: string) => void;
  onCanvasModeChange: (mode: CanvasMode) => void;
  onDrawCategoryChange: (cat: string) => void;
  onDeleteBox: (boxId: string) => void;
  onSelectBatch: (det: Detection, file?: File) => void;
  onSelectPending?: (url: string) => void;
  onReDetect: () => void;
  onSaveBoxes: () => void;
  onDrawBox: (box: { x1: number; y1: number; x2: number; y2: number }) => void;
  onDrawPolygon?: (box: {
    points: number[][];
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  }) => void;
  onChangeBoxClass?: (boxId: string) => void;
  selectedId?: string | null;
  onSelectBox?: (boxId: string | null) => void;
  onUpdateBox?: (boxId: string, patch: BBoxPatch) => void;
  onShowHotkeys?: () => void;
  isValidation?: boolean;
  isRedetecting?: boolean;
  onMarkEmpty?: () => void;
  onDeleteResult?: () => void;
}

const EMPTY_BOXES: never[] = [];

export function DetectionResult({
  result,
  previewUrl,
  batchResults,
  batchFiles,
  loading,
  elapsedMs,
  categories,
  canvasMode,
  drawCategory,
  recentCategories,
  hiddenIndices,
  onToggleVisibility,
  onCanvasModeChange,
  onDrawCategoryChange,
  onDeleteBox,
  onSelectBatch,
  onSelectPending,
  onReDetect,
  onSaveBoxes,
  onDrawBox,
  onDrawPolygon,
  onChangeBoxClass,
  selectedId = null,
  onSelectBox,
  onUpdateBox,
  onShowHotkeys,
  isValidation = false,
  isRedetecting = false,
  onMarkEmpty,
  onDeleteResult,
}: Props) {
  const { t } = useTranslation();

  const blobUrls = batchFiles.map((f) => getFileUrl(f));
  const showEmptyResult =
    result !== null &&
    !isValidation &&
    result.boxes.length === 0 &&
    !loading &&
    !isRedetecting;

  return (
    <div className="space-y-4">
      <div className="relative">
        {showEmptyResult && result && (
          <div className="mb-3 rounded-xl border border-amber-200 bg-amber-50 p-3 text-amber-900 shadow-sm">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-medium">
                    {t("detectionResult.emptyTitle")}
                  </span>
                  {result.isEmpty && (
                    <span className="rounded bg-gray-200/80 px-1.5 py-0.5 text-[11px] font-medium text-gray-600">
                      {t("detectionResult.emptyBadge")}
                    </span>
                  )}
                </div>
                <p className="mt-1 text-xs text-amber-700">
                  {t("detectionResult.emptyHint")}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={onReDetect}
                  className="rounded border border-amber-300 bg-white px-3 py-1 text-xs font-medium text-amber-800 transition-colors hover:bg-amber-100"
                >
                  {t("detectionResult.retryDetect")}
                </button>
                {!result.isEmpty && onMarkEmpty && (
                  <button
                    type="button"
                    onClick={onMarkEmpty}
                    className="rounded border border-gray-300 bg-white px-3 py-1 text-xs font-medium text-gray-700 transition-colors hover:bg-gray-100"
                  >
                    {t("detectionResult.markAsEmpty")}
                  </button>
                )}
                {onDeleteResult && (
                  <ConfirmAction
                    title={t("detectionResult.deleteImageConfirm")}
                    description={t("detectionResult.deleteImageHint")}
                    onConfirm={onDeleteResult}
                    confirmText={t("common.delete")}
                    cancelText={t("common.cancel")}
                  >
                    <button
                      type="button"
                      className="rounded border border-red-300 bg-white px-3 py-1 text-xs font-medium text-red-600 transition-colors hover:bg-red-50"
                    >
                      {t("detectionResult.deleteImage")}
                    </button>
                  </ConfirmAction>
                )}
              </div>
            </div>
          </div>
        )}
        <DetectionCanvas
          imageUrl={previewUrl}
          boxes={result?.boxes || EMPTY_BOXES}
          imgWidth={result?.imageWidth || 0}
          imgHeight={result?.imageHeight || 0}
          mode={canvasMode}
          hiddenIndices={hiddenIndices}
          onModeChange={onCanvasModeChange}
          onDrawBox={onDrawBox}
          onDrawPolygon={onDrawPolygon}
          onChangeBoxClass={onChangeBoxClass}
          selectedId={selectedId}
          onSelectBox={onSelectBox}
          onUpdateBox={onUpdateBox}
          onDeleteBox={onDeleteBox}
          onShowHelp={onShowHotkeys}
          poseKptCount={DEFAULT_POSE_KPT_COUNT}
        />
        {(canvasMode === "draw" || canvasMode === "polygon") && result && (
          <div className="mt-2 flex items-center gap-2">
            <input
              type="text"
              value={drawCategory}
              onChange={(e) => onDrawCategoryChange(e.target.value)}
              placeholder={t("detectionResult.drawCategoryPlaceholder")}
              className="rounded border border-gray-300 px-2 py-1 text-xs w-32"
            />
            {recentCategories.map((c) => (
              <button
                key={c}
                type="button"
                onClick={() => onDrawCategoryChange(c)}
                className={`rounded px-1.5 py-0.5 text-xs font-medium transition-colors ${
                  drawCategory === c
                    ? "bg-primary-500 text-white"
                    : "bg-gray-100 text-gray-500 hover:bg-gray-200"
                }`}
              >
                {c}
              </button>
            ))}
          </div>
        )}
        {loading && (!result || isRedetecting) && <LoadingOverlay elapsedMs={elapsedMs} />}
      </div>

      {selectedId && result && onUpdateBox && (
        <BoxGeometryEditor
          box={result.boxes.find((box) => box.id === selectedId) ?? null}
          onUpdate={(patch) => onUpdateBox(selectedId, patch)}
          onStartKeypoints={() => onCanvasModeChange("keypoint")}
        />
      )}

      <div className="flex items-center justify-between">
        <h2 className="text-sm font-medium text-gray-700">
          {result 
            ? t("detectionResult.resultCount", { count: result.boxes.length }) 
            : loading 
              ? t("common.detecting") 
              : ""}
          {result?.elapsedMs != null && result.elapsedMs > 0 && (
            <span className="ml-2 text-gray-400 font-normal">
              {t("detectionResult.timeElapsed")}{" "}
              {result.elapsedMs >= 1000
                ? `${(result.elapsedMs / 1000).toFixed(1)}s`
                : `${result.elapsedMs}ms`}
            </span>
          )}
          {result && batchResults.length > 1 && (
            <span className="ml-2 text-gray-400 font-normal">
              — {result.imageName} ({batchResults.indexOf(result) + 1}/{batchResults.length})
            </span>
          )}
        </h2>

        <div className="flex gap-2">
          {!isValidation && (
            <button
              type="button"
              disabled={!result || loading}
              onClick={onSaveBoxes}
              className="rounded border border-green-300 px-3 py-1 text-xs font-medium text-green-600 hover:bg-green-50 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {t("detectionResult.saveFilter")}
            </button>
          )}
          {!isValidation && categories.length > 0 && (
            <button
              type="button"
              disabled={!result || loading}
              onClick={onReDetect}
              className="rounded bg-orange-500 px-3 py-1 text-xs font-medium text-white hover:bg-orange-600 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loading ? t("common.detecting") : t("detectionResult.redetect")}
            </button>
          )}
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <button
                type="button"
                disabled={!result || loading}
                className="rounded-lg border border-primary/30 px-3 py-1 text-xs font-medium text-primary transition-colors hover:bg-primary/10 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {t("detectionResult.exportLabel")}
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              {[
                ["yolo", "YOLO (.txt)"],
                ["yolo-seg", "YOLO Segmentation"],
                ["yolo-obb", "YOLO OBB"],
                ["yolo-pose", "YOLO Pose"],
                ["coco", "COCO (.json)"],
                ["voc", "Pascal VOC (.xml)"],
                ["createml", "CreateML (.json)"],
              ].map(([key, label]) => (
                <DropdownMenuItem
                  key={key}
                  onClick={async () => {
                    if (!result) return;
                    if (key === "yolo") {
                      downloadYoloTxt(result.boxes, categories, result.imageWidth, result.imageHeight, result.imageName);
                    } else {
                      const labels: Record<string, string> = { coco: "COCO", "yolo-seg": "YOLO_Seg", "yolo-obb": "YOLO_OBB", "yolo-pose": "YOLO_Pose", voc: "VOC", createml: "CreateML" };
                      const blob = await exportBatch([result.id], key);
                      downloadBlob(blob, `${labels[key] ?? key}_dataset.zip`);
                    }
                  }}
                >
                  {label}
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
          {!isValidation && (
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <button
                  type="button"
                  disabled={!result || loading}
                  className="rounded-lg bg-primary px-3 py-1 text-xs font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {batchResults.length > 1
                    ? t("detectionResult.exportAllDataset", { count: batchResults.length })
                    : t("detectionResult.exportDataset")}
                </button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                {[
                  ["yolo", "YOLO (.txt)"],
                  ["yolo-seg", "YOLO Segmentation"],
                  ["yolo-obb", "YOLO OBB"],
                  ["yolo-pose", "YOLO Pose"],
                  ["coco", "COCO (.json)"],
                  ["voc", "Pascal VOC (.xml)"],
                  ["createml", "CreateML (.json)"],
                ].map(([key, label]) => (
                  <DropdownMenuItem
                    key={key}
                    onClick={async () => {
                      if (!result) return;
                      const ids = batchResults.length > 1 ? batchResults.map((r) => r.id) : [result.id];
                      const labels: Record<string, string> = { yolo: "YOLO", "yolo-seg": "YOLO_Seg", "yolo-obb": "YOLO_OBB", "yolo-pose": "YOLO_Pose", coco: "COCO", voc: "VOC", createml: "CreateML" };
                      const blob = await exportBatch(ids, key);
                      downloadBlob(blob, `${labels[key] ?? key}_dataset.zip`);
                    }}
                  >
                    {label}
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
          )}
        </div>
      </div>

      {batchResults.length > 1 && (
        <div className="rounded-xl border border-border bg-card p-2 shadow-sm">
          <div className="mb-1.5 flex items-center justify-between gap-3 text-[11px] text-muted-foreground">
            <span className="font-medium">{t("detectionResult.batchStrip")}</span>
            <span>
              {t("detectionResult.imagePosition", {
                current: Math.max(0, batchResults.findIndex((item) => item.id === result?.id)) + 1,
                total: batchResults.length,
              })}
            </span>
          </div>
          <div className="flex gap-2 overflow-x-auto pb-1">
            {batchResults.map((det) => {
              const file = batchFileMap.get(det.id);
              const thumb = file
                ? getFileUrl(file)
                : `${API_BASE}/detections/${det.id}/image`;
              const active = result?.id === det.id;
              return (
                <button
                  key={det.id}
                  type="button"
                  onClick={() => onSelectBatch(det, file)}
                  title={det.imageName}
                  className={`relative w-24 flex-shrink-0 rounded-lg border-2 p-1 text-left transition-colors ${
                    active
                      ? "border-primary bg-primary/5 ring-2 ring-primary/40"
                      : "border-transparent hover:border-border hover:bg-muted/50"
                  }`}
                >
                  <div className="relative">
                    <img
                      src={thumb}
                      alt={det.imageName}
                      className="h-14 w-full rounded object-cover"
                      loading="lazy"
                    />
                    <span
                      className={`absolute -right-1 -top-1 flex h-4 min-w-4 items-center justify-center rounded-full px-1 text-[10px] font-bold leading-none text-white ${
                        det.isEmpty ? "bg-gray-500" : "bg-primary-500"
                      }`}
                    >
                      {det.isEmpty ? t("detectionResult.emptyShort") : det.boxes.length}
                    </span>
                  </div>
                  <span className="mt-1 block truncate text-[10px] text-muted-foreground">
                    {det.imageName}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {batchFiles.length > 1 && batchResults.length < batchFiles.length && (
        <div className="flex gap-2 overflow-x-auto pb-2">
          {batchFiles.map((file, i) => {
            const res = batchResults[i];
            const done = !!res;
            const pending = !done && loading;
            const anyPendingSelected = blobUrls.some(
              (url, idx) => !batchResults[idx] && previewUrl === url,
            );
            const isActive = anyPendingSelected
              ? previewUrl === blobUrls[i]
              : done && result?.id === res.id;
            return (
              <button
                key={i}
                onClick={() => {
                  if (res) {
                    onSelectBatch(res, file);
                  } else {
                    onSelectPending?.(blobUrls[i]);
                  }
                }}
                disabled={false}
                className={`relative flex-shrink-0 rounded border-2 p-1 transition-colors ${
                  isActive
                    ? "border-primary-500"
                    : done
                      ? "border-transparent hover:border-gray-200"
                      : "border-gray-200 opacity-40"
                }`}
              >
                <img
                  src={blobUrls[i]}
                  alt={file.name}
                  className="h-14 w-14 rounded object-cover"
                />
                {done ? (
                  <span className="absolute -top-1 -right-1 bg-primary-500 text-white text-[10px] font-bold rounded-full w-4 h-4 flex items-center justify-center leading-none">
                    {res.boxes.length}
                  </span>
                ) : pending ? (
                  <div className="absolute inset-0 bg-white/50 rounded flex items-center justify-center">
                    <svg className="animate-spin h-4 w-4 text-primary-500" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                    </svg>
                  </div>
                ) : null}
              </button>
            );
          })}
        </div>
      )}

      <ResultTable
        boxes={result?.boxes || EMPTY_BOXES}
        hiddenIndices={hiddenIndices}
        onToggleVisibility={onToggleVisibility}
        onDelete={onDeleteBox}
      />
    </div>
  );
}

const DEFAULT_POSE_KPT_COUNT = 17;
const POSE_KPT_PRESETS = [5, 17, 21, 26, 133];

function visibleKeypoints(keypoints: number[][] | null | undefined): number {
  if (!keypoints?.length) return 0;
  return keypoints.filter(
    (point) => point && ((point[2] ?? 2) > 0 || point[0] !== 0 || point[1] !== 0),
  ).length;
}

export function BoxGeometryEditor({
  box,
  onUpdate,
  onStartKeypoints,
}: {
  box: BBox | null;
  onUpdate: (patch: BBoxPatch) => void;
  onStartKeypoints: () => void;
}) {
  const { t } = useTranslation();
  if (!box) return null;

  const angle = box.angle ?? null;
  const keypoints = box.keypoints ?? null;
  const count = keypoints?.length ?? DEFAULT_POSE_KPT_COUNT;

  const resizeKeypoints = (nextCount: number) => {
    const next = Array.from({ length: nextCount }, (_, index) => {
      const existing = keypoints?.[index];
      return existing ? [...existing] : [0, 0, 0];
    });
    onUpdate({ keypoints: next });
  };

  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-border bg-card px-3 py-2 text-xs shadow-sm">
      <label className="flex items-center gap-1.5 font-medium">
        <input
          type="checkbox"
          checked={angle != null}
          onChange={(event) => onUpdate({ angle: event.target.checked ? 0 : null })}
          className="h-3 w-3 rounded"
        />
        {t("detectionResult.obbToggle")}
      </label>
      {angle != null && (
        <div className="flex items-center gap-2">
          <input
            type="range"
            min={-180}
            max={180}
            step={1}
            value={Math.round(angle)}
            onChange={(event) => onUpdate({ angle: Number(event.target.value) })}
            className="w-36 accent-primary"
          />
          <input
            type="number"
            min={-180}
            max={180}
            step={0.5}
            value={Math.round(angle * 10) / 10}
            onChange={(event) => {
              const value = Number(event.target.value);
              if (Number.isFinite(value)) onUpdate({ angle: value });
            }}
            className="w-16 rounded border border-border bg-background px-1.5 py-0.5 font-mono"
          />
          <span className="text-muted-foreground">°</span>
        </div>
      )}

      <span className="hidden h-5 w-px bg-border sm:block" />

      <span className="font-medium">{t("detectionResult.poseToggle")}</span>
      <select
        value={count}
        onChange={(event) => resizeKeypoints(Number(event.target.value))}
        className="rounded border border-border bg-background px-1.5 py-0.5"
      >
        {[...new Set([...POSE_KPT_PRESETS, count])].sort((a, b) => a - b).map((value) => (
          <option key={value} value={value}>
            {t("detectionResult.kptCount", { count: value })}
          </option>
        ))}
      </select>
      <button
        type="button"
        onClick={() => {
          resizeKeypoints(count);
          onStartKeypoints();
        }}
        className="rounded border border-primary/40 px-2 py-0.5 font-medium text-primary hover:bg-primary/10"
      >
        {t("detectionResult.initKeypoints")}
      </button>
      <button
        type="button"
        onClick={() => onUpdate({ keypoints: null })}
        className="rounded border border-border px-2 py-0.5 text-muted-foreground hover:bg-muted"
      >
        {t("detectionResult.clearKeypoints")}
      </button>
      <button
        type="button"
        onClick={onStartKeypoints}
        className="rounded border border-border px-2 py-0.5 text-muted-foreground hover:bg-muted"
      >
        {t("detectionResult.editKeypoints")}
      </button>
      <span className="text-muted-foreground">
        {t("detectionResult.keypointsCount", {
          visible: visibleKeypoints(keypoints),
          total: keypoints?.length ?? count,
        })}
      </span>
    </div>
  );
}

function LoadingOverlay({ elapsedMs }: { elapsedMs: number }) {
  const { t } = useTranslation();
  const { jev, vlm, sam2, sam3 } = useModelEvents();
  const modelLoading =
    jev.state === "loading" ||
    jev.state === "downloading" ||
    vlm.state === "loading" ||
    vlm.state === "downloading" ||
    sam2.state === "loading" ||
    sam2.state === "downloading" ||
    sam3.status === "loading" ||
    sam3.status === "starting";

  return (
    <div className="absolute inset-0 bg-white/60 rounded-lg flex flex-col items-center justify-center gap-3">
      <svg className="animate-spin h-10 w-10 text-primary-500" viewBox="0 0 24 24">
        <circle
          className="opacity-25"
          cx="12"
          cy="12"
          r="10"
          stroke="currentColor"
          strokeWidth="4"
          fill="none"
        />
        <path
          className="opacity-75"
          fill="currentColor"
          d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
        />
      </svg>
      <p className="text-sm font-medium text-gray-600">
        {modelLoading ? t("detectionResult.loadingModel") : t("detectionResult.detecting")}
      </p>
      <p className="text-xs text-gray-400">
        {modelLoading ? t("detectionResult.pleaseWait") : `${(elapsedMs / 1000).toFixed(1)}s`}
      </p>
    </div>
  );
}
