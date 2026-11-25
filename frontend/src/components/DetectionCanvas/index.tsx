import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  KeyboardEvent as ReactKeyboardEvent,
  MouseEvent as ReactMouseEvent,
  PointerEvent as ReactPointerEvent,
} from "react";
import { useTranslation } from "react-i18next";

import { BOX_COLORS, CANVAS_MAX_H, CANVAS_MIN_BOX_SIZE } from "@/lib/constants";
import type { BBox, CanvasMode } from "@/types";

type Mode = CanvasMode;
type Handle = "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w" | "rotate";
type BoxPatch = Pick<BBox, "x1" | "y1" | "x2" | "y2"> & {
  maskPolygon?: number[][] | null;
  angle?: number | null;
  keypoints?: number[][] | null;
};

interface Point {
  x: number;
  y: number;
}

interface View {
  zoom: number;
  offsetX: number;
  offsetY: number;
}

interface Props {
  imageUrl: string;
  boxes: BBox[];
  imgWidth: number;
  imgHeight: number;
  mode: Mode;
  hiddenIndices: Set<string>;
  onModeChange: (mode: Mode) => void;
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
  onUpdateBox?: (boxId: string, patch: BoxPatch) => void;
  onDeleteBox?: (boxId: string) => void;
  onSave?: () => void;
  onNudge?: (boxId: string, dx: number, dy: number) => void;
  onShowHelp?: () => void;
  poseKptCount?: number;
}

type Interaction =
  | { kind: "draw"; start: Point }
  | { kind: "move"; start: Point; origin: BBox }
  | { kind: "resize"; start: Point; origin: BBox; handle: Handle }
  | { kind: "vertex"; origin: BBox; index: number; polygon: Point[] }
  | { kind: "keypoint"; origin: BBox; index: number }
  | { kind: "rotate"; origin: BBox }
  | { kind: "pan"; startScreen: Point; startOffset: Point };

const HANDLES: Handle[] = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
const HANDLE_SIZE = 8;
const HANDLE_HIT_RADIUS = 8;
const SNAP_SCREEN_PX = 8;
const POLYGON_CLOSE_RADIUS = 10;
const MIN_ZOOM = 0.25;
const MAX_ZOOM = 8;
const MIN_VIEWPORT_HEIGHT = 280;

const HANDLE_CURSORS: Record<Handle, string> = {
  nw: "nwse-resize",
  n: "ns-resize",
  ne: "nesw-resize",
  e: "ew-resize",
  se: "nwse-resize",
  s: "ns-resize",
  sw: "nesw-resize",
  w: "ew-resize",
  rotate: "grab",
};

const OBB_LABELS: Record<string, string> = {
  nw: "nwse-resize",
  n: "ns-resize",
  ne: "nesw-resize",
  e: "ew-resize",
  se: "nwse-resize",
  s: "ns-resize",
  sw: "nesw-resize",
  w: "ew-resize",
  rotate: "grab",
};

const COCO_SKELETON: Array<[number, number]> = [
  [0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8],
  [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];

const DEFAULT_POSE_KPT_COUNT = 17;

const ARROW_DELTAS: Record<string, Point> = {
  ArrowUp: { x: 0, y: -1 },
  ArrowDown: { x: 0, y: 1 },
  ArrowLeft: { x: -1, y: 0 },
  ArrowRight: { x: 1, y: 0 },
};

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

function isEditable(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (target.isContentEditable) return true;
  return Boolean(target.closest("[contenteditable='true']"));
}

function isInteractiveTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === "BUTTON" ||
    tag === "A" ||
    tag === "INPUT" ||
    tag === "TEXTAREA" ||
    tag === "SELECT" ||
    target.isContentEditable
  );
}

export function DetectionCanvas({
  imageUrl,
  boxes,
  imgWidth,
  imgHeight,
  mode,
  hiddenIndices,
  onModeChange,
  onDrawBox,
  onDrawPolygon,
  onChangeBoxClass,
  selectedId = null,
  onSelectBox,
  onUpdateBox,
  onDeleteBox,
  onSave,
  onNudge,
  onShowHelp,
  poseKptCount = DEFAULT_POSE_KPT_COUNT,
}: Props) {
  const { t } = useTranslation();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const interactionRef = useRef<Interaction | null>(null);
  const loadIdRef = useRef(0);
  const pointerInsideRef = useRef(false);

  const [loadedImage, setLoadedImage] = useState<{
    url: string;
    width: number;
    height: number;
  } | null>(null);
  const [viewport, setViewport] = useState({ width: 0, height: 0 });
  const [viewState, setViewState] = useState<{ key: string; view: View } | null>(null);
  const [showBBox, setShowBBox] = useState(true);
  const [showMask, setShowMask] = useState(true);
  const [compareHeld, setCompareHeld] = useState(false);
  const [comparePinned, setComparePinned] = useState(false);
  const [spaceHeld, setSpaceHeld] = useState(false);
  const [cursor, setCursor] = useState("default");
  const [cursorPos, setCursorPos] = useState<Point | null>(null);
  const [preview, setPreview] = useState<BoxPatch | null>(null);
  const [draftBox, setDraftBox] = useState<BBox | null>(null);
  const [polygonPoints, setPolygonPoints] = useState<Point[]>([]);
  const [polygonCursor, setPolygonCursor] = useState<Point | null>(null);
  const [polygonImageKey, setPolygonImageKey] = useState(imageUrl);

  if (polygonImageKey !== imageUrl) {
    setPolygonImageKey(imageUrl);
    setPolygonPoints([]);
    setPolygonCursor(null);
  }

  const currentImage = loadedImage?.url === imageUrl ? loadedImage : null;
  const imageReady = Boolean(currentImage);
  const actualW = imgWidth > 0 ? imgWidth : currentImage?.width ?? 0;
  const actualH = imgHeight > 0 ? imgHeight : currentImage?.height ?? 0;
  const showOriginal = compareHeld || comparePinned;

  const fitScale = useMemo(() => {
    if (actualW <= 0 || actualH <= 0 || viewport.width <= 0 || viewport.height <= 0) return 1;
    return Math.min(viewport.width / actualW, viewport.height / actualH, 1);
  }, [actualH, actualW, viewport.height, viewport.width]);

  const fitView = useMemo<View>(() => {
    if (actualW <= 0 || actualH <= 0 || viewport.width <= 0 || viewport.height <= 0) {
      return { zoom: 1, offsetX: 0, offsetY: 0 };
    }
    const fit = Math.min(viewport.width / actualW, viewport.height / actualH, 1);
    return {
      zoom: 1,
      offsetX: (viewport.width - actualW * fit) / 2,
      offsetY: (viewport.height - actualH * fit) / 2,
    };
  }, [actualH, actualW, viewport.height, viewport.width]);

  const viewKey = `${imageUrl}|${actualW}x${actualH}|${viewport.width}x${viewport.height}`;
  const view = viewState?.key === viewKey ? viewState.view : fitView;
  const setView = useCallback(
    (next: View | ((current: View) => View)) => {
      setViewState((current) => {
        const base = current?.key === viewKey ? current.view : fitView;
        return { key: viewKey, view: typeof next === "function" ? next(base) : next };
      });
    },
    [fitView, viewKey],
  );

  const scale = fitScale * view.zoom;

  const selectedBox = useMemo(
    () => (selectedId ? boxes.find((box) => box.id === selectedId) ?? null : null),
    [boxes, selectedId],
  );

  const classColorMap = useMemo(() => {
    const classes = [...new Set(boxes.map((box) => box.className))];
    return new Map(classes.map((className, index) => [className, BOX_COLORS[index % BOX_COLORS.length]]));
  }, [boxes]);

  // ── Load image ───────────────────────────────────
  useEffect(() => {
    const loadId = ++loadIdRef.current;
    const image = new Image();
    imageRef.current = null;

    image.onload = () => {
      if (loadId !== loadIdRef.current) return;
      imageRef.current = image;
      setLoadedImage({ url: imageUrl, width: image.naturalWidth, height: image.naturalHeight });
    };
    image.onerror = () => {
      if (loadId !== loadIdRef.current) return;
      imageRef.current = null;
      setLoadedImage(null);
    };
    image.src = imageUrl;

    return () => {
      if (loadId === loadIdRef.current) loadIdRef.current += 1;
    };
  }, [imageUrl]);

  // ── Track viewport size ──────────────────────────
  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;

    const update = () => {
      const width = Math.max(0, Math.round(element.clientWidth));
      const height = Math.min(
        CANVAS_MAX_H,
        Math.max(MIN_VIEWPORT_HEIGHT, Math.round(width * 0.62)),
      );
      setViewport((current) =>
        current.width === width && current.height === height ? current : { width, height },
      );
    };

    update();
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", update);
      return () => window.removeEventListener("resize", update);
    }
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // ── View helpers ─────────────────────────────────
  const fitToWindow = useCallback(() => {
    setView({ ...fitView });
  }, [fitView, setView]);

  const setActualSize = useCallback(() => {
    if (actualW <= 0 || actualH <= 0 || viewport.width <= 0) return;
    const fit = Math.min(viewport.width / actualW, viewport.height / actualH, 1);
    const zoom = Math.max(1 / fit, MIN_ZOOM);
    const nextScale = fit * zoom;
    setView({
      zoom,
      offsetX: viewport.width / 2 - (actualW / 2) * nextScale,
      offsetY: viewport.height / 2 - (actualH / 2) * nextScale,
    });
  }, [actualH, actualW, setView, viewport.height, viewport.width]);

  const zoomAt = useCallback(
    (factor: number, anchor?: Point) => {
      if (viewport.width <= 0 || viewport.height <= 0 || actualW <= 0 || actualH <= 0) return;
      const anchorX = anchor?.x ?? viewport.width / 2;
      const anchorY = anchor?.y ?? viewport.height / 2;
      setView((current) => {
        const nextZoom = clamp(current.zoom * factor, MIN_ZOOM, MAX_ZOOM);
        if (Math.abs(nextZoom - current.zoom) < 1e-6) return current;
        const oldScale = fitScale * current.zoom;
        const nextScale = fitScale * nextZoom;
        if (oldScale <= 0) return current;
        const imageX = (anchorX - current.offsetX) / oldScale;
        const imageY = (anchorY - current.offsetY) / oldScale;
        return {
          zoom: nextZoom,
          offsetX: anchorX - imageX * nextScale,
          offsetY: anchorY - imageY * nextScale,
        };
      });
    },
    [actualH, actualW, fitScale, setView, viewport.height, viewport.width],
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (event: WheelEvent) => {
      if (actualW <= 0 || actualH <= 0) return;
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const point = { x: event.clientX - rect.left, y: event.clientY - rect.top };
      zoomAt(Math.exp(-event.deltaY * 0.0015), point);
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [actualH, actualW, zoomAt]);

  // ── Compare / pan modifier keys ──────────────────
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (isEditable(event.target)) return;
      if (event.code === "Backquote" || event.key === "`") {
        setCompareHeld(true);
        return;
      }
      if (event.code === "Space") {
        setSpaceHeld(true);
        const canvasFocused = document.activeElement === canvasRef.current;
        if (!isInteractiveTarget(event.target) && (pointerInsideRef.current || canvasFocused)) {
          event.preventDefault();
        }
      }
    };
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.code === "Backquote" || event.key === "`") setCompareHeld(false);
      if (event.code === "Space") setSpaceHeld(false);
    };
    const onBlur = () => {
      setCompareHeld(false);
      setSpaceHeld(false);
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  // ── Coordinate helpers ───────────────────────────
  const getCanvasPoint = useCallback((event: ReactPointerEvent<HTMLCanvasElement>): Point => {
    const rect = event.currentTarget.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }, []);

  const toImage = useCallback(
    (point: Point): Point => ({
      x: (point.x - view.offsetX) / scale,
      y: (point.y - view.offsetY) / scale,
    }),
    [scale, view.offsetX, view.offsetY],
  );

  const clampToImage = useCallback(
    (point: Point): Point => ({
      x: clamp(point.x, 0, Math.max(0, actualW)),
      y: clamp(point.y, 0, Math.max(0, actualH)),
    }),
    [actualH, actualW],
  );

  const snapPoint = useCallback(
    (point: Point): Point => {
      const tolerance = SNAP_SCREEN_PX / Math.max(scale, 0.0001);
      let x = clamp(point.x, 0, Math.max(0, actualW));
      let y = clamp(point.y, 0, Math.max(0, actualH));
      if (x <= tolerance) x = 0;
      else if (actualW - x <= tolerance) x = actualW;
      if (y <= tolerance) y = 0;
      else if (actualH - y <= tolerance) y = actualH;
      return { x, y };
    },
    [actualH, actualW, scale],
  );

  const toScreen = useCallback(
    (point: Point): Point => ({
      x: view.offsetX + point.x * scale,
      y: view.offsetY + point.y * scale,
    }),
    [scale, view.offsetX, view.offsetY],
  );

  const hitVertex = useCallback(
    (screenPoint: Point, box: BBox): number | null => {
      const polygon = box.maskPolygon;
      if (!polygon || polygon.length < 3) return null;
      for (let index = 0; index < polygon.length; index += 1) {
        const point = toScreen({ x: polygon[index][0], y: polygon[index][1] });
        if (Math.hypot(point.x - screenPoint.x, point.y - screenPoint.y) <= HANDLE_HIT_RADIUS + 1) {
          return index;
        }
      }
      return null;
    },
    [toScreen],
  );

  const hitKeypoint = useCallback(
    (screenPoint: Point, box: BBox): number | null => {
      if (!box.keypoints?.length) return null;
      for (let index = 0; index < box.keypoints.length; index += 1) {
        const point = box.keypoints[index];
        if (!point || (point[2] ?? 1) <= 0) continue;
        const screen = toScreen({ x: point[0], y: point[1] });
        if (Math.hypot(screen.x - screenPoint.x, screen.y - screenPoint.y) <= HANDLE_HIT_RADIUS + 2) {
          return index;
        }
      }
      return null;
    },
    [toScreen],
  );

  const finishPolygon = useCallback(() => {
    const points: Point[] = [];
    for (const point of polygonPoints) {
      const previous = points[points.length - 1];
      if (previous && Math.hypot(previous.x - point.x, previous.y - point.y) < 1.5) continue;
      points.push(point);
    }
    if (points.length < 3) return false;
    const xs = points.map((point) => point.x);
    const ys = points.map((point) => point.y);
    const rounded = points.map((point) => [Math.round(point.x), Math.round(point.y)]);
    onDrawPolygon?.({
      points: rounded,
      x1: Math.round(Math.min(...xs)),
      y1: Math.round(Math.min(...ys)),
      x2: Math.round(Math.max(...xs)),
      y2: Math.round(Math.max(...ys)),
    });
    setPolygonPoints([]);
    setPolygonCursor(null);
    return true;
  }, [onDrawPolygon, polygonPoints]);

  const boxRect = useCallback(
    (box: BoxPatch) => ({
      x: view.offsetX + box.x1 * scale,
      y: view.offsetY + box.y1 * scale,
      w: (box.x2 - box.x1) * scale,
      h: (box.y2 - box.y1) * scale,
    }),
    [scale, view.offsetX, view.offsetY],
  );

  const obbScreenCorners = useCallback(
    (box: BBox): Point[] => {
      const center = { x: (box.x1 + box.x2) / 2, y: (box.y1 + box.y2) / 2 };
      const halfW = (box.x2 - box.x1) / 2;
      const halfH = (box.y2 - box.y1) / 2;
      const theta = ((box.angle ?? 0) * Math.PI) / 180;
      const cos = Math.cos(theta);
      const sin = Math.sin(theta);
      return [
        [-halfW, -halfH],
        [halfW, -halfH],
        [halfW, halfH],
        [-halfW, halfH],
      ].map(([px, py]) => {
        const imagePoint = {
          x: center.x + px * cos - py * sin,
          y: center.y + px * sin + py * cos,
        };
        return toScreen(imagePoint);
      });
    },
    [toScreen],
  );

  const handlePoint = useCallback(
    (box: BBox, handle: Handle): Point => {
      if (box.angle != null) {
        const corners = obbScreenCorners(box);
        const mid = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
        const center = {
          x: (corners[0].x + corners[2].x) / 2,
          y: (corners[0].y + corners[2].y) / 2,
        };
        switch (handle) {
          case "nw":
            return corners[0];
          case "n":
            return mid(corners[0], corners[1]);
          case "ne":
            return corners[1];
          case "e":
            return mid(corners[1], corners[2]);
          case "se":
            return corners[2];
          case "s":
            return mid(corners[2], corners[3]);
          case "sw":
            return corners[3];
          case "w":
            return mid(corners[3], corners[0]);
          case "rotate": {
            const top = mid(corners[0], corners[1]);
            const dx = top.x - center.x;
            const dy = top.y - center.y;
            const length = Math.hypot(dx, dy) || 1;
            return { x: top.x + (dx / length) * 24, y: top.y + (dy / length) * 24 };
          }
        }
      }
      if (handle === "rotate") {
        const rect = boxRect(box);
        return { x: rect.x + rect.w / 2, y: rect.y - 24 };
      }
      const rect = boxRect(box);
      const x = handle.includes("w")
        ? rect.x
        : handle.includes("e")
          ? rect.x + rect.w
          : rect.x + rect.w / 2;
      const y = handle.includes("n")
        ? rect.y
        : handle.includes("s")
          ? rect.y + rect.h
          : rect.y + rect.h / 2;
      return { x, y };
    },
    [boxRect, obbScreenCorners],
  );

  const pointInPolygon = (point: Point, polygon: Point[]): boolean => {
    let inside = false;
    for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i, i += 1) {
      const xi = polygon[i].x;
      const yi = polygon[i].y;
      const xj = polygon[j].x;
      const yj = polygon[j].y;
      if (yi > point.y !== yj > point.y) {
        const x = ((xj - xi) * (point.y - yi)) / (yj - yi) + xi;
        if (point.x < x) inside = !inside;
      }
    }
    return inside;
  };

  const hitTest = useCallback(
    (screenPoint: Point): { box: BBox; handle: Handle | null } | null => {
      if (selectedBox && !hiddenIndices.has(selectedBox.id)) {
        if (selectedBox.angle != null) {
          const rotationPoint = handlePoint(selectedBox, "rotate");
          if (Math.hypot(rotationPoint.x - screenPoint.x, rotationPoint.y - screenPoint.y) <= HANDLE_HIT_RADIUS + 2) {
            return { box: selectedBox, handle: "rotate" };
          }
        }
        for (const handle of HANDLES) {
          const point = handlePoint(selectedBox, handle);
          if (Math.hypot(point.x - screenPoint.x, point.y - screenPoint.y) <= HANDLE_HIT_RADIUS) {
            return { box: selectedBox, handle };
          }
        }
      }

      for (let index = boxes.length - 1; index >= 0; index -= 1) {
        const box = boxes[index];
        if (hiddenIndices.has(box.id)) continue;
        if (box.angle != null || box.keypoints?.length) {
          const corners = obbScreenCorners(box);
          if (box.angle != null && pointInPolygon(screenPoint, corners)) {
            return { box, handle: null };
          }
          if (box.angle == null) {
            const rect = boxRect(box);
            if (
              screenPoint.x >= rect.x &&
              screenPoint.x <= rect.x + rect.w &&
              screenPoint.y >= rect.y &&
              screenPoint.y <= rect.y + rect.h
            ) {
              return { box, handle: null };
            }
          }
          continue;
        }
        const rect = boxRect(box);
        if (
          screenPoint.x >= rect.x &&
          screenPoint.x <= rect.x + rect.w &&
          screenPoint.y >= rect.y &&
          screenPoint.y <= rect.y + rect.h
        ) {
          return { box, handle: null };
        }
      }
      return null;
    },
    [boxRect, boxes, handlePoint, hiddenIndices, obbScreenCorners, selectedBox],
  );

  const calculateMove = useCallback(
    (origin: BBox, start: Point, current: Point): BBox => {
      const width = origin.x2 - origin.x1;
      const height = origin.y2 - origin.y1;
      const maxX = Math.max(0, actualW - width);
      const maxY = Math.max(0, actualH - height);
      const x1 = clamp(origin.x1 + current.x - start.x, 0, maxX);
      const y1 = clamp(origin.y1 + current.y - start.y, 0, maxY);
      return { ...origin, x1, y1, x2: x1 + width, y2: y1 + height };
    },
    [actualH, actualW],
  );

  const calculateResize = useCallback(
    (origin: BBox, handle: Handle, current: Point): BBox => {
      let { x1, y1, x2, y2 } = origin;
      const point = clampToImage(current);
      if (handle.includes("w")) x1 = clamp(point.x, 0, x2 - 1);
      if (handle.includes("e")) x2 = clamp(point.x, x1 + 1, actualW);
      if (handle.includes("n")) y1 = clamp(point.y, 0, y2 - 1);
      if (handle.includes("s")) y2 = clamp(point.y, y1 + 1, actualH);
      return { ...origin, x1, y1, x2, y2 };
    },
    [actualH, actualW, clampToImage],
  );

  const calculateObbResize = useCallback(
    (origin: BBox, handle: Handle, current: Point): BBox => {
      if (handle === "rotate") return origin;
      const theta = ((origin.angle ?? 0) * Math.PI) / 180;
      const cos = Math.cos(theta);
      const sin = Math.sin(theta);
      const center = { x: (origin.x1 + origin.x2) / 2, y: (origin.y1 + origin.y2) / 2 };
      const halfW = (origin.x2 - origin.x1) / 2;
      const halfH = (origin.y2 - origin.y1) / 2;
      const dx = current.x - center.x;
      const dy = current.y - center.y;
      const localX = dx * cos + dy * sin;
      const localY = -dx * sin + dy * cos;

      let left = -halfW;
      let right = halfW;
      let top = -halfH;
      let bottom = halfH;
      if (handle.includes("w")) left = Math.min(right - 1, localX);
      if (handle.includes("e")) right = Math.max(left + 1, localX);
      if (handle.includes("n")) top = Math.min(bottom - 1, localY);
      if (handle.includes("s")) bottom = Math.max(top + 1, localY);

      const localCenterX = (left + right) / 2;
      const localCenterY = (top + bottom) / 2;
      const nextCenter = {
        x: center.x + localCenterX * cos - localCenterY * sin,
        y: center.y + localCenterX * sin + localCenterY * cos,
      };
      const width = right - left;
      const height = bottom - top;
      return {
        ...origin,
        x1: clamp(nextCenter.x - width / 2, 0, Math.max(0, actualW - width)),
        y1: clamp(nextCenter.y - height / 2, 0, Math.max(0, actualH - height)),
        x2: clamp(nextCenter.x - width / 2, 0, Math.max(0, actualW - width)) + width,
        y2: clamp(nextCenter.y - height / 2, 0, Math.max(0, actualH - height)) + height,
      };
    },
    [actualH, actualW],
  );

  const calculateRotate = useCallback((origin: BBox, current: Point): BBox => {
    const center = { x: (origin.x1 + origin.x2) / 2, y: (origin.y1 + origin.y2) / 2 };
    const degrees = (Math.atan2(current.y - center.y, current.x - center.x) * 180) / Math.PI + 90;
    const angle = ((degrees + 180) % 360) - 180;
    return { ...origin, angle };
  }, []);

  const transformKeypoints = useCallback(
    (origin: BBox, next: BoxPatch): number[][] | undefined => {
      if (!origin.keypoints?.length) return undefined;
      const originW = origin.x2 - origin.x1 || 1;
      const originH = origin.y2 - origin.y1 || 1;
      const scaleX = (next.x2 - next.x1) / originW;
      const scaleY = (next.y2 - next.y1) / originH;
      return origin.keypoints.map((point) => [
        Math.round((point[0] - origin.x1) * scaleX + next.x1),
        Math.round((point[1] - origin.y1) * scaleY + next.y1),
        point[2] ?? 2,
      ]);
    },
    [],
  );

  const commitBox = useCallback(
    (box: BBox, origin: BBox, extra?: Partial<BoxPatch>) => {
      const patch: BoxPatch = {
        x1: Math.round(box.x1),
        y1: Math.round(box.y1),
        x2: Math.round(box.x2),
        y2: Math.round(box.y2),
        ...(extra ?? {}),
      };
      if (box.angle != null && patch.angle === undefined) {
        patch.angle = Math.round(box.angle * 10) / 10;
      }
      if (
        patch.x1 === origin.x1 &&
        patch.y1 === origin.y1 &&
        patch.x2 === origin.x2 &&
        patch.y2 === origin.y2 &&
        (patch.angle === undefined || patch.angle === origin.angle)
      ) {
        return;
      }
      onUpdateBox?.(origin.id, patch);
    },
    [onUpdateBox],
  );

  const nudgeSelected = useCallback(
    (dx: number, dy: number): boolean => {
      if (!selectedBox) return false;
      if (onNudge) {
        onNudge(selectedBox.id, dx, dy);
        return true;
      }
      if (!onUpdateBox || actualW <= 0 || actualH <= 0) return false;
      const width = selectedBox.x2 - selectedBox.x1;
      const height = selectedBox.y2 - selectedBox.y1;
      const x1 = clamp(selectedBox.x1 + dx, 0, Math.max(0, actualW - width));
      const y1 = clamp(selectedBox.y1 + dy, 0, Math.max(0, actualH - height));
      const patch: BoxPatch = {
        x1: Math.round(x1),
        y1: Math.round(y1),
        x2: Math.round(x1 + width),
        y2: Math.round(y1 + height),
      };
      if (selectedBox.maskPolygon && selectedBox.maskPolygon.length >= 3) {
        patch.maskPolygon = selectedBox.maskPolygon.map(([x, y]) => [
          Math.round(x + dx),
          Math.round(y + dy),
        ]);
      }
      if (selectedBox.keypoints?.length) {
        patch.keypoints = selectedBox.keypoints.map(([x, y, v]) => [
          Math.round(x + dx),
          Math.round(y + dy),
          v ?? 2,
        ]);
      }
      onUpdateBox(selectedBox.id, patch);
      return true;
    },
    [actualH, actualW, onNudge, onUpdateBox, selectedBox],
  );

  // ── Pointer interactions ─────────────────────────
  const onPointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!actualW || !actualH) return;
    event.currentTarget.focus({ preventScroll: true });
    const screenPoint = getCanvasPoint(event);

    if (spaceHeld || event.button === 1) {
      event.preventDefault();
      interactionRef.current = {
        kind: "pan",
        startScreen: screenPoint,
        startOffset: { x: view.offsetX, y: view.offsetY },
      };
      event.currentTarget.setPointerCapture(event.pointerId);
      setCursor("grabbing");
      return;
    }
    if (event.button !== 0) return;

    if (showOriginal) {
      return;
    }

    if (mode === "keypoint") {
      if (!selectedBox || hiddenIndices.has(selectedBox.id) || !onUpdateBox) return;
      const point = clampToImage(toImage(screenPoint));
      const keypoints = (selectedBox.keypoints ?? []).map((item) => [...item]);
      let index = keypoints.findIndex(
        (item) => !item || (item[2] ?? 0) <= 0 || (item[0] === 0 && item[1] === 0),
      );
      if (index < 0) {
        if (keypoints.length < poseKptCount) {
          keypoints.push([Math.round(point.x), Math.round(point.y), 2]);
          index = keypoints.length - 1;
        } else {
          index = 0;
          let best = Number.POSITIVE_INFINITY;
          keypoints.forEach((item, itemIndex) => {
            const distance = Math.hypot(item[0] - point.x, item[1] - point.y);
            if (distance < best) {
              best = distance;
              index = itemIndex;
            }
          });
          keypoints[index] = [Math.round(point.x), Math.round(point.y), 2];
        }
      } else {
        keypoints[index] = [Math.round(point.x), Math.round(point.y), 2];
      }
      onUpdateBox(selectedBox.id, { keypoints });
      interactionRef.current = { kind: "keypoint", origin: { ...selectedBox, keypoints }, index };
      event.currentTarget.setPointerCapture(event.pointerId);
      setCursor("crosshair");
      return;
    }

    if (mode === "polygon") {
      const imagePoint = snapPoint(toImage(screenPoint));
      if (polygonPoints.length >= 3) {
        const first = toScreen(polygonPoints[0]);
        if (Math.hypot(first.x - screenPoint.x, first.y - screenPoint.y) <= POLYGON_CLOSE_RADIUS) {
          finishPolygon();
          return;
        }
      }
      setPolygonPoints((current) => [...current, imagePoint]);
      setPolygonCursor(imagePoint);
      setCursor("crosshair");
      return;
    }

    if (mode === "draw") {
      const point = snapPoint(toImage(screenPoint));
      interactionRef.current = { kind: "draw", start: point };
      setPreview({ x1: point.x, y1: point.y, x2: point.x, y2: point.y });
      event.currentTarget.setPointerCapture(event.pointerId);
      setCursor("crosshair");
      return;
    }

    const keypointIndex =
      selectedBox && !hiddenIndices.has(selectedBox.id) && selectedBox.keypoints?.length
        ? hitKeypoint(screenPoint, selectedBox)
        : null;
    if (keypointIndex != null && selectedBox) {
      onSelectBox?.(selectedBox.id);
      interactionRef.current = {
        kind: "keypoint",
        origin: { ...selectedBox },
        index: keypointIndex,
      };
      event.currentTarget.setPointerCapture(event.pointerId);
      setCursor("crosshair");
      return;
    }

    const vertexIndex =
      selectedBox && !hiddenIndices.has(selectedBox.id)
        ? hitVertex(screenPoint, selectedBox)
        : null;
    if (vertexIndex != null && selectedBox) {
      onSelectBox?.(selectedBox.id);
      const polygon = (selectedBox.maskPolygon ?? []).map(([x, y]) => ({ x, y }));
      if (event.altKey) {
        if (polygon.length > 3) {
          const points = polygon.filter((_, index) => index !== vertexIndex);
          const bbox = polygonBBox(points);
          onUpdateBox?.(selectedBox.id, {
            ...bbox,
            maskPolygon: points.map((point) => [Math.round(point.x), Math.round(point.y)]),
          });
        }
        return;
      }
      interactionRef.current = {
        kind: "vertex",
        origin: { ...selectedBox },
        index: vertexIndex,
        polygon,
      };
      event.currentTarget.setPointerCapture(event.pointerId);
      setCursor("crosshair");
      return;
    }

    const hit = hitTest(screenPoint);
    if (!hit) {
      onSelectBox?.(null);
      return;
    }

    onSelectBox?.(hit.box.id);
    if (hit.handle && selectedBox && hit.box.id === selectedBox.id) {
      if (hit.handle === "rotate") {
        interactionRef.current = { kind: "rotate", origin: { ...selectedBox } };
        setCursor("grabbing");
        event.currentTarget.setPointerCapture(event.pointerId);
        return;
      }
      interactionRef.current = {
        kind: "resize",
        start: toImage(screenPoint),
        origin: { ...selectedBox },
        handle: hit.handle,
      };
      setCursor(selectedBox.angle != null ? OBB_LABELS[hit.handle] ?? "crosshair" : HANDLE_CURSORS[hit.handle]);
    } else {
      interactionRef.current = {
        kind: "move",
        start: toImage(screenPoint),
        origin: { ...hit.box },
      };
      setCursor("move");
    }
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const screenPoint = getCanvasPoint(event);
    const imagePoint = toImage(screenPoint);
    const insideImage =
      imagePoint.x >= 0 && imagePoint.x <= actualW && imagePoint.y >= 0 && imagePoint.y <= actualH;
    setCursorPos(insideImage ? clampToImage(imagePoint) : null);

    const interaction = interactionRef.current;
    if (!interaction) {
      if (mode === "polygon" && !showOriginal) {
        setPolygonCursor(insideImage ? clampToImage(imagePoint) : null);
        setCursor(spaceHeld ? "grab" : "crosshair");
        return;
      }
      const hit = showOriginal ? null : hitTest(screenPoint);
      if (spaceHeld) setCursor("grab");
      else if (mode === "draw" || mode === "keypoint") setCursor("crosshair");
      else if (
        selectedBox &&
        hitKeypoint(screenPoint, selectedBox) != null &&
        mode === "view"
      )
        setCursor("crosshair");
      else if (hit?.handle)
        setCursor(
          hit.handle === "rotate"
            ? "grab"
            : selectedBox?.angle != null
              ? OBB_LABELS[hit.handle] ?? "crosshair"
              : HANDLE_CURSORS[hit.handle],
        );
      else if (hit) setCursor("move");
      else setCursor("default");
      return;
    }

    if (interaction.kind === "pan") {
      setView((current) => ({
        ...current,
        offsetX: interaction.startOffset.x + (screenPoint.x - interaction.startScreen.x),
        offsetY: interaction.startOffset.y + (screenPoint.y - interaction.startScreen.y),
      }));
      setCursor("grabbing");
      return;
    }

    if (interaction.kind === "draw") {
      const point = snapPoint(imagePoint);
      setPreview({
        x1: Math.min(interaction.start.x, point.x),
        y1: Math.min(interaction.start.y, point.y),
        x2: Math.max(interaction.start.x, point.x),
        y2: Math.max(interaction.start.y, point.y),
      });
      setCursor("crosshair");
      return;
    }

    if (interaction.kind === "vertex") {
      const points = interaction.polygon.map((point, index) =>
        index === interaction.index ? clampToImage(imagePoint) : point,
      );
      setDraftBox({
        ...interaction.origin,
        ...polygonBBox(points),
        maskPolygon: points.map((point) => [point.x, point.y]),
      });
      setCursor("crosshair");
      return;
    }

    if (interaction.kind === "keypoint") {
      const point = clampToImage(imagePoint);
      const keypoints = (interaction.origin.keypoints ?? []).map((item) => [...item]);
      keypoints[interaction.index] = [Math.round(point.x), Math.round(point.y), 2];
      setDraftBox({ ...interaction.origin, keypoints });
      setCursor("crosshair");
      return;
    }

    if (interaction.kind === "rotate") {
      setDraftBox(calculateRotate(interaction.origin, clampToImage(imagePoint)));
      setCursor("grabbing");
      return;
    }

    if (interaction.kind === "move") {
      setDraftBox(calculateMove(interaction.origin, interaction.start, clampToImage(imagePoint)));
      setCursor("move");
      return;
    }

    setDraftBox(
      interaction.origin.angle != null
        ? calculateObbResize(interaction.origin, interaction.handle, imagePoint)
        : calculateResize(interaction.origin, interaction.handle, imagePoint),
    );
    setCursor(
      interaction.origin.angle != null
        ? OBB_LABELS[interaction.handle] ?? "crosshair"
        : HANDLE_CURSORS[interaction.handle],
    );
  };

  const finishInteraction = (event: ReactPointerEvent<HTMLCanvasElement>, commit: boolean) => {
    const interaction = interactionRef.current;
    interactionRef.current = null;
    setPreview(null);
    setDraftBox(null);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    if (!interaction || !commit || interaction.kind === "pan") {
      setCursor(
        spaceHeld
          ? "grab"
          : mode === "draw" || mode === "polygon" || mode === "keypoint"
            ? "crosshair"
            : "default",
      );
      return;
    }

    const screenPoint = getCanvasPoint(event);
    const imagePoint = toImage(screenPoint);

    if (interaction.kind === "draw") {
      const current = snapPoint(imagePoint);
      const x1 = Math.round(Math.min(interaction.start.x, current.x));
      const y1 = Math.round(Math.min(interaction.start.y, current.y));
      const x2 = Math.round(Math.max(interaction.start.x, current.x));
      const y2 = Math.round(Math.max(interaction.start.y, current.y));
      if (x2 - x1 > CANVAS_MIN_BOX_SIZE && y2 - y1 > CANVAS_MIN_BOX_SIZE) {
        onDrawBox({ x1, y1, x2, y2 });
      }
      setCursor("crosshair");
      return;
    }

    if (interaction.kind === "vertex") {
      const points = interaction.polygon.map((point, index) =>
        index === interaction.index ? clampToImage(imagePoint) : point,
      );
      const rounded = points.map((point) => [
        Math.round(point.x),
        Math.round(point.y),
      ]);
      const original = (interaction.origin.maskPolygon ?? []).map((point) => [
        Math.round(point[0]),
        Math.round(point[1]),
      ]);
      if (JSON.stringify(rounded) !== JSON.stringify(original)) {
        const bbox = polygonBBox(points);
        onUpdateBox?.(interaction.origin.id, {
          x1: Math.round(bbox.x1),
          y1: Math.round(bbox.y1),
          x2: Math.round(bbox.x2),
          y2: Math.round(bbox.y2),
          maskPolygon: rounded,
        });
      }
      setCursor("default");
      return;
    }

    if (interaction.kind === "keypoint") {
      const point = clampToImage(imagePoint);
      const keypoints = (interaction.origin.keypoints ?? []).map((item) => [...item]);
      keypoints[interaction.index] = [Math.round(point.x), Math.round(point.y), 2];
      onUpdateBox?.(interaction.origin.id, { keypoints });
      setCursor(mode === "keypoint" ? "crosshair" : "default");
      return;
    }

    if (interaction.kind === "rotate") {
      const box = calculateRotate(interaction.origin, clampToImage(imagePoint));
      commitBox(box, interaction.origin, { angle: Math.round((box.angle ?? 0) * 10) / 10 });
      setCursor("grab");
      return;
    }

    const box =
      interaction.kind === "move"
        ? calculateMove(interaction.origin, interaction.start, clampToImage(imagePoint))
        : interaction.origin.angle != null
          ? calculateObbResize(interaction.origin, interaction.handle, imagePoint)
          : calculateResize(interaction.origin, interaction.handle, imagePoint);
    const transformed = transformPolygon(interaction.origin, box);
    const keypoints = transformKeypoints(interaction.origin, box);
    commitBox(box, interaction.origin, {
      ...(transformed ? { maskPolygon: transformed } : {}),
      ...(keypoints ? { keypoints } : {}),
    });
    setCursor(mode === "draw" ? "crosshair" : "default");
  };

  const onPointerLeave = () => {
    pointerInsideRef.current = false;
    if (interactionRef.current) return;
    setCursorPos(null);
    setPolygonCursor(null);
    setCursor(
      spaceHeld ? "grab" : mode === "polygon" || mode === "keypoint" ? "crosshair" : "default",
    );
  };

  const handleModeChange = (nextMode: Mode) => {
    interactionRef.current = null;
    setPreview(null);
    setDraftBox(null);
    setCursorPos(null);
    setPolygonPoints([]);
    setPolygonCursor(null);
    onModeChange(nextMode);
  };

  const onCanvasKeyDown = (event: ReactKeyboardEvent<HTMLCanvasElement>) => {
    if (isEditable(event.target)) return;

    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      interactionRef.current = null;
      setPreview(null);
      setDraftBox(null);
      setPolygonPoints([]);
      setPolygonCursor(null);
      onSelectBox?.(null);
      return;
    }

    if (mode === "polygon" && event.key === "Enter") {
      event.preventDefault();
      finishPolygon();
      return;
    }

    if (mode === "polygon" && event.key === "Backspace" && polygonPoints.length > 0) {
      event.preventDefault();
      event.stopPropagation();
      setPolygonPoints((current) => current.slice(0, -1));
      return;
    }

    if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault();
      if (selectedId && onDeleteBox) {
        event.stopPropagation();
        onDeleteBox(selectedId);
        onSelectBox?.(null);
      }
      return;
    }

    const delta = ARROW_DELTAS[event.key];
    if (!delta || !selectedBox) return;
    const step = event.shiftKey ? 10 : 1;
    if (nudgeSelected(delta.x * step, delta.y * step)) {
      event.preventDefault();
      event.stopPropagation();
    }
  };

  const onDoubleClick = (event: ReactMouseEvent<HTMLCanvasElement>) => {
    if (!actualW || !actualH || showOriginal) return;
    if (mode === "polygon") {
      event.preventDefault();
      finishPolygon();
      return;
    }
    if (mode !== "view" && mode !== "draw") return;
    const rect = event.currentTarget.getBoundingClientRect();
    const hit = hitTest({ x: event.clientX - rect.left, y: event.clientY - rect.top });
    if (!hit) return;
    onSelectBox?.(hit.box.id);
    onChangeBoxClass?.(hit.box.id);
  };

  // ── Render image + annotations ───────────────────
  const redraw = useCallback(() => {
    const canvas = canvasRef.current;
    const image = imageRef.current;
    if (!canvas || !image || !imageReady || actualW <= 0 || actualH <= 0 || viewport.width <= 0) {
      return;
    }
    const context = canvas.getContext("2d");
    if (!context) return;

    const dpr = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(viewport.width * dpr);
    const pixelHeight = Math.round(viewport.height * dpr);
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;

    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, viewport.width, viewport.height);
    context.imageSmoothingEnabled = true;
    context.drawImage(image, view.offsetX, view.offsetY, actualW * scale, actualH * scale);

    if (showOriginal) return;

    boxes.forEach((box) => {
      if (hiddenIndices.has(box.id)) return;
      const baseColor = classColorMap.get(box.className) ?? BOX_COLORS[0];
      const color = confidenceColor(box.confidence, baseColor);
      if (showMask && box.maskPolygon && box.maskPolygon.length >= 3) {
        drawPolygon(context, box.maskPolygon, view.offsetX, view.offsetY, scale, color);
      }
      if (showBBox) {
        if (box.angle != null) {
          drawObb(context, obbScreenCorners(box), color, box.className, false);
        } else {
          const rect = boxRect(box);
          drawRect(context, rect.x, rect.y, rect.w, rect.h, color, box.className, false);
        }
      }
      if (showBBox && box.keypoints?.length) {
        drawKeypoints(context, box.keypoints, toScreen, color, false);
      }
    });

    if (selectedBox && !hiddenIndices.has(selectedBox.id) && showBBox) {
      const baseColor = classColorMap.get(selectedBox.className) ?? BOX_COLORS[0];
      const color = confidenceColor(selectedBox.confidence, baseColor);
      if (selectedBox.angle != null) {
        drawObb(context, obbScreenCorners(selectedBox), color, selectedBox.className, true);
      } else {
        const rect = boxRect(selectedBox);
        drawRect(context, rect.x, rect.y, rect.w, rect.h, color, selectedBox.className, true);
      }
      if (selectedBox.keypoints?.length) {
        drawKeypoints(context, selectedBox.keypoints, toScreen, color, true, mode === "keypoint");
      }
      if (mode === "view" || mode === "keypoint") {
        drawHandles(context, selectedBox, handlePoint, color);
      }
    }

    if (
      selectedBox &&
      !hiddenIndices.has(selectedBox.id) &&
      mode === "view" &&
      showMask &&
      selectedBox.maskPolygon &&
      selectedBox.maskPolygon.length >= 3
    ) {
      const baseColor = classColorMap.get(selectedBox.className) ?? BOX_COLORS[0];
      drawVertices(context, selectedBox.maskPolygon, toScreen, baseColor);
    }

    if (draftBox) {
      const baseColor = classColorMap.get(draftBox.className) ?? BOX_COLORS[0];
      if (showMask && draftBox.maskPolygon && draftBox.maskPolygon.length >= 3) {
        drawPolygon(
          context,
          draftBox.maskPolygon,
          view.offsetX,
          view.offsetY,
          scale,
          baseColor,
        );
      }
      const rect = boxRect(draftBox);
      if (draftBox.angle != null) {
        drawObb(context, obbScreenCorners(draftBox), baseColor, draftBox.className, true);
      } else {
        drawRect(context, rect.x, rect.y, rect.w, rect.h, baseColor, draftBox.className, true);
      }
      if (draftBox.keypoints?.length) {
        drawKeypoints(context, draftBox.keypoints, toScreen, baseColor, true);
      }
      drawHandles(context, draftBox, handlePoint, baseColor);
    }

    if (preview) {
      const rect = boxRect(preview);
      const label = t("canvas.drawSize", {
        w: Math.round(Math.abs(preview.x2 - preview.x1)),
        h: Math.round(Math.abs(preview.y2 - preview.y1)),
      });
      drawRect(context, rect.x, rect.y, rect.w, rect.h, "#FF9800", label, false);
    }

    if (mode === "polygon" && polygonPoints.length > 0) {
      const points = polygonPoints.map(toScreen);
      context.save();
      context.strokeStyle = "#F97316";
      context.lineWidth = 2;
      context.beginPath();
      context.moveTo(points[0].x, points[0].y);
      for (let index = 1; index < points.length; index += 1) {
        context.lineTo(points[index].x, points[index].y);
      }
      context.stroke();

      const last = points[points.length - 1];
      const cursorPoint = polygonCursor ? toScreen(polygonCursor) : null;
      context.setLineDash([5, 4]);
      context.strokeStyle = "rgba(249, 115, 22, 0.85)";
      context.beginPath();
      context.moveTo(last.x, last.y);
      if (cursorPoint) {
        context.lineTo(cursorPoint.x, cursorPoint.y);
        context.lineTo(points[0].x, points[0].y);
      } else {
        context.lineTo(points[0].x, points[0].y);
      }
      context.stroke();
      context.setLineDash([]);

      context.fillStyle = "#F97316";
      for (const point of points) {
        context.beginPath();
        context.arc(point.x, point.y, 4, 0, Math.PI * 2);
        context.fill();
      }
      context.fillStyle = "#fff";
      context.beginPath();
      context.arc(points[0].x, points[0].y, 2, 0, Math.PI * 2);
      context.fill();
      context.restore();
    }

    if (mode === "draw" && cursorPos) {
      const screenX = view.offsetX + cursorPos.x * scale;
      const screenY = view.offsetY + cursorPos.y * scale;
      context.save();
      context.strokeStyle = "rgba(249, 115, 22, 0.75)";
      context.lineWidth = 1;
      context.setLineDash([4, 4]);
      context.beginPath();
      context.moveTo(0, screenY);
      context.lineTo(viewport.width, screenY);
      context.moveTo(screenX, 0);
      context.lineTo(screenX, viewport.height);
      context.stroke();
      context.setLineDash([]);
      context.fillStyle = "rgba(249, 115, 22, 0.9)";
      context.beginPath();
      context.arc(screenX, screenY, 3, 0, Math.PI * 2);
      context.fill();
      context.restore();
    }

    if (mode === "keypoint" && cursorPos && selectedBox) {
      const screenPoint = toScreen(cursorPos);
      context.save();
      context.strokeStyle = "rgba(249, 115, 22, 0.9)";
      context.lineWidth = 1;
      context.beginPath();
      context.arc(screenPoint.x, screenPoint.y, 5, 0, Math.PI * 2);
      context.stroke();
      context.restore();
    }
  }, [
    actualH,
    actualW,
    boxRect,
    boxes,
    classColorMap,
    cursorPos,
    draftBox,
    handlePoint,
    hiddenIndices,
    imageReady,
    mode,
    obbScreenCorners,
    polygonCursor,
    polygonPoints,
    preview,
    scale,
    selectedBox,
    showBBox,
    showMask,
    showOriginal,
    t,
    toScreen,
    view.offsetX,
    view.offsetY,
    viewport.height,
    viewport.width,
  ]);

  useEffect(() => {
    redraw();
  }, [redraw]);

  const zoomPercent = Math.round(scale * 100);

  return (
    <div>
      {/* Toolbar */}
      <div className="flex flex-wrap items-center gap-3 mb-2">
        <label className="flex items-center gap-1 text-xs cursor-pointer">
          <input
            type="radio"
            name="canvas-mode"
            checked={mode === "view"}
            onChange={() => handleModeChange("view")}
            className="h-3 w-3"
          />
          {t("common.view")}
        </label>
        <label className="flex items-center gap-1 text-xs cursor-pointer">
          <input
            type="radio"
            name="canvas-mode"
            checked={mode === "draw"}
            onChange={() => handleModeChange("draw")}
            className="h-3 w-3"
          />
          {t("common.draw")}
        </label>
        {onDrawPolygon && (
          <label className="flex items-center gap-1 text-xs cursor-pointer">
            <input
              type="radio"
              name="canvas-mode"
              checked={mode === "polygon"}
              onChange={() => handleModeChange("polygon")}
              className="h-3 w-3"
            />
            {t("canvas.polygon")}
          </label>
        )}
        <label className="flex items-center gap-1 text-xs cursor-pointer">
          <input
            type="radio"
            name="canvas-mode"
            checked={mode === "keypoint"}
            onChange={() => handleModeChange("keypoint")}
            className="h-3 w-3"
          />
          {t("canvas.keypoint")}
        </label>
        <span className="text-gray-300">|</span>
        <label className="flex items-center gap-1 text-xs cursor-pointer">
          <input
            type="checkbox"
            checked={showBBox}
            onChange={(event) => setShowBBox(event.target.checked)}
            className="h-3 w-3 rounded"
          />
          {t("common.bbox")}
        </label>
        <label className="flex items-center gap-1 text-xs cursor-pointer">
          <input
            type="checkbox"
            checked={showMask}
            onChange={(event) => setShowMask(event.target.checked)}
            className="h-3 w-3 rounded"
          />
          {t("common.mask")}
        </label>

        <div className="ml-auto flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={fitToWindow}
            className="rounded border border-gray-300 px-2 py-1 text-[11px] text-gray-600 transition-colors hover:bg-gray-100"
            title={t("canvas.fit")}
          >
            {t("canvas.fit")}
          </button>
          <button
            type="button"
            onClick={setActualSize}
            className="rounded border border-gray-300 px-2 py-1 text-[11px] text-gray-600 transition-colors hover:bg-gray-100"
            title={t("canvas.actualSize")}
          >
            {t("canvas.actualSize")}
          </button>
          <button
            type="button"
            onClick={() => zoomAt(1 / 1.25)}
            className="rounded border border-gray-300 px-2 py-1 text-[11px] text-gray-600 transition-colors hover:bg-gray-100"
            title={t("canvas.zoomOut")}
            aria-label={t("canvas.zoomOut")}
          >
            −
          </button>
          <span className="min-w-10 text-center font-mono text-[11px] text-gray-500">
            {zoomPercent}%
          </span>
          <button
            type="button"
            onClick={() => zoomAt(1.25)}
            className="rounded border border-gray-300 px-2 py-1 text-[11px] text-gray-600 transition-colors hover:bg-gray-100"
            title={t("canvas.zoomIn")}
            aria-label={t("canvas.zoomIn")}
          >
            +
          </button>
          <button
            type="button"
            onClick={() => setComparePinned((current) => !current)}
            className={`rounded border px-2 py-1 text-[11px] transition-colors ${
              comparePinned
                ? "border-orange-400 bg-orange-50 text-orange-600"
                : "border-gray-300 text-gray-600 hover:bg-gray-100"
            }`}
            title={t("canvas.compareOriginal")}
          >
            {t("canvas.compareOriginal")}
          </button>
          {onSave && (
            <button
              type="button"
              onClick={onSave}
              className="rounded border border-green-300 px-2 py-1 text-[11px] text-green-600 transition-colors hover:bg-green-50"
            >
              {t("common.save")}
            </button>
          )}
          {onShowHelp && (
            <button
              type="button"
              onClick={onShowHelp}
              className="rounded border border-gray-300 px-2 py-1 text-[11px] text-gray-600 transition-colors hover:bg-gray-100"
              title={t("canvas.help")}
              aria-label={t("canvas.help")}
            >
              ?
            </button>
          )}
        </div>

        {mode === "polygon" ? (
          <span className="w-full text-xs text-orange-500">{t("canvas.polygonHint")}</span>
        ) : mode === "draw" ? (
          <span className="w-full text-xs text-orange-500">{t("canvas.drawHint")}</span>
        ) : mode === "keypoint" ? (
          <span className="w-full text-xs text-orange-500">{t("canvas.keypointHint")}</span>
        ) : (
          <span className="w-full text-xs text-gray-400">{t("canvas.viewHint")}</span>
        )}
      </div>

      <div ref={containerRef} className="relative w-full overflow-hidden rounded-lg bg-gray-100">
        <canvas
          ref={canvasRef}
          tabIndex={0}
          aria-label={t("canvas.ariaLabel")}
          onPointerEnter={() => {
            pointerInsideRef.current = true;
          }}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={(event) => finishInteraction(event, true)}
          onPointerCancel={(event) => finishInteraction(event, false)}
          onPointerLeave={onPointerLeave}
          onDoubleClick={onDoubleClick}
          onKeyDown={onCanvasKeyDown}
          onContextMenu={(event) => event.preventDefault()}
          className="block touch-none select-none outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
          style={{
            width: viewport.width > 0 ? `${viewport.width}px` : "100%",
            height: `${viewport.height || CANVAS_MAX_H}px`,
            cursor,
          }}
        />

        {cursorPos && !showOriginal && (
          <div className="pointer-events-none absolute left-2 top-2 rounded bg-black/65 px-2 py-0.5 font-mono text-[11px] text-white">
            {t("canvas.cursorPosition", {
              x: Math.round(cursorPos.x),
              y: Math.round(cursorPos.y),
            })}
          </div>
        )}
        {showOriginal && (
          <div className="pointer-events-none absolute left-2 top-2 rounded bg-black/65 px-2 py-0.5 text-[11px] text-white">
            {t("canvas.comparing")}
          </div>
        )}
        <div className="pointer-events-none absolute bottom-2 right-2 rounded bg-black/55 px-2 py-0.5 font-mono text-[11px] text-white">
          {zoomPercent}%
        </div>
      </div>
    </div>
  );
}

// ── Helpers ─────────────────────────────────────

function confidenceColor(conf: number | null | undefined, baseColor: string): string {
  if (conf == null) return baseColor;
  if (conf >= 0.8) return baseColor;
  if (conf >= 0.5) return "#F59E0B";
  return "#EF4444";
}

function polygonBBox(points: Point[]): { x1: number; y1: number; x2: number; y2: number } {
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  return {
    x1: Math.min(...xs),
    y1: Math.min(...ys),
    x2: Math.max(...xs),
    y2: Math.max(...ys),
  };
}

function transformPolygon(origin: BBox, next: BoxPatch): number[][] | undefined {
  const polygon = origin.maskPolygon;
  if (!polygon || polygon.length < 3) return undefined;
  const originWidth = origin.x2 - origin.x1 || 1;
  const originHeight = origin.y2 - origin.y1 || 1;
  const scaleX = (next.x2 - next.x1) / originWidth;
  const scaleY = (next.y2 - next.y1) / originHeight;
  return polygon.map(([x, y]) => [
    Math.round(next.x1 + (x - origin.x1) * scaleX),
    Math.round(next.y1 + (y - origin.y1) * scaleY),
  ]);
}

function drawVertices(
  ctx: CanvasRenderingContext2D,
  polygon: number[][],
  toScreen: (point: Point) => Point,
  color: string,
) {
  ctx.save();
  for (const [x, y] of polygon) {
    const point = toScreen({ x, y });
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(point.x, point.y, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

function drawPolygon(
  ctx: CanvasRenderingContext2D,
  polygon: number[][],
  offsetX: number,
  offsetY: number,
  scale: number,
  color: string,
) {
  if (polygon.length < 3) return;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(offsetX + polygon[0][0] * scale, offsetY + polygon[0][1] * scale);
  for (let index = 1; index < polygon.length; index += 1) {
    ctx.lineTo(offsetX + polygon[index][0] * scale, offsetY + polygon[index][1] * scale);
  }
  ctx.closePath();
  ctx.fillStyle = `${color}30`;
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();
}

function drawRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  color: string,
  label: string,
  selected: boolean,
) {
  ctx.save();
  if (selected) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    ctx.lineWidth = 4;
    ctx.strokeRect(x, y, width, height);
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = selected ? 2.5 : 2;
  ctx.strokeRect(x, y, width, height);

  if (label) {
    ctx.font = "12px system-ui, sans-serif";
    const textWidth = ctx.measureText(label).width + 8;
    const labelY = y < 18 ? y + 2 : y - 18;
    const textY = y < 18 ? y + 14 : y - 6;
    ctx.fillStyle = color;
    ctx.fillRect(x, labelY, textWidth, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, x + 4, textY);
  }
  ctx.restore();
}

function drawHandles(
  ctx: CanvasRenderingContext2D,
  box: BBox,
  handlePoint: (box: BBox, handle: Handle) => Point,
  color: string,
) {
  ctx.save();
  for (const handle of HANDLES) {
    const point = handlePoint(box, handle);
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.fillRect(
      point.x - HANDLE_SIZE / 2,
      point.y - HANDLE_SIZE / 2,
      HANDLE_SIZE,
      HANDLE_SIZE,
    );
    ctx.strokeRect(
      point.x - HANDLE_SIZE / 2,
      point.y - HANDLE_SIZE / 2,
      HANDLE_SIZE,
      HANDLE_SIZE,
    );
  }
  if (box.angle != null) {
    const point = handlePoint(box, "rotate");
    ctx.beginPath();
    ctx.arc(point.x, point.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(point.x, point.y, 2, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }
  ctx.restore();
}

function drawObb(
  ctx: CanvasRenderingContext2D,
  corners: Point[],
  color: string,
  label: string,
  selected: boolean,
) {
  if (corners.length < 4) return;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(corners[0].x, corners[0].y);
  for (let index = 1; index < corners.length; index += 1) {
    ctx.lineTo(corners[index].x, corners[index].y);
  }
  ctx.closePath();
  ctx.fillStyle = `${color}22`;
  ctx.fill();
  if (selected) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
    ctx.lineWidth = 4;
    ctx.stroke();
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = selected ? 2.5 : 2;
  ctx.stroke();

  if (label) {
    const top = corners.reduce((best, point) => (point.y < best.y ? point : best), corners[0]);
    ctx.font = "12px system-ui, sans-serif";
    const textWidth = ctx.measureText(label).width + 8;
    const labelY = Math.max(0, top.y - 18);
    ctx.fillStyle = color;
    ctx.fillRect(top.x, labelY, textWidth, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, top.x + 4, labelY + 13);
  }
  ctx.restore();
}

function drawKeypoints(
  ctx: CanvasRenderingContext2D,
  keypoints: number[][],
  toScreen: (point: Point) => Point,
  color: string,
  selected: boolean,
  editing = false,
) {
  ctx.save();
  const visible = (point: number[]) =>
    Boolean(point) && ((point[2] ?? 2) > 0 || point[0] !== 0 || point[1] !== 0);

  if (keypoints.length === 17) {
    ctx.strokeStyle = `${color}cc`;
    ctx.lineWidth = selected ? 2 : 1.2;
    for (const [start, end] of COCO_SKELETON) {
      if (!visible(keypoints[start]) || !visible(keypoints[end])) continue;
      const a = toScreen({ x: keypoints[start][0], y: keypoints[start][1] });
      const b = toScreen({ x: keypoints[end][0], y: keypoints[end][1] });
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
  }

  keypoints.forEach((point) => {
    if (!visible(point)) return;
    const screen = toScreen({ x: point[0], y: point[1] });
    const occluded = (point[2] ?? 2) === 1;
    ctx.beginPath();
    ctx.arc(screen.x, screen.y, selected || editing ? 5 : 3.5, 0, Math.PI * 2);
    ctx.fillStyle = occluded ? "#9CA3AF" : "#ffffff";
    ctx.fill();
    ctx.strokeStyle = occluded ? "#6B7280" : color;
    ctx.lineWidth = selected || editing ? 2 : 1.2;
    ctx.stroke();
  });
  ctx.restore();
}
