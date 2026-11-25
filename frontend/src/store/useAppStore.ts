import { create } from "zustand";
import type { FilterMode } from "@/lib/filterBoxes";

interface AppState {
  // Project context
  currentProjectId: string | null;
  setCurrentProjectId: (id: string | null) => void;

  // Runtime config
  annotationOnly: boolean;
  setAnnotationOnly: (v: boolean) => void;
  gpuAvailable: boolean;
  setGpuAvailable: (v: boolean) => void;
  configLoaded: boolean;
  setConfigLoaded: (v: boolean) => void;
  devicePreference: string;
  setDevicePreference: (v: string) => void;
  activeDevice: string;
  setActiveDevice: (v: string) => void;
  availableDevices: string[];
  setAvailableDevices: (v: string[]) => void;
  rocm: boolean;
  setRocm: (v: boolean) => void;
  gpuName: string;
  setGpuName: (v: string) => void;

  // Model Config
  appMode: "annotate" | "validate";
  setAppMode: (mode: "annotate" | "validate") => void;
  useVlm: boolean;
  setUseVlm: (v: boolean) => void;
  detectionModel: "jev" | "vlm" | "locate_anything" | "modelscope" | "yolo";
  setDetectionModel: (
    model: "jev" | "vlm" | "locate_anything" | "modelscope" | "yolo",
  ) => void;
  useSam2: boolean;
  setUseSam2: (v: boolean) => void;
  useSam3: boolean;
  setUseSam3: (v: boolean) => void;
  useSam3Seg: boolean;
  setUseSam3Seg: (v: boolean) => void;
  sam3Threshold: number;
  setSam3Threshold: (v: number) => void;
  sam3MaskThreshold: number;
  setSam3MaskThreshold: (v: number) => void;
  sam2ScoreThreshold: number;
  setSam2ScoreThreshold: (v: number) => void;
  sam3Text: string;
  setSam3Text: (v: string) => void;
  extraState: string;
  setExtraState: (v: string) => void;
  extraInstructions: string;
  setExtraInstructions: (v: string) => void;
  promptTemplates: Record<string, string>;
  setPromptTemplate: (flavor: string, value: string) => void;
  categoryInstructions: Record<string, string>;
  setCategoryInstructions: (
    value: Record<string, string> | ((prev: Record<string, string>) => Record<string, string>),
  ) => void;
  annotationConcurrency: number;
  setAnnotationConcurrency: (v: number) => void;
  disableThinking: boolean;
  setDisableThinking: (v: boolean) => void;

  // Upload State
  inputMode: "image" | "video";
  setInputMode: (mode: "image" | "video") => void;
  files: File[];
  setFiles: (files: File[]) => void;
  previewUrl: string | null;
  setPreviewUrl: (url: string | null) => void;
  categories: string[];
  setCategories: (categories: string[]) => void;

  // Annotation State
  canvasMode: import("@/types").CanvasMode;
  setCanvasMode: (mode: import("@/types").CanvasMode) => void;
  drawCategory: string;
  setDrawCategory: (cat: string) => void;
  hiddenIndices: Set<string>;
  setHiddenIndices: (indices: Set<string> | ((prev: Set<string>) => Set<string>)) => void;
  filterMode: FilterMode;
  setFilterMode: (mode: FilterMode) => void;
  nmsIou: number;
  setNmsIou: (iou: number) => void;

  // Yolo Validation State
  validateModelSource: "trained" | "upload";
  setValidateModelSource: (source: "trained" | "upload") => void;
  selectedTrainedJobId: string | null;
  setSelectedTrainedJobId: (id: string | null) => void;
  validateVideoId: string | null;
  setValidateVideoId: (id: string | null) => void;
  validateRunKey: number;
  setValidateRunKey: (key: number | ((prev: number) => number)) => void;
  externalModelFile: File | null;
  setExternalModelFile: (file: File | null) => void;
  validateConf: number;
  setValidateConf: (conf: number) => void;
  validateIou: number;
  setValidateIou: (iou: number) => void;

  // YOLO Pre-annotation State
  yoloModelSource: "trained" | "upload";
  setYoloModelSource: (source: "trained" | "upload") => void;
  yoloJobId: string | null;
  setYoloJobId: (id: string | null) => void;
  yoloToken: string | null;
  setYoloToken: (token: string | null) => void;
  yoloUploadedName: string | null;
  setYoloUploadedName: (name: string | null) => void;
  yoloConf: number;
  setYoloConf: (conf: number) => void;
  yoloIou: number;
  setYoloIou: (iou: number) => void;

  // Shared Detection State
  result: import("@/types").Detection | null;
  setResult: (result: import("@/types").Detection | null) => void;
  batchResults: import("@/types").Detection[];
  setBatchResults: (results: import("@/types").Detection[] | ((prev: import("@/types").Detection[]) => import("@/types").Detection[])) => void;

  // Training State
  isTraining: boolean;
  setIsTraining: (v: boolean) => void;
}

const storedConcurrency = Number(
  typeof window === "undefined" ? "" : window.localStorage.getItem("annotationConcurrency"),
);
const initialConcurrency = Number.isFinite(storedConcurrency) && storedConcurrency > 0
  ? Math.min(8, Math.max(1, Math.round(storedConcurrency)))
  : 2;
const initialDisableThinking = typeof window === "undefined"
  ? true
  : window.localStorage.getItem("disableThinking") !== "0";

export const useAppStore = create<AppState>((set) => ({
  // Project context
  currentProjectId: null,
  setCurrentProjectId: (currentProjectId) => set({ currentProjectId }),

  // Runtime config
  annotationOnly: false,
  setAnnotationOnly: (annotationOnly) => set({ annotationOnly }),
  gpuAvailable: true,
  setGpuAvailable: (gpuAvailable) => set({ gpuAvailable }),
  configLoaded: false,
  setConfigLoaded: (configLoaded) => set({ configLoaded }),
  devicePreference: "auto",
  setDevicePreference: (devicePreference) => set({ devicePreference }),
  activeDevice: "cpu",
  setActiveDevice: (activeDevice) => set({ activeDevice }),
  availableDevices: ["cpu"],
  setAvailableDevices: (availableDevices) => set({ availableDevices }),
  rocm: false,
  setRocm: (rocm) => set({ rocm }),
  gpuName: "",
  setGpuName: (gpuName) => set({ gpuName }),

  // Model Config
  appMode: "annotate",
  setAppMode: (mode) => set({ appMode: mode }),
  useVlm: false,
  setUseVlm: (useVlm) => set({ useVlm }),
  detectionModel: "jev",
  setDetectionModel: (detectionModel) => set({ detectionModel }),
  useSam2: false,
  setUseSam2: (useSam2) => set({ useSam2 }),
  useSam3: false,
  setUseSam3: (useSam3) => set({ useSam3 }),
  useSam3Seg: true,
  setUseSam3Seg: (useSam3Seg) => set({ useSam3Seg }),
  sam3Threshold: 0.5,
  setSam3Threshold: (sam3Threshold) => set({ sam3Threshold }),
  sam3MaskThreshold: 0.5,
  setSam3MaskThreshold: (sam3MaskThreshold) => set({ sam3MaskThreshold }),
  sam2ScoreThreshold: 0.0,
  setSam2ScoreThreshold: (sam2ScoreThreshold) => set({ sam2ScoreThreshold }),
  sam3Text: "",
  setSam3Text: (sam3Text) => set({ sam3Text }),
  extraState: "",
  setExtraState: (extraState) => set({ extraState }),
  extraInstructions: "",
  setExtraInstructions: (extraInstructions) => set({ extraInstructions }),
  promptTemplates: {},
  setPromptTemplate: (flavor, value) =>
    set((state) => ({
      promptTemplates: { ...state.promptTemplates, [flavor]: value },
    })),
  categoryInstructions: {},
  setCategoryInstructions: (value) =>
    set((state) => ({
      categoryInstructions:
        typeof value === "function" ? value(state.categoryInstructions) : value,
    })),
  annotationConcurrency: initialConcurrency,
  setAnnotationConcurrency: (value) => {
    const next = Math.min(8, Math.max(1, Math.round(value) || 1));
    window.localStorage.setItem("annotationConcurrency", String(next));
    set({ annotationConcurrency: next });
  },
  disableThinking: initialDisableThinking,
  setDisableThinking: (value) => {
    window.localStorage.setItem("disableThinking", value ? "1" : "0");
    set({ disableThinking: value });
  },

  // Upload State
  inputMode: "image",
  setInputMode: (inputMode) => set({ inputMode }),
  files: [],
  setFiles: (files) => set({ files }),
  previewUrl: null,
  setPreviewUrl: (previewUrl) => set({ previewUrl }),
  categories: [],
  setCategories: (categories) => set({ categories }),

  // Annotation State
  canvasMode: "view",
  setCanvasMode: (canvasMode) => set({ canvasMode }),
  drawCategory: "",
  setDrawCategory: (drawCategory) => set({ drawCategory }),
  hiddenIndices: new Set(),
  setHiddenIndices: (updater) =>
    set((state) => ({
      hiddenIndices: typeof updater === "function" ? updater(state.hiddenIndices) : updater,
    })),
  filterMode: "all",
  setFilterMode: (filterMode) => set({ filterMode }),
  nmsIou: 0.5,
  setNmsIou: (nmsIou) => set({ nmsIou }),

  // Yolo Validation State
  validateModelSource: "trained",
  setValidateModelSource: (validateModelSource) => set({ validateModelSource }),
  selectedTrainedJobId: null,
  setSelectedTrainedJobId: (selectedTrainedJobId) => set({ selectedTrainedJobId }),
  validateVideoId: null,
  setValidateVideoId: (validateVideoId) => set({ validateVideoId }),
  validateRunKey: 0,
  setValidateRunKey: (updater) =>
    set((state) => ({
      validateRunKey: typeof updater === "function" ? updater(state.validateRunKey) : updater,
    })),
  externalModelFile: null,
  setExternalModelFile: (externalModelFile) => set({ externalModelFile }),
  validateConf: 0.25,
  setValidateConf: (validateConf) => set({ validateConf }),
  validateIou: 0.7,
  setValidateIou: (validateIou) => set({ validateIou }),

  // YOLO Pre-annotation State
  yoloModelSource: "trained",
  setYoloModelSource: (yoloModelSource) => set({ yoloModelSource }),
  yoloJobId: null,
  setYoloJobId: (yoloJobId) => set({ yoloJobId }),
  yoloToken: null,
  setYoloToken: (yoloToken) => set({ yoloToken }),
  yoloUploadedName: null,
  setYoloUploadedName: (yoloUploadedName) => set({ yoloUploadedName }),
  yoloConf: 0.25,
  setYoloConf: (yoloConf) => set({ yoloConf }),
  yoloIou: 0.45,
  setYoloIou: (yoloIou) => set({ yoloIou }),

  // Shared Detection State
  result: null,
  setResult: (result) => set({ result }),
  batchResults: [],
  setBatchResults: (updater) =>
    set((state) => ({
      batchResults: typeof updater === "function" ? updater(state.batchResults) : updater,
    })),

  // Training State
  isTraining: false,
  setIsTraining: (isTraining) => set({ isTraining }),
}));
