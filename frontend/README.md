# ChaoXi Foundry Frontend

React + TypeScript + Vite frontend for the ChaoXi Foundry (潮汐·铸模) auto-labeling and YOLO training workflow.

## Requirements

Use Node.js 22 or newer.

The app uses Vite/Rolldown native bindings. Reinstall dependencies if `node_modules` was installed with a different Node architecture.

## Scripts

```bash
corepack enable
pnpm install
pnpm dev
pnpm run lint
pnpm run build
```

## Key Areas

- `src/pages/ProjectsPage.tsx` - multi-project workspace cards and project creation.
- `src/pages/ProjectDetailPage.tsx` - project-scoped annotation, review, dataset, training, and model tabs.
- `src/pages/Home.tsx` - annotation workspace for upload, detection, filtering, history, training, and validation.
- `src/components/project/` - project review, dataset, training, and model panels.
- `src/components/Layout/index.tsx` - AutoLaya-style app shell with project, review, dataset, model, and settings navigation.
- `src/components/DetectionCanvas.tsx` - image preview, bounding-box rendering, and manual drawing.
- `src/components/DetectionResult.tsx` - result actions, YOLO export, batch thumbnails, and validation-safe controls.
- `src/components/ResultTable.tsx` - box table, visibility toggles, and delete actions.
- `src/components/DeviceSelector.tsx` - runtime CPU / CUDA / MPS / ROCm device switching.
- `src/components/JevAdvancedSettings.tsx` - optional extra Jev state, global instructions, and per-category instructions.
- `src/components/ModelDownloadButton.tsx` - pull and initialize VLM / SAM2 / SAM3 models from the UI.
- `src/components/AnnotationExportPanel.tsx` - annotation-only mode export panel.
- `src/hooks/useDetection.ts` - detection list and mutation hooks.
- `src/hooks/useBatchDetection.ts` - serial batch detection flow.
- `src/hooks/useYoloValidation.ts` - trained-model validation mode.
- `src/lib/filterBoxes.ts` - frontend All / Best / NMS box filtering.
- `src/lib/yoloExport.ts` - browser-side single-image YOLO `.txt` export.
- `src/services/api.ts` - typed API helper layer.

## Behavior Notes

- Detection records now expose `categories` as an array, not a JSON string.
- Filter modes are `all`, `best`, and `nms`; saved filter settings are persisted by the backend and used by export/training.
- Box visibility is temporary UI state keyed by `box.id`.
- Validation results use temporary ids and do not call backend-only persistence or zip export actions.
