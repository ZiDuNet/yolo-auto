import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { getPromptDefaults } from "@/services/api";
import { useAppStore } from "@/store/useAppStore";

const FALLBACK_PROMPTS: Record<string, string> = {
  jev: "Is at least one {categories} visible in `image`?\n\nthe most prominent {categories} in `image`\n\nHow many instances of {categories} are visible in `image`?",
  vlm: [
    "You are a precise visual grounding engine.",
    "Detect every visible instance of the requested categories in the image.",
    "Return JSON only, with this exact shape:",
    '{"boxes":[{"label":"category","bbox":[x1,y1,x2,y2],"confidence":0.95}]}',
    "bbox coordinates MUST be normalized integers from 0 to 1000 relative to image width and height.",
    "Use x1,y1 for the top-left corner and x2,y2 for the bottom-right corner.",
    "Allowed labels: {categories}",
    "Use one of the allowed labels verbatim. Do not invent labels.",
    "Include all instances, including small, partially occluded, or overlapping objects.",
    'If nothing is present, return {"boxes":[]}.',
    "Do not output markdown, explanations, or any text outside the JSON object.",
  ].join("\n"),
  locate: "Locate all the instances that matches the following description: {categories}.",
  modelscope: "Locate all the instances that matches the following description: {categories}.",
  sam3: "{categories}",
};

export function JevAdvancedSettings() {
  const { t } = useTranslation();
  const detectionModel = useAppStore((s) => s.detectionModel);
  const useSam3 = useAppStore((s) => s.useSam3);
  const extraState = useAppStore((s) => s.extraState);
  const setExtraState = useAppStore((s) => s.setExtraState);
  const extraInstructions = useAppStore((s) => s.extraInstructions);
  const setExtraInstructions = useAppStore((s) => s.setExtraInstructions);
  const promptTemplates = useAppStore((s) => s.promptTemplates) ?? {};
  const setPromptTemplate = useAppStore((s) => s.setPromptTemplate);
  const sam3Text = useAppStore((s) => s.sam3Text);
  const setSam3Text = useAppStore((s) => s.setSam3Text);
  const categories = useAppStore((s) => s.categories);
  const categoryInstructions = useAppStore((s) => s.categoryInstructions);
  const setCategoryInstructions = useAppStore((s) => s.setCategoryInstructions);
  const perCategory = categoryInstructions ?? {};

  const flavor =
    useSam3
      ? "sam3"
      : detectionModel === "locate_anything"
      ? "locate"
      : detectionModel === "modelscope"
        ? "modelscope"
        : detectionModel === "vlm"
          ? "vlm"
          : "jev";
  const showState = flavor === "jev" || flavor === "vlm";
  const showInstructions = flavor === "jev" || flavor === "vlm";
  const showPerCategory = flavor === "jev";
  const promptDisabled = flavor === "modelscope";
  const isSam3 = flavor === "sam3";
  const promptIsAppendOnly = flavor === "jev";
  const storedPrompt = promptTemplates[flavor] ?? "";
  const { data: defaultPrompts } = useQuery({
    queryKey: ["prompt-defaults"],
    queryFn: getPromptDefaults,
    staleTime: Infinity,
  });
  const defaultPrompt = defaultPrompts?.[flavor] ?? FALLBACK_PROMPTS[flavor] ?? "";
  const promptValue = promptIsAppendOnly
    ? storedPrompt
    : isSam3
      ? sam3Text.trim() || defaultPrompt
      : storedPrompt.trim() || defaultPrompt;
  const promptIsCustom = isSam3 ? Boolean(sam3Text.trim()) : Boolean(storedPrompt.trim());
  const updatePrompt = (value: string) =>
    isSam3 ? setSam3Text(value) : setPromptTemplate(flavor, value);
  const resetPrompt = () => updatePrompt("");
  const sampleCategories = categories.length > 0 ? categories.slice(0, 3) : ["安全帽", "人"];
  const renderedCategories =
    flavor === "vlm"
      ? JSON.stringify(sampleCategories)
      : flavor === "locate"
        ? sampleCategories.join("</c>")
        : flavor === "modelscope"
          ? sampleCategories.join(",")
          : flavor === "sam3"
            ? sampleCategories.join(" ")
            : sampleCategories[0];

  const stateError = useMemo(() => {
    const text = extraState ?? "";
    if (!text.trim()) return "";
    try {
      const value = JSON.parse(text);
      return typeof value === "object" || typeof value === "string"
        ? ""
        : t("jevAdvanced.invalidJson");
    } catch {
      return t("jevAdvanced.invalidJson");
    }
  }, [extraState, t]);

  return (
    <details className="rounded border border-gray-200 bg-gray-50 px-2.5 py-2 text-xs">
      <summary className="cursor-pointer select-none font-medium text-gray-600">
        {flavor === "jev"
          ? t("jevAdvanced.title")
          : t(`advancedPrompt.modes.${flavor}.title`)}
      </summary>
      <p className="mt-2 text-[11px] leading-relaxed text-gray-400">
        {flavor === "jev"
          ? t("jevAdvanced.hint")
          : t(`advancedPrompt.modes.${flavor}.hint`)}
      </p>

      {promptIsAppendOnly && (
        <div className="mt-2 rounded border border-gray-200 bg-white px-2 py-1.5">
          <p className="text-[10px] font-medium text-gray-400">
            {t("advancedPrompt.structuredPreview")}
          </p>
          <pre className="mt-1 whitespace-pre-wrap break-words font-mono text-[10px] leading-relaxed text-gray-500">
            {defaultPrompt}
          </pre>
        </div>
      )}

      <label className="mt-2 block text-[11px] font-medium text-gray-500" htmlFor="prompt-template">
        {t(`advancedPrompt.modes.${flavor}.promptLabel`, t("advancedPrompt.promptLabel"))}
      </label>
      <textarea
        id="prompt-template"
        value={promptValue}
        onChange={(e) => updatePrompt(e.target.value)}
        rows={Math.min(14, Math.max(3, promptValue.split("\n").length + 1))}
        disabled={promptDisabled}
        placeholder={t("advancedPrompt.promptPlaceholder")}
        className="mt-1 w-full resize-y rounded border border-gray-200 bg-white px-2 py-1.5 font-mono text-[11px] text-gray-700 disabled:cursor-not-allowed disabled:bg-gray-100 disabled:text-gray-400"
      />
      <p className="mt-1 text-[10px] leading-relaxed text-gray-400">
        {t("advancedPrompt.promptHint")}
      </p>
      <p className="text-[10px] leading-relaxed text-gray-500">
        {t("advancedPrompt.placeholderExample", { value: renderedCategories })}
      </p>
      {promptIsCustom && (
        <button
          type="button"
          onClick={resetPrompt}
          className="mt-1 text-[10px] text-gray-400 hover:text-primary"
        >
          {t("advancedPrompt.restoreDefault")}
        </button>
      )}

      {showState && (
        <>
          <label className="mt-2 block text-[11px] font-medium text-gray-500" htmlFor="jev-extra-state">
            {t("jevAdvanced.stateLabel")}
          </label>
          <textarea
            id="jev-extra-state"
            value={extraState ?? ""}
            onChange={(e) => setExtraState(e.target.value)}
            rows={3}
            placeholder={t("jevAdvanced.statePlaceholder")}
            className={`mt-1 w-full resize-y rounded border bg-white px-2 py-1.5 font-mono text-[11px] text-gray-700 ${
              stateError ? "border-red-400" : "border-gray-200"
            }`}
          />
          {stateError && <p className="mt-1 text-[10px] text-red-500">{stateError}</p>}
        </>
      )}

      {showInstructions && (
        <>
          <label
            className="mt-2 block text-[11px] font-medium text-gray-500"
            htmlFor="jev-extra-instructions"
          >
            {t("jevAdvanced.instructionsLabel")}
          </label>
          <textarea
            id="jev-extra-instructions"
            value={extraInstructions ?? ""}
            onChange={(e) => setExtraInstructions(e.target.value)}
            rows={2}
            placeholder={t("jevAdvanced.instructionsPlaceholder")}
            className="mt-1 w-full resize-y rounded border border-gray-200 bg-white px-2 py-1.5 text-[11px] text-gray-700"
          />
        </>
      )}

      {showPerCategory && categories.length > 0 && (
        <div className="mt-3 space-y-2">
          <p className="text-[11px] font-medium text-gray-500">
            {t("jevAdvanced.perCategoryLabel")}
          </p>
          {categories.map((category) => (
            <div key={category}>
              <label
                className="block truncate text-[10px] text-gray-400"
                htmlFor={`jev-cat-${category}`}
              >
                {category}
              </label>
              <textarea
                id={`jev-cat-${category}`}
                value={perCategory[category] ?? ""}
                onChange={(e) =>
                  setCategoryInstructions((prev) => ({
                    ...prev,
                    [category]: e.target.value,
                  }))
                }
                rows={2}
                placeholder={t("jevAdvanced.perCategoryPlaceholder")}
                className="mt-0.5 w-full resize-y rounded border border-gray-200 bg-white px-2 py-1.5 text-[11px] text-gray-700"
              />
            </div>
          ))}
        </div>
      )}

      {(promptIsCustom ||
        extraState ||
        extraInstructions ||
        Object.values(perCategory).some(Boolean)) && (
        <button
          type="button"
          onClick={() => {
            resetPrompt();
            setExtraState("");
            setExtraInstructions("");
            setCategoryInstructions({});
          }}
          className="mt-2 text-[10px] text-gray-400 hover:text-red-500"
        >
          {t("jevAdvanced.clear")}
        </button>
      )}
    </details>
  );
}
