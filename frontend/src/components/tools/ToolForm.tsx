import { ArrowLeft, Loader2, Play, RotateCcw } from "lucide-react";
import { useState } from "react";
import type { FormEvent } from "react";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";

import { ArtifactField } from "@/components/tools/ArtifactField";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { apiErrorMessage } from "@/lib/errors";
import { runTool } from "@/services/toolsApi";
import type { Job, Tool, ToolParam, ToolParamOption, ToolParams } from "@/types/tools";

type FormValue = string | boolean;
type FormValues = Record<string, FormValue>;
type FormErrors = Record<string, string>;

const PARAM_FALLBACK_OPTIONS: Record<string, string[]> = {
  providers: [
    "CPUExecutionProvider",
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
    "OpenVINOExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
  ],
  ratios: ["0.7,0.2,0.1", "0.8,0.2", "0.9,0.1"],
  input_size: ["320x320", "416x416", "512x512", "640x640", "768x768", "1024x1024"],
  mean: ["0,0,0", "123.675,116.28,103.53"],
  std: ["255,255,255", "58.395,57.12,57.375"],
  output_layout: ["1x84x8400", "1x85x8400", "1x6x8400", "1x5x8400"],
};

function paramOptions(param: ToolParam): ToolParamOption[] {
  return (param.options ?? []).map((option) =>
    typeof option === "string" ? { value: option, label: option } : option,
  );
}

function initialValues(tool: Tool): FormValues {
  return Object.fromEntries(
    tool.params.map((param) => {
      if (param.type === "boolean") return [param.name, Boolean(param.default)];
      return [param.name, param.default == null ? "" : String(param.default)];
    }),
  );
}

export function ToolForm({
  tool,
  onBack,
  onSubmitted,
}: {
  tool: Tool;
  onBack?: () => void;
  onSubmitted?: (job: Job) => void;
}) {
  const { t } = useTranslation();
  const [values, setValues] = useState<FormValues>(() => initialValues(tool));
  const [errors, setErrors] = useState<FormErrors>({});
  const [submitting, setSubmitting] = useState(false);

  const setValue = (name: string, value: FormValue) => {
    setValues((current) => ({ ...current, [name]: value }));
    setErrors((current) => {
      if (!current[name]) return current;
      const next = { ...current };
      delete next[name];
      return next;
    });
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const nextErrors: FormErrors = {};
    const params: ToolParams = {};

    tool.params.forEach((param) => {
      const raw = values[param.name];
      if (param.type === "boolean") {
        params[param.name] = Boolean(raw);
        return;
      }
      const text = String(raw ?? "").trim();
      if (!text) {
        if (param.required) nextErrors[param.name] = t("tools.form.required");
        else if (param.type !== "number") params[param.name] = "";
        return;
      }
      if (param.type === "number") {
        const number = Number(text);
        if (!Number.isFinite(number)) {
          nextErrors[param.name] = t("tools.form.invalidNumber");
          return;
        }
        params[param.name] = number;
        return;
      }
      params[param.name] = text;
    });

    if (Object.keys(nextErrors).length > 0) {
      setErrors(nextErrors);
      return;
    }

    setSubmitting(true);
    try {
      const job = await runTool(tool.name, params);
      toast.success(t("tools.form.runStarted", { title: job.title || tool.title }));
      setErrors({});
      onSubmitted?.(job);
    } catch (error) {
      toast.error(apiErrorMessage(error, t("tools.form.runFailed")));
    } finally {
      setSubmitting(false);
    }
  };

  const reset = () => {
    setValues(initialValues(tool));
    setErrors({});
  };

  return (
    <Card>
      <CardHeader className="flex-row items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="mb-2 flex flex-wrap items-center gap-2">
            <Badge variant="secondary">
              {t(`tools.categories.${tool.category}`, { defaultValue: tool.category })}
            </Badge>
            <span className="text-xs text-muted-foreground">{tool.name}</span>
          </div>
          <CardTitle className="text-xl">{tool.title}</CardTitle>
          {tool.description ? <CardDescription className="mt-1">{tool.description}</CardDescription> : null}
        </div>
        {onBack ? (
          <Button type="button" variant="ghost" size="sm" onClick={onBack}>
            <ArrowLeft /> {t("tools.back")}
          </Button>
        ) : null}
      </CardHeader>

      <CardContent>
        <form className="grid gap-5" onSubmit={handleSubmit}>
          {tool.params.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t("tools.form.noParams")}</p>
          ) : (
            tool.params.map((param) => {
              const inputId = `tool-${tool.name}-${param.name}`;
              const error = errors[param.name];
              const required = Boolean(param.required);
              const helpText = param.help || param.description;
              const help = helpText ? <p className="text-xs text-muted-foreground">{helpText}</p> : null;
              const declaredOptions = paramOptions(param);
              const options =
                declaredOptions.length > 0
                  ? declaredOptions
                  : (PARAM_FALLBACK_OPTIONS[param.name] ?? []).map((value) => ({
                      value,
                      label: value,
                    }));
              const forceSelect = param.name === "providers" && options.length > 0;

              if (param.type === "boolean") {
                return (
                  <div key={param.name} className="rounded-lg border border-border bg-muted/20 p-3">
                    <div className="flex items-center justify-between gap-4">
                      <div className="grid gap-1">
                        <Label htmlFor={inputId}>
                          {param.label}
                          {required ? <span className="text-destructive">*</span> : null}
                        </Label>
                        {help}
                      </div>
                      <Switch
                        id={inputId}
                        checked={Boolean(values[param.name])}
                        onCheckedChange={(checked) => setValue(param.name, checked)}
                        disabled={submitting}
                      />
                    </div>
                    {error ? <p className="mt-1 text-xs text-destructive">{error}</p> : null}
                  </div>
                );
              }

              return (
                <div key={param.name} className="grid gap-2">
                  <Label htmlFor={inputId}>
                    {param.label}
                    {required ? <span className="text-destructive">*</span> : null}
                  </Label>
                  {param.type === "textarea" ? (
                    <Textarea
                      id={inputId}
                      value={String(values[param.name] ?? "")}
                      placeholder={param.placeholder ?? undefined}
                      disabled={submitting}
                      onChange={(event) => setValue(param.name, event.target.value)}
                    />
                  ) : param.type === "select" || forceSelect ? (
                    <Select
                      id={inputId}
                      value={String(values[param.name] ?? "")}
                      disabled={submitting}
                      onChange={(event) => setValue(param.name, event.target.value)}
                    >
                      <option value="">{t("tools.form.selectPlaceholder")}</option>
                      {options.map((option) => (
                        <option key={option.value} value={option.value}>
                          {option.label ?? option.value}
                        </option>
                      ))}
                    </Select>
                  ) : param.type === "number" ? (
                    <Input
                      id={inputId}
                      type="number"
                      value={String(values[param.name] ?? "")}
                      placeholder={param.placeholder ?? undefined}
                      min={param.min ?? undefined}
                      max={param.max ?? undefined}
                      step={param.step ?? undefined}
                      disabled={submitting}
                      onChange={(event) => setValue(param.name, event.target.value)}
                    />
                  ) : param.type === "text" && options.length > 0 ? (
                    <>
                      <Input
                        id={inputId}
                        list={`${inputId}-options`}
                        value={String(values[param.name] ?? "")}
                        placeholder={param.placeholder ?? undefined}
                        disabled={submitting}
                        onChange={(event) => setValue(param.name, event.target.value)}
                      />
                      <datalist id={`${inputId}-options`}>
                        {options.map((option) => (
                          <option key={option.value} value={option.value}>
                            {option.label ?? option.value}
                          </option>
                        ))}
                      </datalist>
                    </>
                  ) : param.type === "artifact" ? (
                    <ArtifactField
                      value={String(values[param.name] ?? "")}
                      accept={param.accept}
                      disabled={submitting}
                      onChange={(value) => setValue(param.name, value)}
                    />
                  ) : (
                    <Input
                      id={inputId}
                      value={String(values[param.name] ?? "")}
                      placeholder={param.placeholder ?? undefined}
                      disabled={submitting}
                      onChange={(event) => setValue(param.name, event.target.value)}
                    />
                  )}
                  {help}
                  {error ? <p className="text-xs text-destructive">{error}</p> : null}
                </div>
              );
            })
          )}

          <div className="flex flex-wrap items-center justify-end gap-2 border-t border-border/70 pt-4">
            <Button type="button" variant="ghost" disabled={submitting} onClick={reset}>
              <RotateCcw /> {t("tools.form.reset")}
            </Button>
            <Button type="submit" disabled={submitting}>
              {submitting ? <Loader2 className="animate-spin" /> : <Play />}
              {submitting ? t("tools.form.running") : t("tools.form.run")}
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  );
}
