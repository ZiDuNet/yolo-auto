import { useState } from "react";
import {
  CheckCircle2,
  Cloud,
  HardDrive,
  KeyRound,
  Loader2,
  PlugZap,
  PowerOff,
  RefreshCw,
  Save,
  Server,
  ShieldCheck,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { apiErrorMessage } from "@/lib/errors";
import {
  discoverProviderModels,
  getProviderSettings,
  saveProviderSettings,
  testProviderConnection,
  type ProviderId,
  type ProviderMode,
  type ProviderModel,
  type ProviderProfile,
} from "@/services/api";

type ProviderGroup = "jev" | "vlm" | "locate";

const PROVIDER_DEFAULTS: Record<ProviderId, { baseUrl: string; model: string }> = {
  typesafe: { baseUrl: "https://jevmodel.org", model: "jev-1.14.0" },
  openrouter: { baseUrl: "https://openrouter.ai", model: "~typesafe/jev-latest" },
  openai_compat: { baseUrl: "", model: "" },
  locate_anything: { baseUrl: "", model: "nvidia/LocateAnything-3B" },
  modelscope: {
    baseUrl: "https://studio-nv-community-locateanything.api-inference.modelscope.net",
    model: "locateanything-3b",
  },
};

const GROUP_PROVIDERS: Record<ProviderGroup, ProviderId[]> = {
  jev: ["typesafe", "openrouter"],
  vlm: ["openai_compat"],
  locate: ["locate_anything", "modelscope"],
};

interface ProviderFormProps {
  group: ProviderGroup;
  provider: ProviderId;
  profile?: ProviderProfile;
  onProviderChange: (provider: ProviderId) => void;
}

function ProviderForm({
  group,
  provider,
  profile,
  onProviderChange,
}: ProviderFormProps) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const defaults = PROVIDER_DEFAULTS[provider];
  const [baseUrl, setBaseUrl] = useState(profile?.baseUrl ?? defaults.baseUrl);
  const [apiKey, setApiKey] = useState("");
  const [model, setModel] = useState(profile?.model ?? defaults.model);
  const [mode, setMode] = useState<ProviderMode>(profile?.mode ?? "api");
  const [models, setModels] = useState<ProviderModel[]>([]);
  const [status, setStatus] = useState<{ kind: "success" | "error"; text: string } | null>(null);

  const isJev = group === "jev";
  const isLocate = group === "locate";
  const isModelscope = provider === "modelscope";
  const isOff = mode === "off";
  const isLocal = mode === "local";
  const isLocalWeights = isLocate && !isModelscope && isLocal;
  const needsBaseUrl = !isOff && !isLocalWeights;
  const missingModelscopeToken = isModelscope && !apiKey.trim() && !profile?.hasApiKey;
  const canListModels =
    !isOff &&
    !isLocalWeights &&
    !isJev &&
    !isModelscope &&
    Boolean(baseUrl.trim());

  const saveMutation = useMutation({
    mutationFn: saveProviderSettings,
    onSuccess: (data) => {
      queryClient.setQueryData(["providers"], data);
      queryClient.invalidateQueries({ queryKey: ["config"] });
      setApiKey("");
      const text = t("settings.providerSaved");
      setStatus({ kind: "success", text });
      toast.success(text);
    },
    onError: (error) => {
      const text = apiErrorMessage(error, t("settings.providerSaveFailed"));
      setStatus({ kind: "error", text });
      toast.error(text);
    },
  });

  const fetchModelsMutation = useMutation({
    mutationFn: () => discoverProviderModels(provider, baseUrl, apiKey, mode),
    onSuccess: (data) => {
      setModels(data.models);
      if (data.resolvedBaseUrl) setBaseUrl(data.resolvedBaseUrl);
      const text = t("settings.modelsFound", { count: data.models.length });
      setStatus({ kind: "success", text });
      toast.success(text);
    },
    onError: (error) => {
      const text = apiErrorMessage(error, t("settings.fetchModelsFailed"));
      setStatus({ kind: "error", text });
      toast.error(text);
    },
  });

  const testMutation = useMutation({
    mutationFn: () =>
      testProviderConnection({
        provider,
        mode,
        baseUrl,
        apiKey: apiKey || undefined,
        model,
      }),
    onSuccess: (data) => {
      if (data.resolvedBaseUrl) setBaseUrl(data.resolvedBaseUrl);
      setStatus({ kind: "success", text: data.message });
      toast.success(data.message);
    },
    onError: (error) => {
      const text = apiErrorMessage(error, t("settings.connectionFailed"));
      setStatus({ kind: "error", text });
      toast.error(text);
    },
  });

  const submit = () => {
    if (!isOff && !model.trim()) {
      setStatus({ kind: "error", text: t("settings.modelRequired") });
      return;
    }
    if (needsBaseUrl && !baseUrl.trim()) {
      setStatus({ kind: "error", text: t("settings.baseUrlRequired") });
      return;
    }
    if (!isOff && missingModelscopeToken) {
      setStatus({ kind: "error", text: t("settings.modelscopeTokenRequired") });
      return;
    }
    saveMutation.mutate({
      provider,
      mode,
      baseUrl: isLocalWeights ? "" : baseUrl.trim(),
      apiKey: apiKey.trim() || undefined,
      model: model.trim(),
    });
  };

  const modelOptions = Array.from(
    new Set(
      [
        model,
        ...models.map((item) => item.id),
        ...(isJev ? [defaults.model] : []),
      ].filter(Boolean),
    ),
  );
  const modeOptions = [
    { id: "off" as const, label: t("settings.modeOff"), icon: PowerOff },
    { id: "api" as const, label: t("settings.modeApi"), icon: Cloud },
    ...(isModelscope
      ? []
      : [{ id: "local" as const, label: t("settings.modeLocal"), icon: HardDrive }]),
  ];

  return (
    <div className="grid gap-5 lg:grid-cols-[250px_minmax(0,1fr)]">
      <div className="grid content-start gap-3">
        {isJev || isLocate ? (
          <div className="grid gap-2">
            <span className="text-xs font-medium text-muted-foreground">
              {isJev ? t("settings.jevChannel") : t("settings.locateChannel")}
            </span>
            <Select
              value={provider}
              onChange={(event) => onProviderChange(event.target.value as ProviderId)}
            >
              {isJev ? (
                <>
                  <option value="typesafe">{t("settings.providerTypesafe")}</option>
                  <option value="openrouter">{t("settings.providerOpenRouter")}</option>
                </>
              ) : (
                <>
                  <option value="locate_anything">
                    {t("settings.providerLocateAnything")}
                  </option>
                  <option value="modelscope">
                    {t("settings.providerModelscope")}
                  </option>
                </>
              )}
            </Select>
          </div>
        ) : (
          <div className="rounded-lg border border-border px-3 py-2.5">
            <div className="text-[11px] text-muted-foreground">{t("settings.providerType")}</div>
            <div className="mt-1 text-sm font-medium">
              {isLocate
                ? t("settings.providerLocateAnything")
                : t("settings.providerOpenAICompat")}
            </div>
            <div className="mt-1 text-[11px] text-muted-foreground">
              {isOff
                ? t("settings.modeOff")
                : isLocalWeights
                  ? t("settings.modeLocalWeights")
                  : isLocal
                    ? t("settings.modeLocalDeployment")
                    : t("settings.modeApi")}
            </div>
          </div>
        )}
        <div className="rounded-lg border border-border bg-muted/20 p-3 text-xs leading-relaxed text-muted-foreground">
          <div className="mb-2 flex items-center gap-1.5 font-medium text-foreground">
            <ShieldCheck className="size-3.5" />
            {t("settings.providerSecurity")}
          </div>
          {isJev
            ? t("settings.jevProviderHint")
            : isModelscope
              ? t("settings.modelscopeProviderHint")
              : isLocate
              ? t("settings.locateProviderHint")
              : t("settings.openAICompatHint")}
        </div>
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <Server className="size-3.5" />
          <span className="truncate">
            {isOff
              ? t("settings.providerModeOffHint")
              : isLocalWeights
                ? t("settings.providerModeLocalWeightsHint")
                : isLocal
                  ? t("settings.providerModeLocalHint")
                  : t("settings.providerModeApiHint")}
          </span>
        </div>
      </div>

      <div className="grid content-start gap-4">
        <div className="grid gap-2">
          <span className="text-xs font-medium text-muted-foreground">
            {t("settings.providerMode")}
          </span>
          <div
            className="grid gap-1 rounded-lg bg-muted p-1"
            style={{ gridTemplateColumns: `repeat(${modeOptions.length}, minmax(0, 1fr))` }}
          >
            {modeOptions.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setMode(item.id)}
                  className={`flex items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
                    mode === item.id
                      ? "bg-background text-primary shadow-sm ring-1 ring-inset ring-border"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Icon className="size-3.5" />
                  {item.label}
                </button>
              );
            })}
          </div>
          <span className="text-[11px] text-muted-foreground">
            {isOff
              ? t("settings.modeOffHint")
              : isLocalWeights
                ? t("settings.modeLocalWeightsHint")
                : isLocal
                  ? t("settings.modeLocalHint")
                  : t("settings.modeApiHint")}
          </span>
        </div>

        {!isLocalWeights ? (
        <div className="grid gap-2">
          <span className="text-xs font-medium text-muted-foreground">
            {t("settings.baseUrl")}
          </span>
          <Input
            value={baseUrl}
            onChange={(event) => setBaseUrl(event.target.value)}
            placeholder={
              isLocal
                ? "http://127.0.0.1:8000/v1"
                : isJev
                  ? defaults.baseUrl
                  : isModelscope
                    ? defaults.baseUrl
                  : "https://gateway.example.com/v1"
            }
            autoComplete="url"
            spellCheck={false}
          />
          <span className="text-[11px] text-muted-foreground">
            {isLocal
              ? t("settings.localBaseUrlHint")
              : isJev
                ? t("settings.jevBaseUrlHint")
                : isModelscope
                  ? t("settings.modelscopeBaseUrlHint")
              : isLocate
                ? t("settings.locateBaseUrlHint")
                : t("settings.baseUrlHint")}
          </span>
        </div>
        ) : null}

        <div className="grid gap-4 md:grid-cols-2">
          {!isLocalWeights ? (
          <div className="grid gap-2">
            <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              <KeyRound className="size-3.5" />
              {isModelscope ? t("settings.modelscopeToken") : t("settings.apiKey")}
            </span>
            <Input
              type="password"
              value={apiKey}
              onChange={(event) => setApiKey(event.target.value)}
              placeholder={
                profile?.hasApiKey
                  ? t("settings.apiKeyKeep")
                  : isModelscope
                    ? t("settings.modelscopeTokenPlaceholder")
                  : t("settings.apiKeyPlaceholder")
              }
              autoComplete="new-password"
              spellCheck={false}
            />
            <span className="text-[11px] text-muted-foreground">
              {isModelscope
                ? t("settings.modelscopeTokenHint")
                : isLocal
                  ? t("settings.localKeyHint")
                  : t("settings.apiKeyHint")}
            </span>
          </div>
          ) : null}
          <div className="grid gap-2">
            <span className="text-xs font-medium text-muted-foreground">
              {isLocalWeights ? t("settings.localModelName") : t("settings.modelName")}
            </span>
            <Input
              value={model}
              onChange={(event) => setModel(event.target.value)}
              list="provider-model-options"
              placeholder={
                isJev
                  ? defaults.model
                  : isModelscope
                    ? defaults.model
                  : isLocalWeights
                    ? "nvidia/LocateAnything-3B"
                    : t("settings.vlmModelPlaceholder")
              }
              autoComplete="off"
              spellCheck={false}
            />
            <datalist id="provider-model-options">
              {modelOptions.map((item) => (
                <option key={item} value={item} />
              ))}
            </datalist>
            <span className="text-[11px] text-muted-foreground">
              {isJev
                ? t("settings.jevModelHint")
                : isModelscope
                  ? t("settings.modelscopeModelHint")
                : isLocalWeights
                  ? t("settings.localModelHint")
                  : t("settings.modelHint", { count: models.length })}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={!canListModels || fetchModelsMutation.isPending}
            title={!canListModels ? t("settings.fetchModelsUnsupported") : undefined}
            onClick={() => fetchModelsMutation.mutate()}
          >
            {fetchModelsMutation.isPending ? <Loader2 className="animate-spin" /> : <RefreshCw />}
            {fetchModelsMutation.isPending
              ? t("settings.fetchingModels")
              : t("settings.fetchModels")}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={
              isOff ||
              testMutation.isPending ||
              missingModelscopeToken ||
              (needsBaseUrl && !baseUrl.trim())
            }
            onClick={() => testMutation.mutate()}
          >
            {testMutation.isPending ? <Loader2 className="animate-spin" /> : <PlugZap />}
            {testMutation.isPending ? t("settings.testing") : t("settings.testConnection")}
          </Button>
          <Button type="button" size="sm" disabled={saveMutation.isPending} onClick={submit}>
            {saveMutation.isPending ? <Loader2 className="animate-spin" /> : <Save />}
            {saveMutation.isPending
              ? t("settings.saving")
              : isOff
                ? t("settings.saveProviderOff")
                : t("settings.saveProvider")}
          </Button>
          {status ? (
            <span
              className={`flex min-w-0 items-center gap-1.5 text-xs ${
                status.kind === "success" ? "text-emerald-600" : "text-red-500"
              }`}
            >
              {status.kind === "success" ? (
                <CheckCircle2 className="size-3.5 shrink-0" />
              ) : null}
              <span className="truncate" title={status.text}>{status.text}</span>
            </span>
          ) : null}
        </div>
      </div>
    </div>
  );
}

export function ProviderSettingsCard() {
  const { t } = useTranslation();
  const providers = useQuery({ queryKey: ["providers"], queryFn: getProviderSettings });
  const [selectedGroup, setSelectedGroup] = useState<ProviderGroup | null>(null);
  const [selectedChannel, setSelectedChannel] = useState<ProviderId | null>(null);

  const activeProvider = providers.data?.activeProvider;
  const group = selectedGroup ?? "jev";
  const groupProfiles =
    providers.data?.profiles.filter((item) =>
      GROUP_PROVIDERS[group].includes(item.provider),
    ) ?? [];
  const legacyModelscopeConfig =
    group === "locate" &&
    groupProfiles.some(
      (item) =>
        item.provider === "locate_anything" &&
        /modelscope\.net/i.test(item.baseUrl),
    );
  const provider =
    selectedChannel && GROUP_PROVIDERS[group].includes(selectedChannel)
      ? selectedChannel
      : activeProvider &&
          GROUP_PROVIDERS[group].includes(activeProvider) &&
          !(
            activeProvider === "locate_anything" &&
            legacyModelscopeConfig
          )
        ? activeProvider
        : legacyModelscopeConfig &&
            groupProfiles.some(
              (item) => item.provider === "modelscope" && item.configured,
            )
          ? "modelscope"
        : groupProfiles.find((item) => item.active || item.configured)?.provider ??
          GROUP_PROVIDERS[group][0];
  const profile = providers.data?.profiles.find((item) => item.provider === provider);
  const formKey = [
    group,
    provider,
    profile?.baseUrl ?? "",
    profile?.model ?? "",
    profile?.mode ?? "",
    profile?.hasApiKey ? "key" : "no-key",
  ].join(":");

  const groupMode = (target: ProviderGroup): ProviderMode => {
    const candidates =
      providers.data?.profiles.filter((item) =>
        GROUP_PROVIDERS[target].includes(item.provider),
      ) ?? [];
    const preferred =
      candidates.find((item) => item.active || item.configured) ?? candidates[0];
    return preferred?.mode ?? "off";
  };

  const modeLabel = (value: ProviderMode) =>
    value === "off"
      ? t("settings.modeOff")
      : value === "local"
        ? t("settings.modeLocal")
        : t("settings.modeApi");

  return (
    <Card className="xl:col-span-3">
      <CardHeader className="gap-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <CardTitle className="flex items-center gap-2">
              <PlugZap className="size-4" />
              {t("settings.modelAccess")}
            </CardTitle>
            <p className="mt-1 text-xs text-muted-foreground">{t("settings.modelAccessHint")}</p>
          </div>
        </div>
        <div className="flex flex-wrap gap-1 rounded-lg bg-muted p-1">
          {(["jev", "vlm", "locate"] as const).map((item) => (
            <button
              key={item}
              type="button"
              onClick={() => {
                setSelectedGroup(item);
                if (item === "jev" && activeProvider && GROUP_PROVIDERS.jev.includes(activeProvider)) {
                  setSelectedChannel(activeProvider);
                }
              }}
              className={`flex-1 rounded-md px-3 py-2 text-xs font-semibold transition-colors ${
                group === item
                  ? "bg-background text-primary shadow-sm ring-1 ring-inset ring-border"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              {item === "jev"
                ? `${t("settings.groupJev")} · ${modeLabel(groupMode(item))}`
                : item === "vlm"
                  ? `${t("settings.groupVlm")} · ${modeLabel(groupMode(item))}`
                  : `${t("settings.groupLocate")} · ${modeLabel(groupMode(item))}`}
            </button>
          ))}
        </div>
      </CardHeader>
      <CardContent>
        <ProviderForm
          key={formKey}
          group={group}
          provider={provider}
          profile={profile}
          onProviderChange={setSelectedChannel}
        />
      </CardContent>
    </Card>
  );
}
