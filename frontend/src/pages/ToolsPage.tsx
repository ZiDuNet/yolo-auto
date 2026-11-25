import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeftRight,
  ArrowRight,
  Boxes,
  ClipboardCheck,
  Cog,
  Cpu,
  Database,
  FileCog,
  FileJson,
  FileText,
  Gauge,
  GitCompareArrows,
  Image,
  Layers,
  RefreshCw,
  Repeat2,
  Ruler,
  ScanSearch,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Split,
  Tags,
  Video,
  Wrench,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { ArtifactList } from "@/components/tools/ArtifactList";
import { ToolForm } from "@/components/tools/ToolForm";
import { PageHeader } from "@/components/PageHeader";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Empty } from "@/components/ui/empty";
import { Skeleton } from "@/components/ui/skeleton";
import { useJobs } from "@/hooks/useJobs";
import { listArtifacts, listTools } from "@/services/toolsApi";
import type { Tool } from "@/types/tools";

const CATEGORY_ORDER = ["model", "dataset", "media", "inference", "deploy", "general"];

function categoryRank(category: string): number {
  const index = CATEGORY_ORDER.indexOf(category);
  return index === -1 ? CATEGORY_ORDER.length : index;
}

function ToolGlyph({ name }: { name: string }) {
  switch (name.toLowerCase().replace(/[^a-z0-9]/g, "")) {
    case "model":
    case "boxes":
      return <Boxes className="size-5" />;
    case "cog":
      return <Cog className="size-5" />;
    case "repeat":
      return <Repeat2 className="size-5" />;
    case "file":
    case "filecog":
      return <FileCog className="size-5" />;
    case "filejson":
    case "json":
      return <FileJson className="size-5" />;
    case "filetext":
      return <FileText className="size-5" />;
    case "database":
    case "dataset":
      return <Database className="size-5" />;
    case "image":
      return <Image className="size-5" />;
    case "video":
      return <Video className="size-5" />;
    case "scan":
    case "scansearch":
      return <ScanSearch className="size-5" />;
    case "search":
      return <Search className="size-5" />;
    case "sparkles":
      return <Sparkles className="size-5" />;
    case "gauge":
      return <Gauge className="size-5" />;
    case "compare":
    case "gitcomparearrows":
      return <GitCompareArrows className="size-5" />;
    case "shieldcheck":
      return <ShieldCheck className="size-5" />;
    case "ruler":
      return <Ruler className="size-5" />;
    case "clipboardcheck":
      return <ClipboardCheck className="size-5" />;
    case "split":
      return <Split className="size-5" />;
    case "swap":
      return <ArrowLeftRight className="size-5" />;
    case "tag":
      return <Tags className="size-5" />;
    case "layers":
    case "inference":
      return <Layers className="size-5" />;
    case "cpu":
      return <Cpu className="size-5" />;
    case "sliders":
    case "slidershorizontal":
      return <SlidersHorizontal className="size-5" />;
    default:
      return <Wrench className="size-5" />;
  }
}

function ToolCard({ tool, onOpen }: { tool: Tool; onOpen: () => void }) {
  const { t } = useTranslation();
  return (
    <button
      type="button"
      onClick={onOpen}
      className="group flex h-full flex-col gap-3 rounded-xl border border-border bg-card p-4 text-left shadow-sm transition-all hover:-translate-y-0.5 hover:border-primary/40 hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      <div className="flex items-start justify-between gap-3">
        <span className="grid size-10 place-items-center rounded-lg bg-muted text-foreground ring-1 ring-border/70 transition-colors group-hover:bg-primary group-hover:text-primary-foreground">
          <ToolGlyph name={tool.icon} />
        </span>
        <Badge variant="muted">{t("tools.paramCount", { count: tool.params.length })}</Badge>
      </div>
      <div className="min-w-0">
        <div className="font-semibold leading-snug">{tool.title}</div>
        <p className="mt-1 line-clamp-3 text-sm text-muted-foreground">{tool.description}</p>
      </div>
      <div className="mt-auto flex items-center justify-between gap-2 border-t border-border/60 pt-3 text-xs text-muted-foreground">
        <span className="truncate">{tool.name}</span>
        <ArrowRight className="size-3.5 shrink-0 transition-transform group-hover:translate-x-0.5" />
      </div>
    </button>
  );
}

export function ToolsPage() {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [selectedName, setSelectedName] = useState<string | null>(null);
  const lastTerminalSignature = useRef("");

  const toolsQuery = useQuery({
    queryKey: ["tools"],
    queryFn: listTools,
    staleTime: 60_000,
  });
  const artifactsQuery = useQuery({
    queryKey: ["artifacts", "recent"],
    queryFn: () => listArtifacts({ limit: 20 }),
    staleTime: 10_000,
  });
  const { jobs } = useJobs();

  const terminalSignature = useMemo(
    () =>
      jobs
        .filter((job) => job.status === "succeeded" || job.status === "failed" || job.status === "canceled")
        .map((job) => `${job.id}:${job.finishedAt ?? job.status}`)
        .join("|"),
    [jobs],
  );

  useEffect(() => {
    if (!terminalSignature || terminalSignature === lastTerminalSignature.current) return;
    lastTerminalSignature.current = terminalSignature;
    void queryClient.invalidateQueries({ queryKey: ["artifacts"] });
  }, [queryClient, terminalSignature]);

  const tools = useMemo(() => toolsQuery.data ?? [], [toolsQuery.data]);
  const selectedTool = selectedName ? tools.find((tool) => tool.name === selectedName) : undefined;
  const groups = useMemo(() => {
    const byCategory = new Map<string, Tool[]>();
    tools.forEach((tool) => {
      const list = byCategory.get(tool.category) ?? [];
      list.push(tool);
      byCategory.set(tool.category, list);
    });
    return Array.from(byCategory.entries()).sort(
      ([left], [right]) => categoryRank(left) - categoryRank(right) || left.localeCompare(right),
    );
  }, [tools]);

  const refreshAll = () => {
    void Promise.all([toolsQuery.refetch(), artifactsQuery.refetch()]);
  };

  return (
    <div>
      <PageHeader
        title={t("tools.title")}
        subtitle={t("tools.subtitle")}
        extra={
          <Button variant="outline" size="sm" onClick={refreshAll}>
            <RefreshCw /> {t("common.refresh")}
          </Button>
        }
      />

      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
        <div className="min-w-0">
          {selectedTool ? (
            <ToolForm
              key={selectedTool.name}
              tool={selectedTool}
              onBack={() => setSelectedName(null)}
              onSubmitted={() => void queryClient.invalidateQueries({ queryKey: ["artifacts"] })}
            />
          ) : toolsQuery.isLoading ? (
            <div className="grid gap-3 md:grid-cols-2">
              {[0, 1, 2, 3].map((item) => (
                <Skeleton key={item} className="h-44 w-full rounded-xl" />
              ))}
            </div>
          ) : toolsQuery.isError ? (
            <Empty
              title={t("tools.loadFailed")}
              description={t("tools.loadFailedHint")}
              action={<Button onClick={refreshAll}><RefreshCw /> {t("common.refresh")}</Button>}
            />
          ) : groups.length === 0 ? (
            <Empty title={t("tools.empty")} description={t("tools.emptyHint")} />
          ) : (
            <div className="grid gap-7">
              {groups.map(([category, categoryTools]) => (
                <section key={category} className="space-y-3">
                  <div className="flex items-center gap-2">
                    <h2 className="text-sm font-semibold tracking-tight">
                      {t(`tools.categories.${category}`, { defaultValue: category })}
                    </h2>
                    <Badge variant="secondary">{categoryTools.length}</Badge>
                  </div>
                  <div className="grid gap-3 md:grid-cols-2">
                    {categoryTools.map((tool) => (
                      <ToolCard key={tool.name} tool={tool} onOpen={() => setSelectedName(tool.name)} />
                    ))}
                  </div>
                </section>
              ))}
            </div>
          )}
        </div>

        <aside className="min-w-0 xl:sticky xl:top-20">
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <CardTitle>{t("tools.artifacts.title")}</CardTitle>
                <Badge variant="secondary">{artifactsQuery.data?.total ?? 0}</Badge>
              </div>
              <CardDescription>{t("tools.artifacts.subtitle")}</CardDescription>
            </CardHeader>
            <CardContent>
              <ArtifactList
                artifacts={artifactsQuery.data?.items ?? []}
                isLoading={artifactsQuery.isLoading}
                isError={artifactsQuery.isError}
              />
            </CardContent>
          </Card>
        </aside>
      </div>
    </div>
  );
}
