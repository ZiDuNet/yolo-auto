import { useQuery, useQueryClient } from "@tanstack/react-query";
import { FileBox, Loader2, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { apiErrorMessage } from "@/lib/errors";
import { formatBytes } from "@/lib/toolsFormat";
import { listArtifacts, uploadToolFile } from "@/services/toolsApi";
import type { Artifact } from "@/types/tools";

const MIME_BY_EXT: Record<string, string> = {
  pt: "application/octet-stream",
  pth: "application/octet-stream",
  onnx: "application/octet-stream",
  pdmodel: "application/octet-stream",
  pdiparams: "application/octet-stream",
  bin: "application/octet-stream",
  zip: "application/zip",
  json: "application/json",
  txt: "text/plain",
  csv: "text/csv",
  yaml: "text/yaml",
  yml: "text/yaml",
  xml: "application/xml",
  pdf: "application/pdf",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  png: "image/png",
  webp: "image/webp",
  gif: "image/gif",
  bmp: "image/bmp",
  tif: "image/tiff",
  tiff: "image/tiff",
  mp4: "video/mp4",
  mov: "video/quicktime",
  avi: "video/x-msvideo",
  mkv: "video/x-matroska",
  webm: "video/webm",
  mp3: "audio/mpeg",
  wav: "audio/wav",
};

function fileExtension(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot + 1).toLowerCase() : "";
}

function matchesAccept(name: string, contentType: string, accept?: string | null): boolean {
  if (!accept?.trim()) return true;
  const extension = fileExtension(name);
  const mime = contentType.toLowerCase() || MIME_BY_EXT[extension] || "";
  return accept
    .split(",")
    .map((token) => token.trim().toLowerCase())
    .filter(Boolean)
    .some((token) => {
      if (token.startsWith(".")) return `.${extension}` === token;
      if (token.endsWith("/*")) return mime.startsWith(token.slice(0, -1));
      return mime === token;
    });
}

function artifactMatchesAccept(artifact: Artifact, accept?: string | null): boolean {
  const extension = artifact.format || fileExtension(artifact.name);
  return matchesAccept(artifact.name, MIME_BY_EXT[extension.toLowerCase()] ?? "", accept);
}

interface ArtifactFieldProps {
  value: string;
  onChange: (value: string) => void;
  accept?: string | null;
  disabled?: boolean;
}

export function ArtifactField({ value, onChange, accept, disabled }: ArtifactFieldProps) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const inputRef = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);

  const uploads = useQuery({
    queryKey: ["tools", "uploads"],
    queryFn: () => listArtifacts({ kind: "upload", limit: 50 }),
    staleTime: 15_000,
  });
  const artifacts = (uploads.data?.items ?? []).filter((artifact) => artifactMatchesAccept(artifact, accept));
  const selectedInList = artifacts.some((artifact) => artifact.id === value);

  const handleUpload = async (file: File) => {
    if (!matchesAccept(file.name, file.type, accept)) {
      toast.error(t("tools.upload.acceptMismatch"));
      return;
    }
    setUploading(true);
    try {
      const artifact = await uploadToolFile(file, "upload");
      onChange(artifact.id);
      await queryClient.invalidateQueries({ queryKey: ["artifacts"] });
      toast.success(t("tools.upload.uploadSuccess", { name: artifact.name }));
    } catch (error) {
      toast.error(apiErrorMessage(error, t("tools.upload.uploadFailed")));
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
      <div className="relative min-w-0 flex-1">
        <Select
          value={value}
          disabled={disabled || uploading}
          onChange={(event) => onChange(event.target.value)}
          className="pl-9"
        >
          <option value="">{t("tools.upload.none")}</option>
          {artifacts.map((artifact) => (
            <option key={artifact.id} value={artifact.id}>
              {artifact.name} · {formatBytes(artifact.sizeBytes)}
            </option>
          ))}
          {value && !selectedInList ? (
            <option value={value}>{t("tools.upload.selectedFallback", { id: value.slice(0, 8) })}</option>
          ) : null}
        </Select>
        <FileBox className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
      </div>
      <input
        ref={inputRef}
        type="file"
        accept={accept ?? undefined}
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) void handleUpload(file);
        }}
      />
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={disabled || uploading}
        onClick={() => inputRef.current?.click()}
      >
        {uploading ? <Loader2 className="animate-spin" /> : <Upload />}
        {uploading ? t("tools.upload.uploading") : t("tools.upload.upload")}
      </Button>
      {uploads.isLoading ? <span className="text-xs text-muted-foreground">{t("tools.upload.loading")}</span> : null}
    </div>
  );
}
