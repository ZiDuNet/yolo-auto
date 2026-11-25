import { useState } from "react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import type { BBox } from "@/types";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  box: BBox | null;
  categoryChoices: string[];
  onConfirm: (className: string) => Promise<boolean> | boolean | void;
}

export function CategoryChangeDialog({
  open,
  onOpenChange,
  box,
  categoryChoices,
  onConfirm,
}: Props) {
  const { t } = useTranslation();
  const [value, setValue] = useState(box?.className ?? "");

  const submit = async () => {
    const name = value.trim();
    if (!name) return;
    const result = await onConfirm(name);
    if (result !== false) onOpenChange(false);
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-sm">
        <DialogHeader>
          <DialogTitle>{t("detectionResult.changeCategoryTitle")}</DialogTitle>
          <DialogDescription>
            {box ? `${box.className} · ` : ""}
            {t("detectionResult.changeCategoryHint")}
          </DialogDescription>
        </DialogHeader>
        {categoryChoices.length > 0 && (
          <div className="flex flex-wrap gap-1">
            {categoryChoices.map((category) => (
              <button
                key={category}
                type="button"
                onClick={() => setValue(category)}
                className={`rounded px-2 py-1 text-xs font-medium transition-colors ${
                  value === category
                    ? "bg-primary text-primary-foreground"
                    : "bg-muted text-muted-foreground hover:bg-muted/70"
                }`}
              >
                {category}
              </button>
            ))}
          </div>
        )}
        <input
          autoFocus
          type="text"
          value={value}
          maxLength={256}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              void submit();
            }
          }}
          className="h-9 w-full rounded-md border border-input bg-background px-3 text-sm outline-none focus:ring-2 focus:ring-ring"
        />
        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            {t("common.cancel")}
          </Button>
          <Button
            onClick={() => void submit()}
            disabled={!value.trim() || value.trim() === box?.className}
          >
            {t("detectionResult.changeCategoryConfirm")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
