import { useMemo } from "react";
import { useTranslation } from "react-i18next";

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import type { HotkeyHelpItem } from "@/hooks/useHotkeys";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  items: HotkeyHelpItem[];
}

export function HotkeyHelpDialog({ open, onOpenChange, items }: Props) {
  const { t } = useTranslation();

  const groups = useMemo(() => {
    const grouped = new Map<string, HotkeyHelpItem[]>();
    for (const item of items) {
      const group = item.group ?? t("hotkeys.groupOther");
      const bucket = grouped.get(group) ?? [];
      bucket.push(item);
      grouped.set(group, bucket);
    }
    return [...grouped.entries()];
  }, [items, t]);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>{t("hotkeys.title")}</DialogTitle>
          <DialogDescription>{t("hotkeys.description")}</DialogDescription>
        </DialogHeader>

        <div className="grid gap-5 sm:grid-cols-2">
          {groups.map(([group, groupItems]) => (
            <section key={group} className="grid gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                {group}
              </h3>
              <ul className="grid gap-1.5">
                {groupItems.map((item, index) => (
                  <li
                    key={item.id ?? `${item.keys}-${index}`}
                    className="flex items-center justify-between gap-3 text-sm"
                  >
                    <span className="text-muted-foreground">{item.description}</span>
                    <kbd className="shrink-0 rounded border border-border bg-muted px-2 py-0.5 font-mono text-[11px] text-foreground">
                      {item.keys}
                    </kbd>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>

        <p className="rounded-lg bg-muted px-3 py-2 text-xs text-muted-foreground">
          {t("hotkeys.inputHint")}
        </p>
      </DialogContent>
    </Dialog>
  );
}
