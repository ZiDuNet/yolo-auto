import { deleteDetectionsBulk } from "@/services/api";

interface Props {
  allItems: Detection[];
  total: number;
  hasNextPage: boolean;
  isFetchingNextPage: boolean;
  fetchNextPage: () => void;
  onSelect: (det: Detection) => void;
}

export function HistoryList({
  allItems,
  total,
  hasNextPage,
  isFetchingNextPage,
  fetchNextPage,
  onSelect,
}: Props) {
  const { t } = useTranslation();
  const deleteMut = useDeleteDetectionMutation();
  const list = useMemo(() => allItems, [allItems]);
  const [loadingAll, handleLoadAll] = useLoadAll(fetchNextPage);

  const allCategories = useMemo(() => {
    const count = new Map<string, number>();
    list.forEach((d) => {
      parseCategories(d.categories).forEach((c) => count.set(c, (count.get(c) ?? 0) + 1));
    });
    return [...count.entries()].sort((a, b) => b[1] - a[1]);
  }, [list]);

  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [emptyFilter, setEmptyFilter] = useState<"all" | "targets" | "empty">("all");
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set());
  const [bulkDeleting, setBulkDeleting] = useState(false);
  const [search, setSearch] = useState("");
  const debouncedSearch = useDebounce(search, { wait: 200 });
  const [open, setOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);
  const queryClient = useQueryClient();

  // Close dropdown on outside click
  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, []);

  const toggle = (cat: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(cat)) next.delete(cat);
      else next.add(cat);
      return next;
    });
  };

  const filteredCategories = allCategories.filter(
    ([name]) => !debouncedSearch || name.toLowerCase().includes(debouncedSearch.toLowerCase()),
  );

  const filtered = useMemo(() => {
    return list.filter((d) => {
      if (
        selected.size > 0 &&
        !parseCategories(d.categories).some((c) => selected.has(c))
      ) {
        return false;
      }
      if (emptyFilter === "empty" && !d.isEmpty) return false;
      if (emptyFilter === "targets" && d.isEmpty) return false;
      return true;
    });
  }, [emptyFilter, list, selected]);

  const hasFilter = selected.size > 0 || emptyFilter !== "all";

  const toggleChecked = useCallback((id: string) => {
    setCheckedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  const handleBulkDelete = useCallback(async () => {
    const ids = Array.from(checkedIds);
    if (ids.length === 0) return;
    setBulkDeleting(true);
    try {
      const result = await deleteDetectionsBulk(ids);
      setCheckedIds(new Set());
      queryClient.invalidateQueries({ queryKey: ["detections"] });
      if (result.missing.length > 0) {
        toast.warning(
          t("historyList.bulkDeletePartial", {
            deleted: result.deleted,
            missing: result.missing.length,
          }),
        );
      } else {
        toast.success(t("historyList.bulkDeleteSuccess", { count: result.deleted }));
      }
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : t("historyList.bulkDeleteFailed"),
      );
    } finally {
      setBulkDeleting(false);
    }
  }, [checkedIds, queryClient, t]);

  const parentRef = useRef<HTMLDivElement>(null);

  const rowVirtualizer = useVirtualizer({
    count: filtered.length,
    getScrollElement: () => parentRef.current,
    estimateSize: () => 120,
    overscan: 20,
  });

  useScrollLoad(parentRef, hasNextPage, isFetchingNextPage, fetchNextPage);

  if (list.length === 0) {
    return (
      <p className="py-4 text-xs text-gray-400 text-center">{t("historyList.emptyHistory")}</p>
    );
  }

  return (
    <div className="space-y-2">
      {/* Tag filter + empty filter */}
      <div className="flex items-start gap-2">
        <div className="relative min-w-0 flex-1" ref={dropdownRef}>
          <button
            onClick={() => setOpen(!open)}
            className="w-full flex items-center justify-between rounded border border-gray-200 px-2 py-1.5 text-xs text-gray-500 hover:border-gray-300 transition-colors"
          >
            <span>
              {selected.size > 0
                ? t("historyList.selectedTags", { count: selected.size })
                : t("historyList.filterByTag")}
            </span>
            <svg
              className={`h-3 w-3 transition-transform ${open ? "rotate-180" : ""}`}
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
            </svg>
          </button>

          {open && (
            <div className="absolute z-10 mt-1 w-full rounded border border-gray-200 bg-white shadow-lg">
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder={t("historyList.filterPlaceholder")}
                className="w-full border-b border-gray-100 px-2 py-1.5 text-xs outline-none"
                autoFocus
              />
              <div className="max-h-36 overflow-y-auto p-1">
                {filteredCategories.map(([name, count]) => (
                  <label
                    key={name}
                    className="flex items-center gap-2 px-2 py-1 hover:bg-gray-50 rounded cursor-pointer text-xs"
                  >
                    <input
                      type="checkbox"
                      checked={selected.has(name)}
                      onChange={() => toggle(name)}
                      className="h-3 w-3 rounded"
                    />
                    <span className="flex-1 text-gray-600">{name}</span>
                    <span className="text-gray-300">{count}</span>
                  </label>
                ))}
                {filteredCategories.length === 0 && (
                  <p className="text-xs text-gray-400 text-center py-2">{t("historyList.noMatch")}</p>
                )}
              </div>
              {selected.size > 0 && (
                <button
                  onClick={() => {
                    setSelected(new Set());
                    setOpen(false);
                  }}
                  className="w-full border-t border-gray-100 px-2 py-1.5 text-xs text-red-500 hover:bg-red-50"
                >
                  {t("historyList.clearFilter")}
                </button>
              )}
            </div>
          )}
        </div>
        <div className="flex shrink-0 rounded-md border border-gray-200 bg-muted p-0.5 text-[10px]">
          {(["all", "targets", "empty"] as const).map((mode) => (
            <button
              key={mode}
              type="button"
              onClick={() => setEmptyFilter(mode)}
              className={`rounded px-1.5 py-1 font-medium transition-colors ${
                emptyFilter === mode
                  ? "bg-background text-primary shadow-sm"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              {t(`historyList.emptyFilter.${mode}`)}
            </button>
          ))}
        </div>
      </div>

      {checkedIds.size > 0 && (
        <div className="flex items-center justify-between gap-2 rounded border border-border bg-muted/40 px-2 py-1.5 text-xs">
          <span className="text-muted-foreground">
            {t("historyList.selectedCount", { count: checkedIds.size })}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setCheckedIds(new Set())}
              className="text-muted-foreground hover:text-foreground"
            >
              {t("historyList.clearSelection")}
            </button>
            <ConfirmAction
              title={t("historyList.bulkDeleteConfirm", { count: checkedIds.size })}
              description={t("historyList.bulkDeleteHint")}
              onConfirm={() => void handleBulkDelete()}
              confirmText={t("common.delete")}
              cancelText={t("common.cancel")}
            >
              <button
                type="button"
                disabled={bulkDeleting}
                className="rounded border border-red-200 px-2 py-0.5 font-medium text-red-600 hover:bg-red-50 disabled:opacity-50"
              >
                {bulkDeleting ? t("common.loading") : t("historyList.deleteSelected")}
              </button>
            </ConfirmAction>
          </div>
        </div>
      )}

      <p className="text-xs text-gray-400">
        {hasFilter
          ? t("historyList.matchCount", {
              current: filtered.length,
              total: total ?? 0,
            })
          : t("historyList.totalCount", { count: total ?? 0 })}
        {hasNextPage && (
          <button
            type="button"
            disabled={loadingAll || isFetchingNextPage}
            onClick={handleLoadAll}
            className="ml-2 text-primary-600 hover:text-primary-700 disabled:opacity-50"
          >
            {loadingAll
              ? t("common.loading")
              : t("historyList.loadAll", { remaining: total - list.length })}
          </button>
        )}
      </p>

      {filtered.length === 0 ? (
        <p className="py-4 text-xs text-gray-400 text-center">{t("historyList.noMatchRecords")}</p>
      ) : (
        <div ref={parentRef} className="max-h-64 overflow-y-auto rounded-xl border border-border bg-card p-2 shadow-sm ring-1 ring-border/50">
          <div
            style={{
              height: `${rowVirtualizer.getTotalSize()}px`,
              width: "100%",
              position: "relative",
            }}
          >
            {rowVirtualizer.getVirtualItems().map((virtualRow) => {
              const det = filtered[virtualRow.index];
              return (
                <HistoryListItem
                  key={virtualRow.key}
                  det={det}
                  virtualRow={virtualRow}
                  measureElement={rowVirtualizer.measureElement}
                  selectedSet={selected}
                  checked={checkedIds.has(det.id)}
                  onToggleChecked={toggleChecked}
                  onSelect={onSelect}
                  onDelete={(id) => deleteMut.mutate(id)}
                  isDeleting={deleteMut.isPending}
                />
              );
            })}
          </div>
          {isFetchingNextPage ? (
            <p className="text-xs text-center text-gray-400 py-1">{t("common.loading")}</p>
          ) : hasNextPage ? (
            <p className="text-xs text-center text-gray-400 py-1">
              {t("historyList.loadedCount", { loaded: list.length, total: total })}
            </p>
          ) : list.length > 0 ? (
            <p className="text-xs text-center text-gray-300 py-1">{t("historyList.allLoaded")}</p>
          ) : null}
        </div>
      )}

    </div>
  );
}
