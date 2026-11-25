import { useEffect, useMemo } from "react";

export interface HotkeyDefinition {
  id?: string;
  keys: string | string[];
  handler: (event: KeyboardEvent) => void;
  description?: string;
  helpKeys?: string | string[];
  group?: string;
  enabled?: boolean;
  allowInInput?: boolean;
  allowRepeat?: boolean;
  preventDefault?: boolean;
}

export interface HotkeyHelpItem {
  id?: string;
  keys: string;
  description: string;
  group?: string;
}

interface ParsedCombo {
  key: string;
  ctrl: boolean;
  meta: boolean;
  alt: boolean;
  shift: boolean;
  mod: boolean;
}

const KEY_ALIASES: Record<string, string> = {
  esc: "escape",
  escape: "escape",
  del: "delete",
  delete: "delete",
  backspace: "backspace",
  arrowup: "arrowup",
  up: "arrowup",
  arrowdown: "arrowdown",
  down: "arrowdown",
  arrowleft: "arrowleft",
  left: "arrowleft",
  arrowright: "arrowright",
  right: "arrowright",
  pageup: "pageup",
  pgup: "pageup",
  pagedown: "pagedown",
  pgdn: "pagedown",
  space: "space",
  spacebar: "space",
  " ": "space",
  backquote: "backquote",
  "`": "backquote",
  enter: "enter",
  return: "enter",
};

const MAC_KEY_LABELS: Record<string, string> = {
  arrowup: "↑",
  arrowdown: "↓",
  arrowleft: "←",
  arrowright: "→",
  pageup: "PgUp",
  pagedown: "PgDn",
  escape: "Esc",
  delete: "Del",
  backspace: "⌫",
  space: "Space",
  backquote: "`",
  arrows: "↑↓←→",
};

function normalizeKey(key: string): string {
  const normalized = key.toLowerCase();
  return KEY_ALIASES[normalized] ?? normalized;
}

function isSingleCharRange(value: string): boolean {
  return /^([a-z0-9])-([a-z0-9])$/i.test(value);
}

function expandCombo(value: string): string[] {
  const trimmed = value.trim();
  if (!trimmed) return [];
  if (isSingleCharRange(trimmed)) {
    const [start, end] = trimmed.split("-");
    const from = start.charCodeAt(0);
    const to = end.charCodeAt(0);
    const result: string[] = [];
    for (let code = Math.min(from, to); code <= Math.max(from, to); code += 1) {
      result.push(String.fromCharCode(code));
    }
    return result;
  }
  return [trimmed];
}

function toComboList(keys: string | string[]): string[] {
  const source = Array.isArray(keys) ? keys : [keys];
  return source.flatMap(expandCombo);
}

function parseCombo(combo: string): ParsedCombo {
  const parts = combo.split("+");
  const rawKey = parts.pop() ?? "";
  let ctrl = false;
  let meta = false;
  let alt = false;
  let shift = false;
  let mod = false;

  for (const part of parts) {
    const modifier = part.toLowerCase();
    if (modifier === "mod") mod = true;
    else if (modifier === "ctrl" || modifier === "control") ctrl = true;
    else if (modifier === "meta" || modifier === "cmd" || modifier === "command") meta = true;
    else if (modifier === "alt" || modifier === "option") alt = true;
    else if (modifier === "shift") shift = true;
  }

  return { key: normalizeKey(rawKey), ctrl, meta, alt, shift, mod };
}

function comboMatches(combo: ParsedCombo, event: KeyboardEvent): boolean {
  const eventKey = normalizeKey(event.key);
  if (eventKey !== combo.key) return false;

  if (combo.mod) {
    if (!event.ctrlKey && !event.metaKey) return false;
  } else {
    if (combo.ctrl !== event.ctrlKey) return false;
    if (combo.meta !== event.metaKey) return false;
  }
  if (combo.alt !== event.altKey) return false;

  // Shift is often required to produce "?" or other punctuation. Compare the
  // already-resolved event.key and ignore Shift for punctuation-only combos.
  if (combo.key === "?" || combo.key === "+") return true;
  return combo.shift === event.shiftKey;
}

function keysMatch(keys: string | string[], event: KeyboardEvent): boolean {
  return toComboList(keys).some((combo) => comboMatches(parseCombo(combo), event));
}

export function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (target.isContentEditable) return true;
  return Boolean(target.closest("[contenteditable='true']"));
}

export function formatHotkey(combo: string): string {
  if (isSingleCharRange(combo)) {
    const [start, end] = combo.split("-");
    return `${start.toUpperCase()}–${end.toUpperCase()}`;
  }

  const isMac = typeof navigator !== "undefined" && /mac|iphone|ipad|ipod/i.test(navigator.platform);
  const parts = combo.split("+");
  const rawKey = parts.pop() ?? "";
  const key = normalizeKey(rawKey);
  const labels: string[] = [];

  for (const part of parts) {
    const modifier = part.toLowerCase();
    if (modifier === "mod") labels.push(isMac ? "⌘" : "Ctrl");
    else if (modifier === "ctrl" || modifier === "control") labels.push("Ctrl");
    else if (modifier === "meta" || modifier === "cmd" || modifier === "command") labels.push(isMac ? "⌘" : "Meta");
    else if (modifier === "alt" || modifier === "option") labels.push(isMac ? "⌥" : "Alt");
    else if (modifier === "shift") labels.push(isMac ? "⇧" : "Shift");
  }

  const keyLabel = MAC_KEY_LABELS[key] ?? (key.length === 1 ? key.toUpperCase() : key);
  labels.push(keyLabel);
  return labels.join(isMac ? "" : "+");
}

function formatHelpKeys(definition: HotkeyDefinition): string {
  const keys = definition.helpKeys ?? definition.keys;
  const source = Array.isArray(keys) ? keys : [keys];
  return source.map(formatHotkey).join(" / ");
}

export function useHotkeys(
  definitions: HotkeyDefinition[],
  options: { enabled?: boolean } = {},
) {
  const { enabled = true } = options;

  useEffect(() => {
    if (!enabled) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.isComposing || event.defaultPrevented) return;
      const editing = isEditableTarget(event.target);

      for (const definition of definitions) {
        if (definition.enabled === false) continue;
        if (editing && !definition.allowInInput) continue;
        if (event.repeat && !definition.allowRepeat) continue;
        if (!keysMatch(definition.keys, event)) continue;

        if (definition.preventDefault !== false) event.preventDefault();
        definition.handler(event);
        return;
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [definitions, enabled]);

  const helpItems = useMemo<HotkeyHelpItem[]>(
    () =>
      definitions
        .filter((definition): definition is HotkeyDefinition & { description: string } =>
          Boolean(definition.description),
        )
        .map((definition) => ({
          id: definition.id,
          keys: formatHelpKeys(definition),
          description: definition.description,
          group: definition.group,
        })),
    [definitions],
  );

  return { helpItems };
}
