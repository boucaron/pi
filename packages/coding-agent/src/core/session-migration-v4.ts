// Fork-owned: the v3 -> v4 session migration. It lives outside session-manager.ts so the fork's
// session-format change stays in a file upstream never edits.

import type { ContextEditableContent, FileEntry } from "./session-manager.ts";

/** A context edit as files older than v4 store it: `replacement` carries the edit, and `kind` is what the migration adds. */
interface StoredContextEdit {
	type: "context_edit";
	targetId: string;
	replacement?: { content: ContextEditableContent } | null;
	kind?: "omit" | "replace";
}

/** Migrate v3 -> v4: name the kind of every stored context edit. Mutates in place. */
export function migrateV3ToV4(entries: FileEntry[]): void {
	for (const entry of entries) {
		if (entry.type === "session") {
			entry.version = 4;
			continue;
		}

		if (entry.type === "context_edit") {
			// Only files older than v4 reach here, so every edit still carries `replacement` and no `kind`.
			const stored = entry as unknown as StoredContextEdit;
			if (stored.replacement === null) {
				delete stored.replacement;
				stored.kind = "omit";
			} else {
				stored.kind = "replace";
			}
		}
	}
}
