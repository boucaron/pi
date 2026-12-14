// Fork-owned: the extension action that appends a context edit and announces it.
import type { ContextEditInput, SessionEntry, SessionManager } from "../session-manager.ts";

/**
 * Builds the `appendContextEdit` action: appends the edit, then announces the new entry so the UI
 * timeline updates. The agent state keeps the raw messages of the run in progress while the
 * projection is rebuilt per request, so an edit takes effect on the next request without
 * replacing that state.
 */
export function createAppendContextEdit(
	sessionManager: SessionManager,
	announce: (entry: SessionEntry) => void,
): (targetId: string, edit: ContextEditInput) => string {
	return (targetId, edit) => {
		const entryId = sessionManager.appendContextEdit(targetId, edit);
		const entry = sessionManager.getEntry(entryId);
		if (entry) announce(entry);
		return entryId;
	};
}
