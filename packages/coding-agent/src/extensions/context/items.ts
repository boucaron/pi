/** The model-visible items of the active branch, with the edit state each one carries. */

import { type AssistantMessage, contentText, type ToolCall } from "@earendil-works/pi-ai";
import { estimateTokens } from "../../core/compaction/compaction.ts";
import {
	type ContextEditableEntry,
	type ContextEditEntry,
	isContextEditableEntry,
	type ReadonlySessionManager,
} from "../../core/session-manager.ts";

/** Preview text is collapsed to one line and cut here, so the list stays readable. */
const PREVIEW_CHARS = 160;

/** What a context item is in the session: a user, assistant, tool result, or custom message entry. */
export type ContextItemKind = "user" | "assistant" | "tool_result" | "custom";

/** Whether an item reaches the model as it is, or an edit already changed it. */
export type ContextItemState = "projected" | "omitted" | "replaced";

/** One entry of the active branch as the model sees it. */
export interface ContextItem {
	id: string;
	kind: ContextItemKind;
	/** Tool the result came from, for tool results. */
	toolName?: string;
	/** Whether the tool failed, for tool results. */
	isError?: boolean;
	/** Estimated tokens the entry contributes to the projected context, zero when omitted. */
	tokens: number;
	preview: string;
	state: ContextItemState;
}

/** The branch as the `context` tool sees it: items, their entries, and the attempt groups between them. */
export interface ContextBranchView {
	items: readonly ContextItem[];
	entryById: Map<string, ContextEditableEntry>;
	assistantIdByToolCallId: Map<string, string>;
	resultIdsByAssistantId: Map<string, readonly string[]>;
}

/** Build the branch view from the session's current projection, including the edits already applied. */
export function buildContextBranchView(sessionManager: ReadonlySessionManager): ContextBranchView {
	const projection = sessionManager.buildSessionProjection();
	// The same order and last-wins rule as buildSessionProjection(), so the state matches what it applied.
	const edits = new Map<string, ContextEditEntry>();
	for (const entry of projection.entries) {
		if (entry.sourceEntry.type === "context_edit") edits.set(entry.sourceEntry.targetId, entry.sourceEntry);
	}
	const items: ContextItem[] = [];
	const view: ContextBranchView = {
		items,
		entryById: new Map(),
		assistantIdByToolCallId: new Map(),
		resultIdsByAssistantId: new Map(),
	};
	for (const projected of projection.entries) {
		const source = projected.sourceEntry;
		if (!isContextEditableEntry(source)) continue;
		view.entryById.set(source.id, source);
		const tokens = projected.messages.reduce((sum, message) => sum + estimateTokens(message), 0);
		items.push(contextItem(source, edits.get(source.id), tokens));
		if (source.type === "message" && source.message.role === "assistant") {
			for (const block of toolCallsOf(source.message)) view.assistantIdByToolCallId.set(block.id, source.id);
		}
	}
	// Tool results join their issuing attempt, so omitting a result omits the whole attempt.
	for (const item of items) {
		const entry = view.entryById.get(item.id);
		if (entry?.type !== "message" || entry.message.role !== "toolResult") continue;
		// A result whose assistant entry left the projection stays its own group.
		const assistantId = view.assistantIdByToolCallId.get(entry.message.toolCallId);
		if (assistantId !== undefined) {
			view.resultIdsByAssistantId.set(assistantId, [
				...(view.resultIdsByAssistantId.get(assistantId) ?? []),
				item.id,
			]);
		}
	}
	return view;
}

/**
 * The entries one target expands to for an edit: the whole attempt group (the assistant entry and its tool
 * results) for a tool result or an assistant entry, the target itself for a user or custom entry. Omit and
 * restore both use it, so restoring a result brings its attempt back.
 */
export function targetGroupIds(view: ContextBranchView, targetId: string): readonly string[] {
	const entry = view.entryById.get(targetId);
	if (entry === undefined) return [];
	if (entry.type === "custom_message") return [targetId];
	const { role } = entry.message;
	if (role === "toolResult") {
		const assistantId = view.assistantIdByToolCallId.get(entry.message.toolCallId);
		if (assistantId !== undefined) return [assistantId, ...resultIdsOf(view, assistantId)];
	}
	return role === "assistant" ? [targetId, ...resultIdsOf(view, targetId)] : [targetId];
}

/** The entries of the attempt currently running: the assistant entry that issued this call, plus its tool results. */
export function currentAttemptIds(view: ContextBranchView, toolCallId: string): readonly string[] {
	const assistantId = view.assistantIdByToolCallId.get(toolCallId);
	return assistantId === undefined ? [] : [assistantId, ...resultIdsOf(view, assistantId)];
}

function resultIdsOf(view: ContextBranchView, assistantId: string): readonly string[] {
	return view.resultIdsByAssistantId.get(assistantId) ?? [];
}

function toolCallsOf(message: AssistantMessage): readonly ToolCall[] {
	return message.content.filter((block): block is ToolCall => block.type === "toolCall");
}

function contextItem(source: ContextEditableEntry, edit: ContextEditEntry | undefined, tokens: number): ContextItem {
	const item: ContextItem = {
		id: source.id,
		kind: kindOf(source),
		tokens,
		preview: previewOf(source),
		state: stateOf(edit),
	};
	if (source.type === "message" && source.message.role === "toolResult") {
		item.toolName = source.message.toolName;
		item.isError = source.message.isError;
	}
	return item;
}

/** A restore leaves the item projected: the model sees the original entry again. */
function stateOf(edit: ContextEditEntry | undefined): ContextItemState {
	if (edit === undefined || edit.kind === "restore") return "projected";
	return edit.kind === "omit" ? "omitted" : "replaced";
}

function kindOf(entry: ContextEditableEntry): ContextItemKind {
	if (entry.type === "custom_message") return "custom";
	const { role } = entry.message;
	if (role === "assistant") return "assistant";
	return role === "toolResult" ? "tool_result" : "user";
}

/** The entry's own content text: what the list preview shows and what search matches over. Tool-call arguments are not part of it. */
export function entryText(entry: ContextEditableEntry): string {
	if (entry.type === "custom_message") return contentText(entry.content);
	return contentText(entry.message.content);
}

/** Preview from the entry's own content, so it stays readable after an edit replaced what the model sees. */
function previewOf(entry: ContextEditableEntry): string {
	if (entry.type === "custom_message") return preview(entryText(entry));
	const { message } = entry;
	if (message.role !== "assistant") return preview(entryText(entry));
	const calls = toolCallsOf(message).map((call) => call.name);
	const text = preview(entryText(entry));
	return calls.length === 0 ? text : `${text} [calls: ${calls.join(", ")}]`.trim();
}

function preview(text: string): string {
	const collapsed = text.replace(/\s+/g, " ").trim();
	return collapsed.length <= PREVIEW_CHARS ? collapsed : `${collapsed.slice(0, PREVIEW_CHARS)}…`;
}
