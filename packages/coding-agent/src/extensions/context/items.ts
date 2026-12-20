/** The model-visible items of the active branch, with the edit state each one carries. */

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { type AssistantMessage, contentText, type ToolCall } from "@earendil-works/pi-ai";
import { estimateTokens } from "../../core/compaction/compaction.ts";
import { bashExecutionToText } from "../../core/messages.ts";
import {
	type BranchSummaryEntry,
	type CompactionEntry,
	type ContextEditableEntry,
	type ContextEditEntry,
	type CustomMessageEntry,
	isContextEditableEntry,
	type ReadonlySessionManager,
	type SessionEntry,
	type SessionMessageEntry,
} from "../../core/session-manager.ts";

/** Preview text is collapsed to one line and cut here, so the list stays readable. */
const PREVIEW_CHARS = 160;

/** The kinds a list item can be, and the values the `kind` filter accepts. */
export const CONTEXT_ITEM_KINDS = [
	"user",
	"assistant",
	"tool_result",
	"custom",
	"system",
	"compaction",
	"branch_summary",
	"bash_execution",
] as const;

export type ContextItemKind = (typeof CONTEXT_ITEM_KINDS)[number];

/** The edit states an item carries, and the values the `state` filter accepts. */
export const CONTEXT_ITEM_STATES = ["projected", "omitted", "replaced"] as const;

/** Whether an item reaches the model as it is, or an edit already changed it. */
export type ContextItemState = (typeof CONTEXT_ITEM_STATES)[number];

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
	/** Whether a context edit may change it: only user, assistant, tool-result, and custom entries. */
	editable: boolean;
	state: ContextItemState;
}

/** An entry the list shows: one whose content reaches the model, whether an edit may change it or not. */
export type ContextListEntry = SessionMessageEntry | CustomMessageEntry | CompactionEntry | BranchSummaryEntry;

/**
 * Whether an entry is listed: it puts content into the model's context, or it is a summary the model reads.
 * State-only entries (usage, labels, session info, model and thinking changes, plain custom entries, and the
 * edits themselves) are not listed: they accumulate one per event and would crowd out the items.
 */
export function isListEntry(entry: SessionEntry): entry is ContextListEntry {
	return (
		entry.type === "message" ||
		entry.type === "custom_message" ||
		entry.type === "compaction" ||
		entry.type === "branch_summary"
	);
}

/** The branch as the `context` tool sees it: items, the entries behind them, and the attempt groups. */
export interface ContextBranchView {
	items: readonly ContextItem[];
	/** Only the entries an edit may target; the rest are listed read-only. */
	entryById: Map<string, ContextEditableEntry>;
	/** Every entry the items carry, editable ones included: what `search` matches over, so no listed item is unreachable. */
	listEntryById: Map<string, ContextListEntry>;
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
		listEntryById: new Map(),
		assistantIdByToolCallId: new Map(),
		resultIdsByAssistantId: new Map(),
	};
	for (const projected of projection.entries) {
		const source = projected.sourceEntry;
		if (!isListEntry(source)) continue;
		view.listEntryById.set(source.id, source);
		if (isContextEditableEntry(source)) view.entryById.set(source.id, source);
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

function contextItem(source: ContextListEntry, edit: ContextEditEntry | undefined, tokens: number): ContextItem {
	const item: ContextItem = {
		id: source.id,
		kind: kindOf(source),
		tokens,
		preview: previewOf(source),
		editable: isContextEditableEntry(source),
		state: stateOf(edit),
	};
	if (source.type === "message" && source.message.role === "toolResult") {
		item.toolName = source.message.toolName;
		item.isError = source.message.isError;
	}
	return item;
}

/** A restore leaves the item projected: the model sees the original entry again. Entries no edit may change carry no edit, so they stay projected. */
function stateOf(edit: ContextEditEntry | undefined): ContextItemState {
	if (edit === undefined || edit.kind === "restore") return "projected";
	return edit.kind === "omit" ? "omitted" : "replaced";
}

function kindOf(entry: ContextListEntry): ContextItemKind {
	switch (entry.type) {
		case "custom_message":
			return "custom";
		case "compaction":
			return "compaction";
		case "branch_summary":
			return "branch_summary";
		case "message":
			return messageKindOf(entry.message);
	}
}

function messageKindOf(message: AgentMessage): ContextItemKind {
	switch (message.role) {
		case "user":
			return "user";
		case "assistant":
			return "assistant";
		case "toolResult":
			return "tool_result";
		case "system":
			return "system";
		case "custom":
			return "custom";
		case "bashExecution":
			return "bash_execution";
		case "branchSummary":
			return "branch_summary";
		case "compactionSummary":
			return "compaction";
	}
}

/**
 * The entry's own text, editable or read-only: what the list previews. Tool-call arguments and thinking are
 * not part of it — a preview must stay readable — so search matches over `searchText()` instead.
 */
export function entryText(entry: ContextListEntry): string {
	switch (entry.type) {
		case "custom_message":
			return contentText(entry.content);
		case "compaction":
			return entry.summary;
		case "branch_summary":
			return entry.summary;
		case "message":
			return messageText(entry.message);
	}
}

function messageText(message: AgentMessage): string {
	switch (message.role) {
		case "bashExecution":
			return bashExecutionToText(message);
		case "branchSummary":
		case "compactionSummary":
			return message.summary;
		case "assistant":
		case "custom":
		case "system":
		case "toolResult":
		case "user":
			return contentText(message.content);
	}
}

/**
 * What search matches over: the entry's own text plus, for an assistant entry, its thinking blocks and the
 * arguments of every tool call it made — so a path or command the model passed to a tool is findable. Bash is
 * covered by `entryText()`, which renders an execution as ``Ran `<command>` `` with its output.
 */
export function searchText(entry: ContextListEntry): string {
	if (entry.type === "message" && entry.message.role === "assistant") return assistantSearchText(entry.message);
	return entryText(entry);
}

function assistantSearchText(message: AssistantMessage): string {
	const parts: string[] = [];
	for (const block of message.content) {
		switch (block.type) {
			case "text":
				parts.push(block.text);
				break;
			case "thinking":
				parts.push(block.thinking);
				break;
			// The arguments are the JSON the model itself wrote, so naming a tool plus its arguments makes what it asked for findable.
			case "toolCall":
				parts.push(
					Object.keys(block.arguments).length === 0
						? block.name
						: `${block.name} ${JSON.stringify(block.arguments)}`,
				);
		}
	}
	return parts.join("\n");
}

/** Preview from the entry's own text, so it stays readable after an edit replaced what the model sees. An assistant entry names the tools its calls make. */
function previewOf(entry: ContextListEntry): string {
	const text = preview(entryText(entry));
	if (entry.type !== "message" || entry.message.role !== "assistant") return text;
	const calls = toolCallsOf(entry.message).map((call) => call.name);
	return calls.length === 0 ? text : `${text} [calls: ${calls.join(", ")}]`.trim();
}

function preview(text: string): string {
	const collapsed = text.replace(/\s+/g, " ").trim();
	return collapsed.length <= PREVIEW_CHARS ? collapsed : `${collapsed.slice(0, PREVIEW_CHARS)}…`;
}
