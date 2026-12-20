/**
 * The `context` tool: lets the model omit items from its own context, replace their content, restore what it
 * omitted, or search the text of any item, read-only ones included. Listing pages through every item of the
 * branch with `offset`, narrows them with `kind`, and marks the items no edit may change read-only; search
 * pages its hits the same way and narrows them with `kind` and `state`. Edits are append-only, so the session
 * keeps everything and the next request sees the result of the edits.
 */

import type { TextContent } from "@earendil-works/pi-ai";
import { type Static, Type } from "typebox";
import { estimateProjectedContextTokens } from "../../core/compaction/compaction.ts";
import type { ExtensionAPI, ExtensionToolContext, ToolDefinition } from "../../core/extensions/types.ts";
import type { ContextEditInput, ReadonlySessionManager } from "../../core/session-manager.ts";
import {
	buildContextBranchView,
	CONTEXT_ITEM_KINDS,
	CONTEXT_ITEM_STATES,
	type ContextBranchView,
	type ContextItem,
	type ContextItemKind,
	type ContextItemState,
	currentAttemptIds,
	targetGroupIds,
} from "./items.ts";
import { MAX_SEARCH_MATCHES, normalizeQuery, type SearchHit, type SearchRequest, searchItems } from "./search.ts";

export const CONTEXT_TOOL_NAME = "context";

/** Most targets one `omit` call may name, so one call cannot drop the whole context. Each target expands to its attempt group, so the entries edited can be more. */
export const MAX_OMIT_TARGETS = 128;

/** Most targets one `restore` call may name: a restore puts tokens back, so it stays far below omit. */
export const MAX_RESTORE_TARGETS = 32;

/** Most items one `list` call prints, whatever `size` asks for. */
export const MAX_LIST_ITEMS = 32;

/** Longest replacement text one edit may carry. */
export const MAX_REPLACEMENT_CHARS = 10_000;

/**
 * Longest search query one call may carry, counted after whitespace collapse: a query is a phrase, not a
 * payload, so it stays far below the replacement cap.
 */
export const MAX_QUERY_CHARS = 2_000;

// One flat object, not a union of per-action objects: some providers build tool grammars from the
// schema (llama.cpp does not support anyOf), and a top-level anyOf made them send empty arguments.
// The cross-field rules (omit and restore need targets, replace needs target and content) are wire input
// the schema cannot express, so execute() checks them.
export const contextSchema = Type.Object({
	action: Type.Unsafe<"size" | "list" | "omit" | "replace" | "restore" | "search">({
		type: "string",
		enum: ["size", "list", "omit", "replace", "restore", "search"],
		description:
			"size: print only the context size, without items; list: print at most size items with their entry ids; omit: drop targets; replace: swap one item's content; restore: bring omitted targets back; search: find text in any listed item, read-only ones included",
	}),
	targets: Type.Optional(
		Type.Array(
			Type.String({
				description: `Entry ids from context list; required for omit and restore. omit takes up to ${MAX_OMIT_TARGETS}, restore up to ${MAX_RESTORE_TARGETS}. omit and restore act on whole attempts: naming a tool-result or assistant entry drops (or restores) its assistant entry and all of its tool results`,
			}),
			{
				minItems: 1,
			},
		),
	),
	target: Type.Optional(Type.String({ description: "Entry id from context list, for action replace" })),
	content: Type.Optional(Type.String({ description: "Content the model should see instead, for action replace" })),
	// Bounded in execute() on the collapsed query, not here: the schema sees the raw string, so a `maxLength`
	// would count padding whitespace the search never looks at.
	query: Type.Optional(
		Type.String({
			description: `Text to look for, for action search; at most ${MAX_QUERY_CHARS} characters once whitespace is collapsed`,
		}),
	),
	// Required for list (checked in execute, the schema cannot say "required per action"), so the list
	// output is bounded by the count the model itself names, and by MAX_LIST_ITEMS above that. Search takes it
	// as optional: omitted, it shows the most hits the cap allows.
	size: Type.Optional(
		Type.Integer({
			minimum: 1,
			description: `Most items a list prints (at most ${MAX_LIST_ITEMS}) or most hits a search prints (at most ${MAX_SEARCH_MATCHES}); required for list, and omitted on search it defaults to the cap`,
		}),
	),
	// The schema's minimum is enforced at runtime by validateToolArguments, so execute() need not check it.
	offset: Type.Optional(
		Type.Integer({
			minimum: 0,
			description: "Items to skip before listing, or hits to skip before a search window, oldest first; default 0",
		}),
	),
	kind: Type.Optional(
		Type.Unsafe<ContextItemKind>({
			type: "string",
			enum: CONTEXT_ITEM_KINDS,
			description: "Only list items of this kind, or only search hits in items of this kind",
		}),
	),
	// Only search reads it: an omitted item costs no context, so nothing hides it by default — recovering what was dropped is what search is for.
	state: Type.Optional(
		Type.Unsafe<ContextItemState>({
			type: "string",
			enum: CONTEXT_ITEM_STATES,
			description: `Only search hits in items of this edit state: projected (the model sees them), omitted, or replaced`,
		}),
	),
	includeOmitted: Type.Optional(Type.Boolean({ description: "Also print omitted items; default false" })),
});

export type ContextToolParams = Static<typeof contextSchema>;

export interface ContextToolDetails {
	/** Entry ids omitted from the model context. */
	omitted: string[];
	/** Entry ids whose content was replaced. */
	replaced: string[];
	/** Entry ids whose original content is back in the model context. */
	restored: string[];
	/** Tokens the edits take out of the projected context; negative when they put context back. */
	tokensFreed: number;
}

/** The tool's answer: text for the model, plus what the call changed. */
interface ContextToolResult {
	content: TextContent[];
	details: ContextToolDetails;
}

/** Prune-rule tuning, resolved from the `contextPruning` setting. */
export interface ContextPruningRule {
	enabled: boolean;
	/** Fraction of the compaction threshold that fires the nudge. */
	fraction: number;
	/** Fixed token budget; wins over the fraction when set, and fires even when compaction is disabled. */
	tokens?: number;
}

export interface ContextToolOptions {
	/** Appends the edits. The extension factory passes `pi`; a definition without it refuses to edit. */
	api?: Pick<ExtensionAPI, "appendContextEdit">;
	/** Resolved prune-rule settings, read per list call. A definition without it never nudges. */
	getPruning?: () => ContextPruningRule;
}

/** The `context` tool definition. Registered inactive; the caller supplies the API that appends edits. */
export function createContextToolDefinition(
	options: ContextToolOptions = {},
): ToolDefinition<typeof contextSchema, ContextToolDetails> {
	return {
		name: CONTEXT_TOOL_NAME,
		label: CONTEXT_TOOL_NAME,
		description:
			"Edit what you see of this conversation: report the context size, list items with their entry ids (offset pages past the items already listed, kind lists only one kind, and items no edit may change are marked read-only), omit items you no longer need, replace the content of one item with a shorter version, restore omitted items you need again, or search the text of items — omitted and read-only ones included, other than the request you are answering — to recover dropped material: commands, tool arguments and thinking are searched too, size and offset page the hits, and kind and state narrow which items may match. Nothing leaves the session; the next request only sees the result of your edits.",
		promptSnippet: "Report or edit the size and items of the context you see",
		parameters: contextSchema,
		// Editing context is not something scripts need; it changes what the model sees.
		exposure: "model-only",
		// Edits change what the model sees and reach no other tool.
		reachesTools: () => [],
		promptGuidelines: [
			`Use ${CONTEXT_TOOL_NAME} to drop failed attempts and dead ends, and to shorten tool output you have already used.`,
			`Call ${CONTEXT_TOOL_NAME} with action "size" when you only need the current token usage; it costs far less than the item list.`,
			`Call ${CONTEXT_TOOL_NAME} with action "list" and a size to get entry ids before omitting or replacing; pass includeOmitted to list items you omitted earlier.`,
			`Use action "list" with offset to page past the items already listed, and kind to list only one kind of item.`,
			`Use action "replace" on one item when its output is large but still useful, and action "omit" when the whole attempt is finished.`,
			`omit and restore act on whole attempts: naming one entry of an attempt drops (or restores) the assistant entry and all its tool results, not just that entry`,
			`Use action "search" with a query to find text in any listed item, including ones you omitted earlier and ones no edit may change; the request that is running now is not searched, and a read-only hit cannot be omitted or replaced.`,
			`Search looks at more than the printed content: bash commands, the arguments of every tool call, and thinking are searchable too.`,
			`Use action "search" with size and offset to page past the hits already shown, and kind or state to narrow which items may match (state omitted finds only what you dropped).`,
			`Each search line gives the item's id, how many times its text carries the query counted without overlap, its state, and a window around the first match; the counts name the filtered set.`,
			`Use action "restore" on ids you omitted when you need their content again; it adds tokens back, and cannot bring back anything a compaction summarized away.`,
			`Never edit the items of the request that is running now.`,
		],
		async execute(toolCallId, params, _signal, _onUpdate, ctx) {
			const sessionManager = ctx.sessionManager;
			const view = buildContextBranchView(sessionManager);
			if (params.action === "size") return sizeResult(view, ctx, sessionManager, options.getPruning?.());
			if (params.action === "list")
				return listResult(view, ctx, sessionManager, options.getPruning?.(), {
					size: listOf(params),
					includeOmitted: params.includeOmitted,
					offset: params.offset ?? 0,
					kind: params.kind,
				});
			if (params.action === "search") return searchResult(view, params, currentAttemptIds(view, toolCallId));

			const { api } = options;
			if (!api) throw new Error("the context tool was registered without an extension API");

			const edit = editOf(params);
			const targets = edit.action === "replace" ? [edit.target] : edit.targets;
			const limit = targetLimit(edit);
			if (targets.length > limit) {
				throw new Error(
					`At most ${limit} targets per call, got ${targets.length}; split the rest into another call`,
				);
			}
			// Every listed item is a candidate, so an id the list shows but no edit may change is named as read-only.
			const unknown = targets.filter((target) => !view.items.some((item) => item.id === target));
			if (unknown.length > 0) throw new Error(`Unknown entry ids: ${unknown.join(", ")}`);
			const notEditable = targets.filter(
				(target) => !view.items.some((item) => item.id === target && item.editable),
			);
			if (notEditable.length > 0) {
				throw new Error(
					`Entries ${notEditable.join(", ")} are not editable; only user, assistant, tool_result, and custom entries can be edited`,
				);
			}
			const running = currentAttemptIds(view, toolCallId);
			const blocked = targets.filter((target) => running.includes(target));
			if (blocked.length > 0) {
				throw new Error(
					`Entries ${blocked.join(", ")} belong to the request that is running now; edit an earlier attempt instead`,
				);
			}

			const tokensBefore = projectedTokens(sessionManager);
			const { details, summary } = applyEdit(view, api, edit);
			const tokensAfter = projectedTokens(sessionManager);
			const delta = tokensBefore - tokensAfter;
			return {
				content: [{ type: "text", text: `${summary}\n${tokenDeltaLine(tokensBefore, tokensAfter, delta)}` }],
				details: { ...details, tokensFreed: delta },
			};
		},
	};
}

/** The item count a list call must name, so its output is bounded by the model's own choice. Tool arguments are wire input, so the check is here. */
function listOf(params: ContextToolParams): number {
	if (params.size === undefined) throw new Error('action "list" requires size');
	return params.size;
}

/** The edit a call performs. */
type ContextEdit =
	| { action: "omit"; targets: readonly string[] }
	| { action: "restore"; targets: readonly string[] }
	| { action: "replace"; target: string; content: string };

/** The target cap of one edit call: omit drops a large batch, restore costs tokens back, and replace carries one target. */
function targetLimit(edit: ContextEdit): number {
	switch (edit.action) {
		case "omit":
			return MAX_OMIT_TARGETS;
		case "restore":
			return MAX_RESTORE_TARGETS;
		case "replace":
			return 1;
	}
}

/** The cross-field rules the flat schema cannot express: omit and restore need targets, replace needs target and content. Tool arguments are wire input, so they are checked here. */
function editOf(params: ContextToolParams): ContextEdit {
	if (params.action === "omit" || params.action === "restore") {
		if (params.targets === undefined) throw new Error(`action "${params.action}" requires targets`);
		return { action: params.action, targets: params.targets };
	}
	if (params.target === undefined) throw new Error('action "replace" requires target');
	if (params.content === undefined) throw new Error('action "replace" requires content');
	return { action: "replace", target: params.target, content: params.content };
}

/** Append the edit the call asks for, and report which entries it changed. */
function applyEdit(
	view: ReturnType<typeof buildContextBranchView>,
	api: Pick<ExtensionAPI, "appendContextEdit">,
	edit: ContextEdit,
): { details: ContextToolDetails; summary: string } {
	switch (edit.action) {
		case "omit": {
			const omitted = applyToGroups(view, api, edit.targets, { kind: "omit" });
			return {
				details: { omitted, replaced: [], restored: [], tokensFreed: 0 },
				summary: `Omitted ${itemCount(omitted.length)}: ${omitted.join(", ")}`,
			};
		}
		case "restore": {
			const restored = applyToGroups(view, api, edit.targets, { kind: "restore" });
			return {
				details: { omitted: [], replaced: [], restored, tokensFreed: 0 },
				summary: `Restored ${itemCount(restored.length)}: ${restored.join(", ")}`,
			};
		}
		case "replace": {
			replaceTarget(view, api, edit.target, edit.content);
			return {
				details: { omitted: [], replaced: [edit.target], restored: [], tokensFreed: 0 },
				summary: `Replaced ${edit.target}`,
			};
		}
	}
}

function itemCount(count: number): string {
	return `${count} item${count === 1 ? "" : "s"}`;
}

/** The context size without its items: what the context costs, and the prune nudge when it fires. */
function sizeResult(
	view: ReturnType<typeof buildContextBranchView>,
	ctx: ExtensionToolContext,
	sessionManager: ReadonlySessionManager,
	pruning: ContextPruningRule | undefined,
): ContextToolResult {
	return {
		content: [{ type: "text", text: sizeLines(view, ctx, sessionManager, pruning).join("\n") }],
		details: { omitted: [], replaced: [], restored: [], tokensFreed: 0 },
	};
}

/** What one `list` call asks the list to show: a window of items, and how the rest is reported. */
interface ContextListRequest {
	/** Most item lines the call names, before the cap. */
	size: number;
	/** Whether omitted items are listed. */
	includeOmitted: boolean | undefined;
	/** Items to skip before the window, oldest first. */
	offset: number;
	/** Only items of this kind, every kind when undefined. */
	kind: ContextItemKind | undefined;
}

/**
 * At most `size` items of the branch, oldest first: the oldest items are the usual prune targets, so they
 * are the ones kept. `offset` pages past the window already seen and `kind` narrows the items to one kind,
 * both applied before the window. Omitted items stay hidden unless asked for — they cost no context, so
 * their lines are pure output cost, and `search` finds their text anyway.
 */
function listResult(
	view: ReturnType<typeof buildContextBranchView>,
	ctx: ExtensionToolContext,
	sessionManager: ReadonlySessionManager,
	pruning: ContextPruningRule | undefined,
	request: ContextListRequest,
): ContextToolResult {
	const shown =
		request.includeOmitted === true ? [...view.items] : view.items.filter((item) => item.state !== "omitted");
	const hidden =
		request.includeOmitted !== true && view.items.length > shown.length ? view.items.length - shown.length : 0;
	const filtered = request.kind === undefined ? shown : shown.filter((item) => item.kind === request.kind);
	const limit = Math.min(request.size, MAX_LIST_ITEMS);
	const window = filtered.slice(request.offset, request.offset + limit);
	const notes = listNotes(request, filtered.length, window.length, hidden);
	const lines =
		window.length === 0
			? notes.length > 0
				? notes
				: ["The context is empty."]
			: [
					"Context items:",
					...window.map(
						(item) =>
							`${item.id} ${itemLabel(item)} [${item.editable ? item.state : "read-only"}] ${item.tokens} tokens | ${item.preview || "(empty)"}`,
					),
					...notes,
				];
	return {
		content: [{ type: "text", text: [...sizeLines(view, ctx, sessionManager, pruning), ...lines].join("\n") }],
		details: { omitted: [], replaced: [], restored: [], tokensFreed: 0 },
	};
}

/** What a list left out and how to reach it: hidden omissions, the cap, and where the window sits. */
function listNotes(request: ContextListRequest, total: number, listed: number, hidden: number): string[] {
	const notes: string[] = [];
	if (hidden > 0) notes.push(`${itemCount(hidden)} omitted, not listed; pass includeOmitted to list them.`);
	if (request.size > MAX_LIST_ITEMS) notes.push(`A list prints at most ${MAX_LIST_ITEMS} items.`);
	if (total === 0 && request.kind !== undefined) {
		notes.push(`No items of kind ${request.kind}.`);
	} else if (request.offset === 0) {
		if (total > listed) notes.push(`Showing the first ${listed} of ${total} items.`);
	} else if (request.offset >= total) {
		notes.push(`Offset ${request.offset} is past the end; the list has ${total} items.`);
	} else {
		notes.push(`Showing items ${request.offset + 1}-${request.offset + listed} of ${total} items.`);
	}
	return notes;
}

/**
 * The size of the whole context: the total line and, when the prune rule fires, the nudge. Shared by
 * `size` and `list`, so both report the same numbers.
 */
function sizeLines(
	view: ReturnType<typeof buildContextBranchView>,
	ctx: ExtensionToolContext,
	sessionManager: ReadonlySessionManager,
	pruning: ContextPruningRule | undefined,
): string[] {
	// Usage is the provider's own count for the last request, corrected for edits; right after a compaction
	// it is unknown until the next response, and a session without a model has no window at all.
	const usage = ctx.getContextUsage();
	const tokens = usage?.tokens ?? projectedTokens(sessionManager);
	return [
		contextTotalLine(tokens, usage?.contextWindow ?? 0, view.items.length),
		pruneNudge(tokens, usage?.compactionThreshold, pruning),
	].filter((line) => line !== undefined);
}

/**
 * At most `size` matching items of the branch, oldest first: the oldest items are the usual dead ends, so
 * they are the ones kept. `offset` pages past the window already seen, and `kind` and `state` narrow the items
 * before any matching, so every count names the filtered set. Omitted items stay in by default — recovering
 * what was dropped is what search is for. The attempt that is running now is never a candidate: its own text,
 * thinking, and arguments can carry the query, and reporting them back is a self-hit nobody wants to prune.
 */
function searchResult(
	view: ReturnType<typeof buildContextBranchView>,
	params: ContextToolParams,
	running: readonly string[],
): ContextToolResult {
	// Collapsed like item text before matching, so a newline or a double space in the query still matches, and the reported query stays one line.
	const normalized = normalizeQuery(params.query ?? "");
	if (normalized === "") throw new Error('action "search" requires a non-empty query');
	// Measured after collapsing, so padding neither trips nor dodges the cap. Tool arguments are wire input, and the
	// schema cannot express this bound: it sees the raw string, before its whitespace is collapsed away.
	if (normalized.length > MAX_QUERY_CHARS) {
		throw new Error(`Query is ${normalized.length} characters; the limit is ${MAX_QUERY_CHARS}`);
	}
	const request: SearchRequest = {
		size: params.size ?? MAX_SEARCH_MATCHES,
		offset: params.offset ?? 0,
		kind: params.kind,
		state: params.state,
	};
	// The running attempt leaves the candidates before any matching, so the totals and occurrences name the searched set.
	const excluded = new Set(running);
	const candidates = excluded.size === 0 ? view.items : view.items.filter((item) => !excluded.has(item.id));
	const searched: ContextBranchView = { ...view, items: candidates };
	// Nothing matching at all is reported against the query and its filters; matches the offset walked past are reported as a position in them.
	const { hits, matchedItems } = searchItems(searched, normalized, request);
	const lines =
		matchedItems === 0
			? [noMatchLine(normalized, request)]
			: [...hits.map(hitLine), ...searchNotes(request, matchedItems, hits.length)];
	return {
		content: [{ type: "text", text: lines.join("\n") }],
		details: { omitted: [], replaced: [], restored: [], tokensFreed: 0 },
	};
}

/**
 * What a search left out and how to reach it: the cap, and where the window sits among the matches. A result
 * that shows every match says nothing extra, so one hit stays one line.
 */
function searchNotes(request: SearchRequest, total: number, shown: number): string[] {
	const notes: string[] = [];
	if (request.size > MAX_SEARCH_MATCHES) notes.push(`A search prints at most ${MAX_SEARCH_MATCHES} hits.`);
	if (request.offset >= total)
		return [...notes, `Offset ${request.offset} is past the end; there are ${total} matching items.`];
	const last = request.offset + shown;
	if (request.offset === 0) {
		// Counting from the start already says how many matches exist, so a window that stops short reports them.
		if (total > shown) notes.push(`Showing the first ${shown} of ${total} matching items.`);
		return notes;
	}
	notes.push(`Showing hits ${request.offset + 1}-${last} of ${total} matching items.`);
	if (last < total) {
		notes.push(`${total - last} more matching items remain; pass offset to page past them.`);
	}
	return notes;
}

/** Why nothing matched, naming the filter when one was set: the text may well be there, only outside what the call kept. */
function noMatchLine(query: string, request: SearchRequest): string {
	const narrowed = [
		request.kind === undefined ? undefined : `of kind ${request.kind}`,
		request.state === undefined ? undefined : `in state ${request.state}`,
	].filter((part) => part !== undefined);
	const among = narrowed.length === 0 ? "" : ` among items ${narrowed.join(" ")}`;
	return `No matches for "${query}"${among}.`;
}

/** One line of matches: the item's id, how many times its text carries the query, its label, its edit state or read-only, and a window around the first match. */
function hitLine(hit: SearchHit): string {
	const occurrences = `${hit.occurrences} occurrence${hit.occurrences === 1 ? "" : "s"}`;
	return `${hit.item.id} (${occurrences}) ${itemLabel(hit.item)} [${hit.item.editable ? hit.item.state : "read-only"}] | ${hit.snippet}`;
}

function itemLabel(item: ContextItem): string {
	return item.kind === "tool_result" ? `${item.kind} ${item.toolName}${item.isError ? " (error)" : ""}` : item.kind;
}

/**
 * The size the whole context costs now, against the model's window: the number the per-item lines cannot
 * give, since they leave out the system prompt and messages that have not been sent yet.
 */
function contextTotalLine(tokens: number, contextWindow: number, itemCount: number): string {
	const items = `${itemCount} item${itemCount === 1 ? "" : "s"}`;
	if (contextWindow <= 0) return `Context: ${tokens} tokens across ${items}.`;
	const percent = Math.round((tokens / contextWindow) * 100);
	return `Context: ${tokens} of ${contextWindow} tokens (${percent}%), ${contextWindow - tokens} free, across ${items}.`;
}

/**
 * The prune nudge, when the context is large enough to matter: at the configured fraction of the
 * compaction threshold, or at a fixed token budget. Riding on the size output costs no extra round trip.
 */
function pruneNudge(
	tokens: number,
	threshold: number | null | undefined,
	pruning: ContextPruningRule | undefined,
): string | undefined {
	if (pruning === undefined || !pruning.enabled) return undefined;
	if (pruning.tokens !== undefined) {
		return tokens >= pruning.tokens
			? `Context is over the pruning budget of ${pruning.tokens} tokens. Prune with omit or replace to make room.`
			: undefined;
	}
	if (threshold === undefined || threshold === null || tokens < pruning.fraction * threshold) return undefined;
	return `Context is at ${Math.round((tokens / threshold) * 100)}% of the compaction threshold. Prune with omit or replace to make room.`;
}

/** Append one edit for every entry of each target's group, and return the entries it changed. */
function applyToGroups(
	view: ReturnType<typeof buildContextBranchView>,
	api: Pick<ExtensionAPI, "appendContextEdit">,
	targets: readonly string[],
	edit: ContextEditInput,
): string[] {
	const edited: string[] = [];
	for (const target of targets) {
		for (const id of targetGroupIds(view, target)) {
			if (edited.includes(id)) continue;
			api.appendContextEdit(id, edit);
			edited.push(id);
		}
	}
	return edited;
}

/** Append a content edit for one target, refusing an assistant message whose tool calls still have results. */
function replaceTarget(
	view: ReturnType<typeof buildContextBranchView>,
	api: Pick<ExtensionAPI, "appendContextEdit">,
	target: string,
	content: string,
): void {
	if (content.length > MAX_REPLACEMENT_CHARS) {
		throw new Error(`Replacement is ${content.length} characters; the limit is ${MAX_REPLACEMENT_CHARS}`);
	}
	const entry = view.entryById.get(target);
	if (
		entry?.type === "message" &&
		entry.message.role === "assistant" &&
		entry.message.content.some((block) => block.type === "toolCall")
	) {
		throw new Error(`Entry ${target} is an assistant message with tool calls; omit that attempt instead`);
	}
	api.appendContextEdit(target, { kind: "replace", content });
}

/** The token change an edit made: a restore puts context back, so the second half names the direction. */
function tokenDeltaLine(before: number, after: number, delta: number): string {
	return `Tokens ${before} -> ${after}, ${delta >= 0 ? `freed ${delta}` : `added ${-delta}`}`;
}

/** Projected context tokens now, including any edits appended since the last call. */
function projectedTokens(sessionManager: ReadonlySessionManager): number {
	return estimateProjectedContextTokens(sessionManager.buildSessionProjection(), sessionManager.getBranch()).tokens;
}
