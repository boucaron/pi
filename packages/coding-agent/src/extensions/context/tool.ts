/**
 * The `context` tool: lets the model omit items from its own context, replace their content, restore
 * what it omitted, or search their text. Edits are append-only, so the session keeps everything and the
 * next request sees the result of the edits.
 */

import type { TextContent } from "@earendil-works/pi-ai";
import { type Static, Type } from "typebox";
import { estimateProjectedContextTokens } from "../../core/compaction/compaction.ts";
import type { ExtensionAPI, ExtensionToolContext, ToolDefinition } from "../../core/extensions/types.ts";
import type { ContextEditInput, ReadonlySessionManager } from "../../core/session-manager.ts";
import { buildContextBranchView, type ContextItem, currentAttemptIds, targetGroupIds } from "./items.ts";
import { MAX_SEARCH_MATCHES, type SearchHit, searchItems } from "./search.ts";

export const CONTEXT_TOOL_NAME = "context";

/** Most targets one `omit` call may name, so one call cannot drop the whole context. Each target expands to its attempt group, so the entries edited can be more. */
export const MAX_OMIT_TARGETS = 128;

/** Most targets one `restore` call may name: a restore puts tokens back, so it stays far below omit. */
export const MAX_RESTORE_TARGETS = 32;

/** Most items one `list` call prints, whatever `size` asks for. */
export const MAX_LIST_ITEMS = 32;

/** Longest replacement text one edit may carry. */
export const MAX_REPLACEMENT_CHARS = 10_000;

// One flat object, not a union of per-action objects: some providers build tool grammars from the
// schema (llama.cpp does not support anyOf), and a top-level anyOf made them send empty arguments.
// The cross-field rules (omit and restore need targets, replace needs target and content) are wire input
// the schema cannot express, so execute() checks them.
export const contextSchema = Type.Object({
	action: Type.Unsafe<"size" | "list" | "omit" | "replace" | "restore" | "search">({
		type: "string",
		enum: ["size", "list", "omit", "replace", "restore", "search"],
		description:
			"size: print only the context size, without items; list: print at most size items with their entry ids; omit: drop targets; replace: swap one item's content; restore: bring omitted targets back; search: find text across items",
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
	query: Type.Optional(Type.String({ description: "Text to look for, for action search" })),
	// Required for list (checked in execute, the schema cannot say "required per action"), so the list
	// output is bounded by the count the model itself names, and by MAX_LIST_ITEMS above that.
	size: Type.Optional(
		Type.Integer({
			minimum: 1,
			description: `Most items a list prints, oldest first, at most ${MAX_LIST_ITEMS}; required for list`,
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
			"Edit what you see of this conversation: report the context size, list items with their entry ids, omit items you no longer need, replace the content of one item with a shorter version, restore omitted items you need again, or search the items' text to recover dropped material. Nothing leaves the session; the next request only sees the result of your edits.",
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
			`Use action "replace" on one item when its output is large but still useful, and action "omit" when the whole attempt is finished.`,
			`omit and restore act on whole attempts: naming one entry of an attempt drops (or restores) the assistant entry and all its tool results, not just that entry`,
			`Use action "search" with a query to find text in the items, including ones you omitted earlier.`,
			`Use action "restore" on ids you omitted when you need their content again; it adds tokens back, and cannot bring back anything a compaction summarized away.`,
			`Never edit the items of the request that is running now.`,
		],
		async execute(toolCallId, params, _signal, _onUpdate, ctx) {
			const sessionManager = ctx.sessionManager;
			const view = buildContextBranchView(sessionManager);
			if (params.action === "size") return sizeResult(view, ctx, sessionManager, options.getPruning?.());
			if (params.action === "list")
				return listResult(view, ctx, sessionManager, options.getPruning?.(), listOf(params), params.includeOmitted);
			if (params.action === "search") return searchResult(view, params.query);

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
			const unknown = targets.filter((target) => !view.entryById.has(target));
			if (unknown.length > 0) throw new Error(`Unknown entry ids: ${unknown.join(", ")}`);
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

/**
 * At most `size` items, oldest first: the oldest items are the usual prune targets, so they are the ones
 * kept. Omitted items stay hidden unless asked for — they cost no context, so their lines are pure output
 * cost, and `search` finds their text anyway.
 */
function listResult(
	view: ReturnType<typeof buildContextBranchView>,
	ctx: ExtensionToolContext,
	sessionManager: ReadonlySessionManager,
	pruning: ContextPruningRule | undefined,
	size: number,
	includeOmitted: boolean | undefined,
): ContextToolResult {
	const shown = includeOmitted === true ? [...view.items] : view.items.filter((item) => item.state !== "omitted");
	const hidden = includeOmitted !== true && view.items.length > shown.length ? view.items.length - shown.length : 0;
	const limit = Math.min(size, MAX_LIST_ITEMS);
	const notes: string[] = [];
	if (hidden > 0) notes.push(`${itemCount(hidden)} omitted, not listed; pass includeOmitted to list them.`);
	if (size > MAX_LIST_ITEMS) notes.push(`A list prints at most ${MAX_LIST_ITEMS} items.`);
	if (shown.length > limit) notes.push(`Showing the first ${limit} of ${shown.length} items.`);
	const lines =
		shown.length === 0
			? notes.length > 0
				? notes
				: ["The context is empty."]
			: [
					"Context items:",
					...shown
						.slice(0, limit)
						.map(
							(item) =>
								`${item.id} ${itemLabel(item)} [${item.state}] ${item.tokens} tokens | ${item.preview || "(empty)"}`,
						),
					...notes,
				];
	return {
		content: [{ type: "text", text: [...sizeLines(view, ctx, sessionManager, pruning), ...lines].join("\n") }],
		details: { omitted: [], replaced: [], restored: [], tokensFreed: 0 },
	};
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

/** One line of matches: the item's id, label, edit state, and a window of its text around the match. */
function searchResult(view: ReturnType<typeof buildContextBranchView>, query: string | undefined): ContextToolResult {
	const trimmed = query?.trim() ?? "";
	if (trimmed === "") throw new Error('action "search" requires a non-empty query');
	const { hits, matches } = searchItems(view, trimmed);
	const capped = matches > hits.length ? [`Showing the first ${MAX_SEARCH_MATCHES} of ${matches} matches.`] : [];
	const lines = hits.length === 0 ? [`No matches for "${trimmed}".`] : [...hits.map(hitLine), ...capped];
	return {
		content: [{ type: "text", text: lines.join("\n") }],
		details: { omitted: [], replaced: [], restored: [], tokensFreed: 0 },
	};
}

function hitLine(hit: SearchHit): string {
	return `${hit.item.id} ${itemLabel(hit.item)} [${hit.item.state}] | ${hit.snippet}`;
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
