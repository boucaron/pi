/**
 * The `context` tool: lets the model omit items from its own context or replace their content, with
 * append-only edits, so the session keeps everything and the next request sees less.
 */

import type { TextContent } from "@earendil-works/pi-ai";
import { type Static, Type } from "typebox";
import { estimateProjectedContextTokens } from "../../core/compaction/compaction.ts";
import type { ExtensionAPI, ToolDefinition } from "../../core/extensions/types.ts";
import type { ReadonlySessionManager } from "../../core/session-manager.ts";
import { buildContextBranchView, currentAttemptIds, omitGroupIds } from "./items.ts";

export const CONTEXT_TOOL_NAME = "context";

/** Most targets one call may name, so one call cannot rewrite the whole context. */
export const MAX_TARGETS_PER_CALL = 20;

/** Longest replacement text one edit may carry. */
export const MAX_REPLACEMENT_CHARS = 10_000;

// One flat object, not a union of per-action objects: some providers build tool grammars from the
// schema (llama.cpp does not support anyOf), and a top-level anyOf made them send empty arguments.
// The cross-field rules (omit needs targets, replace needs target and content) are wire input the
// schema cannot express, so execute() checks them.
export const contextSchema = Type.Object({
	action: Type.Unsafe<"list" | "omit" | "replace">({
		type: "string",
		enum: ["list", "omit", "replace"],
		description: "list: print items with their entry ids; omit: drop targets; replace: swap one item's content",
	}),
	targets: Type.Optional(
		Type.Array(Type.String({ description: "Entry id from context list, for action omit" }), { minItems: 1 }),
	),
	target: Type.Optional(Type.String({ description: "Entry id from context list, for action replace" })),
	content: Type.Optional(Type.String({ description: "Content the model should see instead, for action replace" })),
});

export type ContextToolParams = Static<typeof contextSchema>;

export interface ContextToolDetails {
	/** Entry ids omitted from the model context. */
	omitted: string[];
	/** Entry ids whose content was replaced. */
	replaced: string[];
	/** Tokens the edits take out of the projected context. */
	tokensFreed: number;
}

/** The tool's answer: text for the model, plus what the call changed. */
interface ContextToolResult {
	content: TextContent[];
	details: ContextToolDetails;
}

export interface ContextToolOptions {
	/** Appends the edits. The extension factory passes `pi`; a definition without it refuses to edit. */
	api?: Pick<ExtensionAPI, "appendContextEdit">;
}

/** The `context` tool definition. Registered inactive; the caller supplies the API that appends edits. */
export function createContextToolDefinition(
	options: ContextToolOptions = {},
): ToolDefinition<typeof contextSchema, ContextToolDetails> {
	return {
		name: CONTEXT_TOOL_NAME,
		label: CONTEXT_TOOL_NAME,
		description:
			"Edit what you see of this conversation: list items with their entry ids, omit items you no longer need, or replace the content of one item with a shorter version. Omitted items stay in the session; the next request only sees the result of your edits.",
		promptSnippet: "List, omit, or replace items in the context you see",
		parameters: contextSchema,
		// Editing context is not something scripts need; it changes what the model sees.
		exposure: "model-only",
		// Edits change what the model sees and reach no other tool.
		reachesTools: () => [],
		promptGuidelines: [
			`Use ${CONTEXT_TOOL_NAME} to drop failed attempts and dead ends, and to shorten tool output you have already used.`,
			`Call ${CONTEXT_TOOL_NAME} with action "list" first to get entry ids.`,
			`Use action "replace" on one item when its output is large but still useful, and action "omit" when the whole attempt is finished.`,
			`Never edit the items of the request that is running now.`,
		],
		async execute(toolCallId, params, _signal, _onUpdate, ctx) {
			const sessionManager = ctx.sessionManager;
			const view = buildContextBranchView(sessionManager);
			if (params.action === "list") return listResult(view);

			const { api } = options;
			if (!api) throw new Error("the context tool was registered without an extension API");

			const edit = editOf(params);
			const targets = edit.action === "omit" ? edit.targets : [edit.target];
			if (targets.length > MAX_TARGETS_PER_CALL) {
				throw new Error(`At most ${MAX_TARGETS_PER_CALL} targets per call, got ${targets.length}`);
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
			const omitted: string[] = [];
			const replaced: string[] = [];
			if (edit.action === "omit") {
				omitted.push(...omitTargets(view, api, edit.targets));
			} else {
				replaceTarget(view, api, edit.target, edit.content);
				replaced.push(edit.target);
			}
			const tokensAfter = projectedTokens(sessionManager);
			const summary =
				edit.action === "omit"
					? `Omitted ${omitted.length} item${omitted.length === 1 ? "" : "s"}: ${omitted.join(", ")}`
					: `Replaced ${edit.target}`;
			return {
				content: [
					{
						type: "text",
						text: `${summary}\nTokens ${tokensBefore} -> ${tokensAfter}, freed ${tokensBefore - tokensAfter}`,
					},
				],
				details: { omitted, replaced, tokensFreed: tokensBefore - tokensAfter },
			};
		},
	};
}

/** The edit a call performs. */
type ContextEdit =
	| { action: "omit"; targets: readonly string[] }
	| { action: "replace"; target: string; content: string };

/** The cross-field rules the flat schema cannot express: omit needs targets, replace needs target and content. Tool arguments are wire input, so they are checked here. */
function editOf(params: ContextToolParams): ContextEdit {
	if (params.action === "omit") {
		if (params.targets === undefined) throw new Error('action "omit" requires targets');
		return { action: "omit", targets: params.targets };
	}
	if (params.target === undefined) throw new Error('action "replace" requires target');
	if (params.content === undefined) throw new Error('action "replace" requires content');
	return { action: "replace", target: params.target, content: params.content };
}

/** One line per branch item: id, kind, tool and error for results, edit state, tokens, preview. */
function listResult(view: ReturnType<typeof buildContextBranchView>): ContextToolResult {
	const lines = view.items.map((item) => {
		const label =
			item.kind === "tool_result" ? `${item.kind} ${item.toolName}${item.isError ? " (error)" : ""}` : item.kind;
		return `${item.id} ${label} [${item.state}] ${item.tokens} tokens | ${item.preview || "(empty)"}`;
	});
	const text = lines.length === 0 ? "The context is empty." : `Context items:\n${lines.join("\n")}`;
	return { content: [{ type: "text", text }], details: { omitted: [], replaced: [], tokensFreed: 0 } };
}

/** Append a `null` edit for every entry of each target's group, and return the entries omitted. */
function omitTargets(
	view: ReturnType<typeof buildContextBranchView>,
	api: Pick<ExtensionAPI, "appendContextEdit">,
	targets: readonly string[],
): string[] {
	const omitted: string[] = [];
	for (const target of targets) {
		for (const id of omitGroupIds(view, target)) {
			if (omitted.includes(id)) continue;
			api.appendContextEdit(id, null);
			omitted.push(id);
		}
	}
	return omitted;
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
	api.appendContextEdit(target, { content });
}

/** Projected context tokens now, including any edits appended since the last call. */
function projectedTokens(sessionManager: ReadonlySessionManager): number {
	return estimateProjectedContextTokens(sessionManager.buildSessionProjection(), sessionManager.getBranch()).tokens;
}
