import type {
	AssistantMessage,
	JsonObject,
	TextContent,
	ThinkingContent,
	ToolCall,
	ToolResultMessage,
	Usage,
	UserMessage,
} from "@earendil-works/pi-ai";
import { validateToolArguments } from "@earendil-works/pi-ai/utils/validation";
import { describe, expect, it } from "vitest";
import type { ContextEditInput, ContextUsage, ExtensionToolContext } from "../../src/core/extensions/types.ts";
import type { BashExecutionMessage } from "../../src/core/messages.ts";
import { SessionManager } from "../../src/core/session-manager.ts";
import { buildContextBranchView, currentAttemptIds, targetGroupIds } from "../../src/extensions/context/items.ts";
import { MAX_SEARCH_MATCHES } from "../../src/extensions/context/search.ts";
import {
	CONTEXT_TOOL_NAME,
	type ContextPruningRule,
	type ContextToolDetails,
	type ContextToolParams,
	contextSchema,
	createContextToolDefinition,
	MAX_LIST_ITEMS,
	MAX_OMIT_TARGETS,
	MAX_QUERY_CHARS,
	MAX_REPLACEMENT_CHARS,
	MAX_RESTORE_TARGETS,
} from "../../src/extensions/context/tool.ts";

/** Zero usage keeps the token estimates content-based, so an edit's effect on tokens is observable. */
const usage: Usage = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

function userMessage(text: string): UserMessage {
	return { role: "user", content: [{ type: "text", text }], timestamp: 1 };
}

/** An assistant entry: what it said, the calls it made, and — when given — the thinking it did before them. */
function assistantMessage(text: string, toolCalls: ToolCall[] = [], thinking?: string): AssistantMessage {
	const blocks: (TextContent | ThinkingContent | ToolCall)[] = [];
	if (thinking !== undefined) blocks.push({ type: "thinking", thinking });
	blocks.push({ type: "text", text }, ...toolCalls);
	return {
		role: "assistant",
		content: blocks,
		api: "openai_responses",
		provider: "openai",
		model: "gpt-5",
		usage,
		stopReason: toolCalls.length === 0 ? "stop" : "toolUse",
		timestamp: 2,
	};
}

// `arguments` is a reserved parameter name in strict mode, so the caller's arguments arrive as `args`.
function toolCall(id: string, name: string, args: JsonObject = { path: "a.ts" }): ToolCall {
	return { type: "toolCall", id, name, arguments: args };
}

function toolResultMessage(toolCallId: string, text: string, isError: boolean): ToolResultMessage {
	return {
		role: "toolResult",
		toolCallId,
		toolName: "bash",
		content: [{ type: "text", text }],
		isError,
		timestamp: 3,
	};
}

function bashExecutionMessage(command = "ls", output = "a.ts b.ts"): BashExecutionMessage {
	return {
		role: "bashExecution",
		command,
		output,
		exitCode: 0,
		cancelled: false,
		truncated: false,
		timestamp: 4,
	};
}

/** A session with a compaction (keeping every earlier entry), a system message, and a bash execution after it. */
function createSessionWithReadOnlyEntries(): { sessionManager: SessionManager; compactionId: string } {
	const sessionManager = SessionManager.inMemory();
	const userId = sessionManager.appendMessage(userMessage("run the tests"));
	sessionManager.appendMessage(assistantMessage("let me run them", [toolCall("call_1", "bash")]));
	sessionManager.appendMessage(toolResultMessage("call_1", "command not found", true));
	const compactionId = sessionManager.appendCompaction("summary of earlier work", userId, 100);
	sessionManager.appendMessage({ role: "system", content: "be concise", timestamp: 4 });
	sessionManager.appendMessage(bashExecutionMessage());
	return { sessionManager, compactionId };
}

/** A session with one finished attempt: a user request, an assistant call, and its failed result. */
function createSession(): SessionManager {
	const sessionManager = SessionManager.inMemory();
	sessionManager.appendMessage(userMessage("run the tests"));
	sessionManager.appendMessage(assistantMessage("let me run them", [toolCall("call_1", "bash")]));
	sessionManager.appendMessage(toolResultMessage("call_1", "command not found", true));
	return sessionManager;
}

/** Run the tool against a session, recording the edits it appends. */
async function execute(
	sessionManager: SessionManager,
	params: ContextToolParams,
	options: { toolCallId?: string; contextUsage?: ContextUsage; pruning?: ContextPruningRule } = {},
): Promise<{
	text: string;
	details: ContextToolDetails;
	edits: { targetId: string; edit: ContextEditInput }[];
}> {
	const edits: { targetId: string; edit: ContextEditInput }[] = [];
	const pruning = options.pruning;
	const tool = createContextToolDefinition({
		api: {
			appendContextEdit: (targetId, edit) => {
				edits.push({ targetId, edit });
				return sessionManager.appendContextEdit(targetId, edit);
			},
		},
		getPruning: pruning === undefined ? undefined : () => pruning,
	});
	const result = await tool.execute(options.toolCallId ?? "call_current", params, undefined, undefined, {
		sessionManager,
		getContextUsage: () => options.contextUsage,
	} as unknown as ExtensionToolContext);
	const text = result.content.map((block) => (block.type === "text" ? block.text : "")).join("\n");
	return { text, details: result.details, edits };
}

describe("context items", () => {
	it("describes each branch entry with its kind, tool flags, tokens, preview, and edit state", () => {
		const sessionManager = createSession();
		const view = buildContextBranchView(sessionManager);

		expect(view.items.map((item) => item.kind)).toEqual(["user", "assistant", "tool_result"]);
		const [user, assistant, result] = view.items;
		expect(user.state).toBe("projected");
		expect(user.preview).toBe("run the tests");
		expect(assistant.preview).toContain("[calls: bash]");
		expect(result.toolName).toBe("bash");
		expect(result.isError).toBe(true);
		expect(result.tokens).toBeGreaterThan(0);

		const resultId = result.id;
		sessionManager.appendContextEdit(resultId, { kind: "omit" });
		sessionManager.appendContextEdit(user.id, { kind: "replace", content: "run the tests, quietly" });
		const edited = buildContextBranchView(sessionManager);
		expect(edited.items.find((item) => item.id === resultId)?.state).toBe("omitted");
		expect(edited.items.find((item) => item.id === resultId)?.tokens).toBe(0);
		expect(edited.items.find((item) => item.id === user.id)?.state).toBe("replaced");
	});

	it("expands an omit target to its whole attempt group", () => {
		const sessionManager = createSession();
		const view = buildContextBranchView(sessionManager);
		const [user, assistant, result] = view.items;

		expect(targetGroupIds(view, assistant.id)).toEqual([assistant.id, result.id]);
		expect(targetGroupIds(view, result.id)).toEqual([assistant.id, result.id]);
		expect(targetGroupIds(view, user.id)).toEqual([user.id]);
	});

	it("names the entries of the attempt currently running", () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("go"));
		sessionManager.appendMessage(assistantMessage("working", [toolCall("call_current", "bash")]));
		const view = buildContextBranchView(sessionManager);

		expect(currentAttemptIds(view, "call_current")).toEqual([view.items[1].id]);
		expect(currentAttemptIds(view, "call_unknown")).toEqual([]);
	});

	it("lists every context entry kind and marks non-editable entries read-only", () => {
		const sessionManager = SessionManager.inMemory();
		const userId = sessionManager.appendMessage(userMessage("run the tests"));
		sessionManager.appendMessage(assistantMessage("let me run them", [toolCall("call_1", "bash")]));
		sessionManager.appendMessage(toolResultMessage("call_1", "command not found", true));
		sessionManager.appendCustomMessageEntry("note", "a note", true);
		const compactionId = sessionManager.appendCompaction("earlier work", userId, 100);
		sessionManager.appendMessage({ role: "system", content: "be concise", timestamp: 4 });
		sessionManager.appendMessage(bashExecutionMessage());

		const view = buildContextBranchView(sessionManager);

		expect(view.items.map((item) => item.kind)).toEqual([
			"compaction",
			"user",
			"assistant",
			"tool_result",
			"custom",
			"system",
			"bash_execution",
		]);
		expect(view.items.map((item) => item.editable)).toEqual([false, true, true, true, true, false, false]);
		expect(view.items.find((item) => item.id === compactionId)?.state).toBe("projected");
		// entryById holds only the entries an edit may target; listEntryById holds every listed item, so search reaches all of them.
		expect([...view.entryById.keys()]).toEqual(view.items.filter((item) => item.editable).map((item) => item.id));
		expect([...view.listEntryById.keys()]).toEqual(view.items.map((item) => item.id));
	});
});

describe("context tool edits", () => {
	it("omits the whole attempt group and reports the tokens it freed", async () => {
		const sessionManager = createSession();
		const view = buildContextBranchView(sessionManager);
		const resultId = view.items[2].id;

		const { text, details, edits } = await execute(sessionManager, { action: "omit", targets: [resultId] });

		expect(edits.map((edit) => edit.targetId)).toEqual([view.items[1].id, resultId]);
		expect(details.omitted).toEqual([view.items[1].id, resultId]);
		expect(details.tokensFreed).toBeGreaterThan(0);
		expect(text).toContain(`Tokens`);
		expect(sessionManager.buildSessionProjection().messages.some((message) => message.role === "toolResult")).toBe(
			false,
		);
	});

	it("lists items with their ids so a later call can name them", async () => {
		const sessionManager = createSession();
		const { text, details } = await execute(sessionManager, { action: "list", size: 10 });

		expect(text).toContain("user");
		expect(text).toContain("tool_result bash (error)");
		expect(text).toContain("[projected]");
		expect(details).toEqual({ omitted: [], replaced: [], restored: [], tokensFreed: 0 });
	});

	it("requires a size on list", async () => {
		const sessionManager = createSession();

		await expect(execute(sessionManager, { action: "list" })).rejects.toThrow(/requires size/);
	});

	it("cuts the list to the size and says how many items it left out", async () => {
		const sessionManager = SessionManager.inMemory();
		for (let index = 0; index < 12; index++) sessionManager.appendMessage(userMessage(`question ${index}`));

		const { text } = await execute(sessionManager, { action: "list", size: 5 });

		expect(text).toContain("Showing the first 5 of 12 items.");
		// Total line, item header, five item lines, the notice.
		expect(text.split("\n").length).toBe(8);
	});

	it("pages past the items already listed with offset", async () => {
		const sessionManager = SessionManager.inMemory();
		for (let index = 0; index < 12; index++) sessionManager.appendMessage(userMessage(`question ${index}`));

		const { text } = await execute(sessionManager, { action: "list", size: 5, offset: 7 });

		expect(text).toContain("Showing items 8-12 of 12 items.");
		expect(text).toContain("question 7");
		expect(text).not.toContain("question 6");
	});

	it("says when the offset is past the end of the list", async () => {
		const sessionManager = SessionManager.inMemory();
		for (let index = 0; index < 12; index++) sessionManager.appendMessage(userMessage(`question ${index}`));

		const { text } = await execute(sessionManager, { action: "list", size: 5, offset: 20 });

		expect(text).toContain("Offset 20 is past the end; the list has 12 items.");
	});

	it("filters the list to one kind", async () => {
		const sessionManager = createSession();

		const { text } = await execute(sessionManager, { action: "list", size: 10, kind: "tool_result" });

		expect(text).toContain("tool_result bash (error) [projected]");
		expect(text).not.toContain("run the tests");
		expect(text).not.toContain("[calls: bash]");
	});

	it("says when the kind filter matches nothing", async () => {
		const sessionManager = createSession();

		const { text } = await execute(sessionManager, { action: "list", size: 10, kind: "compaction" });

		expect(text).toContain("No items of kind compaction.");
		expect(text).not.toContain("The context is empty.");
	});

	it("lists every context entry and marks non-editable ones read-only", async () => {
		const { sessionManager } = createSessionWithReadOnlyEntries();

		const { text } = await execute(sessionManager, { action: "list", size: 10 });

		expect(text).toContain("compaction [read-only]");
		expect(text).toContain("system [read-only]");
		expect(text).toContain("bash_execution [read-only]");
		expect(text).toContain("user [projected]");
		expect(text).toContain("tool_result bash (error) [projected]");
	});

	it("caps the list below a size above the cap and says so", async () => {
		const items = MAX_LIST_ITEMS + 5;
		const sessionManager = SessionManager.inMemory();
		for (let index = 0; index < items; index++) sessionManager.appendMessage(userMessage(`question ${index}`));

		const { text } = await execute(sessionManager, { action: "list", size: items });

		expect(text).toContain(`A list prints at most ${MAX_LIST_ITEMS} items.`);
		expect(text).toContain(`Showing the first ${MAX_LIST_ITEMS} of ${items} items.`);
		// Total line, item header, capped item lines, the two notices.
		expect(text.split("\n").length).toBe(MAX_LIST_ITEMS + 4);
	});

	it("hides omitted items unless the call asks for them", async () => {
		const sessionManager = createSession();
		const view = buildContextBranchView(sessionManager);
		await execute(sessionManager, { action: "omit", targets: [view.items[2].id] });

		const { text } = await execute(sessionManager, { action: "list", size: 10 });
		expect(text).toContain("2 items omitted, not listed");
		expect(text).not.toContain(view.items[2].id);

		const listed = await execute(sessionManager, { action: "list", size: 10, includeOmitted: true });
		expect(listed.text).toContain(view.items[2].id);
		expect(listed.text).toContain("[omitted]");
		expect(listed.text).not.toContain("not listed");
	});

	it("does not call a fully omitted context empty when its items are hidden", async () => {
		const sessionManager = createSession();
		const view = buildContextBranchView(sessionManager);
		await execute(sessionManager, { action: "omit", targets: [view.items[0].id, view.items[1].id] });

		const { text } = await execute(sessionManager, { action: "list", size: 10 });
		expect(text).not.toContain("The context is empty.");
		expect(text).toContain("3 items omitted, not listed");
	});

	it("reports the context total against the model's window", async () => {
		const sessionManager = createSession();
		const { text } = await execute(
			sessionManager,
			{ action: "list", size: 10 },
			{
				contextUsage: { tokens: 90120, contextWindow: 200000, percent: 45, compactionThreshold: null },
			},
		);

		expect(text.startsWith("Context: 90120 of 200000 tokens (45%), 109880 free, across 3 items.\n")).toBe(true);
	});

	it("reports the size without any item line", async () => {
		const sessionManager = createSession();
		const { text, details } = await execute(sessionManager, { action: "size" });

		expect(text).toMatch(/^Context: [1-9]\d* tokens across 3 items\.$/);
		expect(text).not.toContain("user");
		expect(text).not.toContain("Context items:");
		expect(details).toEqual({ omitted: [], replaced: [], restored: [], tokensFreed: 0 });
	});

	it("reports free tokens against the window on size", async () => {
		const sessionManager = createSession();
		const { text } = await execute(
			sessionManager,
			{ action: "size" },
			{ contextUsage: { tokens: 90120, contextWindow: 200000, percent: 45, compactionThreshold: null } },
		);

		expect(text).toBe("Context: 90120 of 200000 tokens (45%), 109880 free, across 3 items.");
	});

	it("nudges on size when the context passes the fixed token budget", async () => {
		const sessionManager = createSession();
		const pruning: ContextPruningRule = { enabled: true, fraction: 0.75, tokens: 10 };

		const { text } = await execute(sessionManager, { action: "size" }, { pruning });
		expect(text).toContain("pruning budget of 10 tokens");
	});

	it("estimates the total itself when the provider's count is unknown", async () => {
		const sessionManager = createSession();
		const { text } = await execute(
			sessionManager,
			{ action: "list", size: 10 },
			{
				contextUsage: { tokens: null, contextWindow: 200000, percent: null, compactionThreshold: null },
			},
		);

		expect(text).toMatch(/^Context: [1-9]\d* of 200000 tokens \(\d+%\), \d+ free, across 3 items\./);
	});

	it("leaves out the window when the session reports no usage", async () => {
		const sessionManager = createSession();
		const { text } = await execute(sessionManager, { action: "list", size: 10 });

		expect(text.startsWith("Context: ")).toBe(true);
		expect(text).toMatch(/^Context: [1-9]\d* tokens across 3 items\./);
	});

	it("nudges to prune when the context passes the fixed token budget", async () => {
		const sessionManager = createSession();
		const pruning: ContextPruningRule = { enabled: true, fraction: 0.75, tokens: 10 };

		const { text } = await execute(sessionManager, { action: "list", size: 10 }, { pruning });
		expect(text).toContain("pruning budget of 10 tokens");
	});

	it("fires the budget nudge even with no compaction threshold", async () => {
		const sessionManager = createSession();
		const pruning: ContextPruningRule = { enabled: true, fraction: 0.75, tokens: 10 };

		const { text } = await execute(
			sessionManager,
			{ action: "list", size: 10 },
			{ contextUsage: { tokens: 50, contextWindow: 200000, percent: 0, compactionThreshold: null }, pruning },
		);
		expect(text).toContain("pruning budget of 10 tokens");
	});

	it("stays quiet below the budget and the threshold fraction", async () => {
		const sessionManager = createSession();
		const pruning: ContextPruningRule = { enabled: true, fraction: 0.75, tokens: 100_000 };

		const { text } = await execute(
			sessionManager,
			{ action: "list", size: 10 },
			{
				contextUsage: { tokens: 90_000, contextWindow: 200_000, percent: 45, compactionThreshold: 100_000 },
				pruning,
			},
		);
		expect(text).not.toContain("Prune with omit");
	});

	it("fires the threshold nudge at the configured fraction", async () => {
		const sessionManager = createSession();
		const pruning: ContextPruningRule = { enabled: true, fraction: 0.75 };

		const { text } = await execute(
			sessionManager,
			{ action: "list", size: 10 },
			{
				contextUsage: { tokens: 90_000, contextWindow: 200_000, percent: 45, compactionThreshold: 100_000 },
				pruning,
			},
		);
		expect(text).toContain("at 90% of the compaction threshold");
	});

	it("never nudges when pruning is disabled", async () => {
		const sessionManager = createSession();
		const pruning: ContextPruningRule = { enabled: false, fraction: 0, tokens: 0 };

		const { text } = await execute(sessionManager, { action: "list", size: 10 }, { pruning });
		expect(text).not.toContain("Prune with omit");
	});

	it("replaces one item's content", async () => {
		const sessionManager = createSession();
		const resultId = buildContextBranchView(sessionManager).items[2].id;

		const { details, edits } = await execute(sessionManager, {
			action: "replace",
			target: resultId,
			content: "failed: command not found",
		});

		expect(edits).toEqual([{ targetId: resultId, edit: { kind: "replace", content: "failed: command not found" } }]);
		expect(details.replaced).toEqual([resultId]);
	});

	it("restores omitted items and reports the tokens it adds back", async () => {
		const sessionManager = createSession();
		const view = buildContextBranchView(sessionManager);
		const resultId = view.items[2].id;

		await execute(sessionManager, { action: "omit", targets: [resultId] });
		const { text, details, edits } = await execute(sessionManager, { action: "restore", targets: [resultId] });

		expect(edits.map((edit) => edit.edit)).toEqual([{ kind: "restore" }, { kind: "restore" }]);
		expect(details.restored).toEqual([view.items[1].id, resultId]);
		expect(details.tokensFreed).toBeLessThan(0);
		expect(text).toContain("added");
		expect(sessionManager.buildSessionProjection().messages.some((message) => message.role === "toolResult")).toBe(
			true,
		);
	});

	it("reports a restored item as projected again", async () => {
		const sessionManager = createSession();
		const view = buildContextBranchView(sessionManager);
		const resultId = view.items[2].id;

		await execute(sessionManager, { action: "omit", targets: [resultId] });
		expect(buildContextBranchView(sessionManager).items.find((item) => item.id === resultId)?.state).toBe("omitted");

		await execute(sessionManager, { action: "restore", targets: [resultId] });
		expect(buildContextBranchView(sessionManager).items.find((item) => item.id === resultId)?.state).toBe(
			"projected",
		);
	});

	it("refuses to replace an assistant message that has tool calls", async () => {
		const sessionManager = createSession();
		const assistantId = buildContextBranchView(sessionManager).items[1].id;

		await expect(
			execute(
				sessionManager,
				{ action: "replace", target: assistantId, content: "short" },
				{ toolCallId: "call_other" },
			),
		).rejects.toThrow(/assistant message with tool calls/);
	});

	it("refuses targets of the attempt that is running now", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("go"));
		const assistantId = sessionManager.appendMessage(assistantMessage("working", [toolCall("call_current", "bash")]));
		const resultId = sessionManager.appendMessage(toolResultMessage("call_current", "done", false));

		await expect(execute(sessionManager, { action: "omit", targets: [assistantId] })).rejects.toThrow(
			/belong to the request that is running now/,
		);
		await expect(execute(sessionManager, { action: "omit", targets: [resultId] })).rejects.toThrow(
			/belong to the request that is running now/,
		);
	});

	it("names the fields each action needs", async () => {
		const sessionManager = createSession();

		await expect(execute(sessionManager, { action: "omit" })).rejects.toThrow(/requires targets/);
		await expect(execute(sessionManager, { action: "restore" })).rejects.toThrow(/requires targets/);
		await expect(execute(sessionManager, { action: "replace" })).rejects.toThrow(/requires target/);
		await expect(execute(sessionManager, { action: "replace", target: "x" })).rejects.toThrow(/requires content/);
	});

	it("names unknown entry ids", async () => {
		const sessionManager = createSession();

		await expect(execute(sessionManager, { action: "omit", targets: ["deadbeef"] })).rejects.toThrow(
			/Unknown entry ids: deadbeef/,
		);
	});

	it("refuses to edit entries that are not editable", async () => {
		const { sessionManager, compactionId } = createSessionWithReadOnlyEntries();

		await expect(execute(sessionManager, { action: "omit", targets: [compactionId] })).rejects.toThrow(
			/are not editable/,
		);
	});

	it("caps the targets of one omit call above the restore cap", async () => {
		const sessionManager = createSession();
		const targets = Array.from({ length: MAX_OMIT_TARGETS + 1 }, (_, index) => `dead${index}`);

		await expect(execute(sessionManager, { action: "omit", targets })).rejects.toThrow(
			new RegExp(`At most ${MAX_OMIT_TARGETS} targets per call`),
		);
	});

	it("caps the targets of one restore call well below omit", async () => {
		const sessionManager = createSession();
		const targets = Array.from({ length: MAX_RESTORE_TARGETS + 1 }, (_, index) => `dead${index}`);

		await expect(execute(sessionManager, { action: "restore", targets })).rejects.toThrow(
			new RegExp(`At most ${MAX_RESTORE_TARGETS} targets per call`),
		);
	});

	it("searches item text case-insensitively and marks the match", async () => {
		const sessionManager = createSession();

		const { text, details } = await execute(sessionManager, { action: "search", query: "COMMAND" });

		expect(text).toContain("(1 occurrence) tool_result bash (error) [projected] | ");
		expect(text).toContain(">>command<< not found");
		expect(details).toEqual({ omitted: [], replaced: [], restored: [], tokensFreed: 0 });
	});

	it("reports no matches", async () => {
		const sessionManager = createSession();

		const { text } = await execute(sessionManager, { action: "search", query: "zzz" });

		expect(text).toBe('No matches for "zzz".');
	});

	it("matches a query whose whitespace differs from the item's", async () => {
		const sessionManager = SessionManager.inMemory();
		// Item text is collapsed to one line, so a query carrying the break or the double space has to be collapsed too.
		sessionManager.appendMessage(userMessage("run the tests\nquietly"));

		const newline = await execute(sessionManager, { action: "search", query: "tests\nquietly" });
		expect(newline.text).toContain(">>tests quietly<<");
		expect(newline.text).not.toContain("No matches");

		const doubled = await execute(sessionManager, { action: "search", query: "tests   quietly" });
		expect(doubled.text).toContain(">>tests quietly<<");
		expect(doubled.text).not.toContain("No matches");
	});

	it("reports the query collapsed to one line when nothing matched", async () => {
		const sessionManager = createSession();

		const { text } = await execute(sessionManager, { action: "search", query: "zzz\n   zzz" });

		expect(text).toBe('No matches for "zzz zzz".');
	});

	it("counts every occurrence of the query in one item", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("needle needle and needle again"));
		sessionManager.appendMessage(userMessage("one needle"));

		const { text } = await execute(sessionManager, { action: "search", query: "needle" });

		expect(text).toContain("(3 occurrences)");
		expect(text).toContain("(1 occurrence)");
		// One hit line per item, so three occurrences in one item stay one line.
		expect(text.split("\n").length).toBe(2);
	});

	it("counts overlapping repeats as one occurrence", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("aaa"));

		const { text } = await execute(sessionManager, { action: "search", query: "aa" });

		// Counting continues where the first match ends, so "aaa" carries "aa" once, not twice.
		expect(text).toContain("(1 occurrence)");
		expect(text).toContain(">>aa<<a");
	});

	it("marks matches in the item's own case when lowercasing changes code-unit counts", async () => {
		const sessionManager = SessionManager.inMemory();
		// "İ" lowercases to i plus a combining dot — two code units — so an index found on lowered text drifts from the original.
		sessionManager.appendMessage(userMessage("İ İstanbul"));
		sessionManager.appendMessage(userMessage("İstanbula"));

		const { text } = await execute(sessionManager, { action: "search", query: "İstanbul" });

		// Without the correction the first marker starts mid-match and surrounds only its tail: "İ İ>>stanbul<<".
		expect(text).toContain("| İ >>İstanbul<<");
		// And the second item's marked span would run past the match: ">>İstanbula<<" instead of stopping before the trailing "a".
		expect(text).toContain("| >>İstanbul<<a");
	});

	it("searches read-only items and labels them read-only", async () => {
		const { sessionManager, compactionId } = createSessionWithReadOnlyEntries();

		const summary = await execute(sessionManager, { action: "search", query: "earlier work" });
		expect(summary.text).toContain(`${compactionId} (1 occurrence) compaction [read-only] | `);
		expect(summary.text).toContain(">>earlier work<<");

		const system = await execute(sessionManager, { action: "search", query: "be concise" });
		expect(system.text).toContain("system [read-only]");

		const bash = await execute(sessionManager, { action: "search", query: "a.ts b.ts" });
		expect(bash.text).toContain("bash_execution [read-only]");
	});

	it("refuses to omit or replace a read-only item search just found", async () => {
		const { sessionManager, compactionId } = createSessionWithReadOnlyEntries();

		const found = await execute(sessionManager, { action: "search", query: "earlier work" });
		expect(found.text).toContain(`${compactionId} (1 occurrence) compaction [read-only]`);

		await expect(execute(sessionManager, { action: "omit", targets: [compactionId] })).rejects.toThrow(
			/are not editable/,
		);
		await expect(
			execute(sessionManager, { action: "replace", target: compactionId, content: "shorter summary" }),
		).rejects.toThrow(/are not editable/);
	});

	it("searches a branch summary read-only", async () => {
		const sessionManager = SessionManager.inMemory();
		const userId = sessionManager.appendMessage(userMessage("run the tests"));
		const summaryId = sessionManager.branchWithSummary(userId, "what this path covered");

		const { text } = await execute(sessionManager, { action: "search", query: "this path" });

		expect(text).toContain(`${summaryId} (1 occurrence) branch_summary [read-only] | `);
		expect(text).toContain(">>this path<<");
	});

	it("requires a non-empty query", async () => {
		const sessionManager = createSession();

		await expect(execute(sessionManager, { action: "search" })).rejects.toThrow(/non-empty query/);
		await expect(execute(sessionManager, { action: "search", query: "   " })).rejects.toThrow(/non-empty query/);
		// Whitespace only collapses to nothing, so it is empty like the blank query above.
		await expect(execute(sessionManager, { action: "search", query: "\n  " })).rejects.toThrow(/non-empty query/);
	});

	it("caps the length of one search query", async () => {
		const sessionManager = createSession();

		await expect(
			execute(sessionManager, { action: "search", query: "x".repeat(MAX_QUERY_CHARS + 1) }),
		).rejects.toThrow(new RegExp(`Query is ${MAX_QUERY_CHARS + 1} characters; the limit is ${MAX_QUERY_CHARS}`));
		// A query at the cap is searched, so the bound bites only past it.
		const exact = await execute(sessionManager, { action: "search", query: "x".repeat(MAX_QUERY_CHARS) });
		expect(exact.text.startsWith("No matches")).toBe(true);
		// Interior whitespace survives collapsing, so "needle " plus the run stays over the cap.
		await expect(
			execute(sessionManager, { action: "search", query: `needle ${"x".repeat(MAX_QUERY_CHARS)}` }),
		).rejects.toThrow(new RegExp(`Query is ${MAX_QUERY_CHARS + 7} characters`));
	});

	it("measures the query after collapsing whitespace, so padding does not trip the cap", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("needle in one place"));

		// Two runs of spaces wider than the whole cap collapse to nothing around the six characters that are searched.
		const padded = await execute(sessionManager, {
			action: "search",
			query: `${" ".repeat(MAX_QUERY_CHARS)}needle${" ".repeat(MAX_QUERY_CHARS)}`,
		});

		expect(padded.text).toContain(">>needle<<");
		expect(padded.text).not.toContain("No matches");
	});

	it("caps the matches and says how many were cut off", async () => {
		const sessionManager = SessionManager.inMemory();
		for (let index = 0; index < MAX_SEARCH_MATCHES + 1; index++) {
			sessionManager.appendMessage(userMessage(`question with needle ${index}`));
		}

		const { text } = await execute(sessionManager, { action: "search", query: "needle" });

		expect(text).toContain(`Showing the first ${MAX_SEARCH_MATCHES} of ${MAX_SEARCH_MATCHES + 1} matching items.`);
		expect(text.split("\n").length).toBe(MAX_SEARCH_MATCHES + 1);
	});

	it("counts matching items, not their occurrences, in the cap line", async () => {
		const sessionManager = SessionManager.inMemory();
		const items = MAX_SEARCH_MATCHES + 2;
		for (let index = 0; index < items; index++) sessionManager.appendMessage(userMessage(`needle needle ${index}`));

		const { text } = await execute(sessionManager, { action: "search", query: "needle" });

		// Every item carries the query twice, but the number reported is items, not occurrences.
		expect(text).toContain("(2 occurrences)");
		expect(text).toContain(`Showing the first ${MAX_SEARCH_MATCHES} of ${items} matching items.`);
		expect(text.split("\n").length).toBe(MAX_SEARCH_MATCHES + 1);
	});

	it("searches tool-call arguments and thinking, while previews stay unchanged", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("open the config"));
		sessionManager.appendMessage(
			assistantMessage(
				"reading it",
				[toolCall("call_1", "read", { path: "config/settings.json" })],
				"the file holds the api keys",
			),
		);

		// A path only the model itself passed to read is findable, because the call's arguments are searched.
		const path = await execute(sessionManager, { action: "search", query: "config/settings.json" });
		expect(path.text).toContain("assistant [projected] | ");
		expect(path.text).toContain(">>config/settings.json<<");

		// So is what the model thought before it acted.
		const thinking = await execute(sessionManager, { action: "search", query: "api keys" });
		expect(thinking.text).toContain(">>api keys<<");

		// The list preview keeps only content text plus the tool names, so neither reaches it.
		const listed = await execute(sessionManager, { action: "list", size: 10 });
		expect(listed.text).toContain("[calls: read]");
		expect(listed.text).not.toContain("config/settings.json");
		expect(listed.text).not.toContain("api keys");
	});

	it("does not search the attempt that is running now", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("go"));
		// The running attempt carries the query in its own thinking and in the arguments it just wrote.
		sessionManager.appendMessage(
			assistantMessage(
				"working",
				[toolCall("call_current", "context", { action: "search", query: "zebra" })],
				"the zebra stripes",
			),
		);

		const { text } = await execute(
			sessionManager,
			{ action: "search", query: "zebra" },
			{ toolCallId: "call_current" },
		);

		expect(text).toBe('No matches for "zebra".');
	});

	it("still searches an earlier attempt carrying the same text", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("go"));
		const earlierId = sessionManager.appendMessage(
			assistantMessage("looking", [toolCall("call_1", "bash")], "the zebra stripes"),
		);
		sessionManager.appendMessage(toolResultMessage("call_1", "no stripe here", false));
		sessionManager.appendMessage(
			assistantMessage("working again", [toolCall("call_current", "context", { action: "search", query: "zebra" })]),
		);

		const { text } = await execute(
			sessionManager,
			{ action: "search", query: "zebra" },
			{ toolCallId: "call_current" },
		);

		// Only the earlier attempt matches: the running one carries the query in its arguments, but it is not searched.
		expect(text).toContain(`${earlierId} (1 occurrence) assistant [projected] | `);
		expect(text).toContain(">>zebra<<");
		expect(text.split("\n").length).toBe(1);
	});

	it("pages past the hits already shown with offset", async () => {
		const sessionManager = SessionManager.inMemory();
		for (let index = 0; index < 20; index++)
			sessionManager.appendMessage(userMessage(`question with needle ${index}`));

		const { text } = await execute(sessionManager, { action: "search", query: "needle", size: 5, offset: 10 });

		expect(text).toContain("Showing hits 11-15 of 20 matching items.");
		expect(text).toContain("5 more matching items remain; pass offset to page past them.");
		// Hit snippets mark the match, so a line names the item's own query text around it.
		expect(text).toContain(">>needle<< 14");
		expect(text).not.toContain(">>needle<< 9");
		// The window is five hit lines plus the tail lines, so nothing beyond it enters the context.
		expect(text.split("\n").length).toBe(7);
	});

	it("keeps the cap when size asks for more hits", async () => {
		const items = MAX_SEARCH_MATCHES + 5;
		const sessionManager = SessionManager.inMemory();
		for (let index = 0; index < items; index++)
			sessionManager.appendMessage(userMessage(`question with needle ${index}`));

		const { text } = await execute(sessionManager, { action: "search", query: "needle", size: items });

		expect(text).toContain(`A search prints at most ${MAX_SEARCH_MATCHES} hits.`);
		expect(text).toContain(`Showing the first ${MAX_SEARCH_MATCHES} of ${items} matching items.`);
		// Capped hit lines plus the two tail lines.
		expect(text.split("\n").length).toBe(MAX_SEARCH_MATCHES + 2);
	});

	it("narrows a search to one kind", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("needle 1"));
		sessionManager.appendMessage(userMessage("needle 2"));
		sessionManager.appendMessage(userMessage("needle 3"));
		sessionManager.appendMessage(bashExecutionMessage("ls", "needle in the output"));

		// Filters decide before matching, so the count names the filtered set: three user items match here, four without the filter.
		const { text } = await execute(sessionManager, { action: "search", query: "needle", kind: "user", size: 2 });

		expect(text).toContain("Showing the first 2 of 3 matching items.");
		expect(text).toContain(">>needle<< 2");
		expect(text.split("\n").length).toBe(3);

		const unfiltered = await execute(sessionManager, { action: "search", query: "needle", size: 2 });
		expect(unfiltered.text).toContain("Showing the first 2 of 4 matching items.");
	});

	it("narrows a search to one edit state, keeping omitted items findable", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("needle in the dropped request"));
		sessionManager.appendMessage(userMessage("needle in the request still shown"));
		await execute(sessionManager, { action: "omit", targets: [buildContextBranchView(sessionManager).items[0].id] });

		// Omitted material stays in by default: recovering what was dropped is what search is for.
		const all = await execute(sessionManager, { action: "search", query: "needle" });
		expect(all.text).toContain("[omitted]");
		expect(all.text).toContain("[projected]");

		const dropped = await execute(sessionManager, { action: "search", query: "needle", state: "omitted" });
		expect(dropped.text).toContain("[omitted]");
		expect(dropped.text).not.toContain("still shown");

		const kept = await execute(sessionManager, { action: "search", query: "needle", state: "projected" });
		expect(kept.text).toContain("still shown");
		expect(kept.text).not.toContain("dropped request");
	});

	it("names the filter when a filtered search matches nothing", async () => {
		const sessionManager = createSession();

		const byKind = await execute(sessionManager, { action: "search", query: "command", kind: "user" });
		expect(byKind.text).toBe('No matches for "command" among items of kind user.');

		const byState = await execute(sessionManager, { action: "search", query: "command", state: "omitted" });
		expect(byState.text).toBe('No matches for "command" among items in state omitted.');

		// Without a filter the line stays as it was: the text is nowhere on the branch.
		const plain = await execute(sessionManager, { action: "search", query: "command zzz" });
		expect(plain.text).toBe('No matches for "command zzz".');
	});

	it("caps the replacement size", async () => {
		const sessionManager = createSession();
		const targetId = buildContextBranchView(sessionManager).items[2].id;

		await expect(
			execute(sessionManager, {
				action: "replace",
				target: targetId,
				content: "x".repeat(MAX_REPLACEMENT_CHARS + 1),
			}),
		).rejects.toThrow(new RegExp(`limit is ${MAX_REPLACEMENT_CHARS}`));
	});
});

describe("context tool list", () => {
	it("says the context is empty when the branch has no items", async () => {
		const sessionManager = SessionManager.inMemory();

		const { text } = await execute(sessionManager, { action: "list", size: 10 });

		expect(text).toContain("The context is empty.");
		expect(text).toContain("across 0 items");
	});

	it("reports a replaced item as replaced and keeps the entry's own preview", async () => {
		const sessionManager = createSession();
		const userId = buildContextBranchView(sessionManager).items[0].id;

		await execute(sessionManager, { action: "replace", target: userId, content: "a shorter request" });
		const { text } = await execute(sessionManager, { action: "list", size: 10 });

		expect(text).toContain("[replaced]");
		// The preview is the entry's own content, so what the model replaced does not reach the list.
		expect(text).toContain("| run the tests\n");
		expect(text).not.toContain("a shorter request");
	});

	it("marks an item with no content as empty", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage(""));

		const { text } = await execute(sessionManager, { action: "list", size: 10 });

		expect(text).toContain("(empty)");
	});

	it("cuts a long preview to 160 characters and marks the cut", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("x".repeat(200)));

		const { text } = await execute(sessionManager, { action: "list", size: 10 });

		expect(text).toContain(`${"x".repeat(160)}\u2026`);
		expect(text).not.toContain("x".repeat(161));
	});

	it("filters by kind before paging, so offset counts items of that kind", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage({ role: "system", content: "be concise", timestamp: 4 });
		sessionManager.appendMessage(bashExecutionMessage());
		for (let index = 0; index < 12; index++) sessionManager.appendMessage(userMessage(`question ${index}`));

		const { text } = await execute(sessionManager, { action: "list", size: 3, offset: 2, kind: "user" });

		expect(text).toContain("Showing items 3-5 of 12 items.");
		expect(text).toContain("question 2");
		// Paging before the filter would start at the system message and show question 0 instead.
		expect(text).not.toContain("question 0");
		expect(text).not.toContain("question 1");
	});

	it("pages a partial window at the end of the list", async () => {
		const sessionManager = SessionManager.inMemory();
		for (let index = 0; index < 12; index++) sessionManager.appendMessage(userMessage(`question ${index}`));

		const { text } = await execute(sessionManager, { action: "list", size: 5, offset: 10 });

		expect(text).toContain("Showing items 11-12 of 12 items.");
		expect(text).toContain("question 11");
		expect(text).not.toContain("question 9");
	});

	it("caps the list and pages together", async () => {
		const items = MAX_LIST_ITEMS + 5;
		const sessionManager = SessionManager.inMemory();
		for (let index = 0; index < items; index++) sessionManager.appendMessage(userMessage(`question ${index}`));

		const { text } = await execute(sessionManager, { action: "list", size: MAX_LIST_ITEMS + 8, offset: 30 });

		expect(text).toContain(`A list prints at most ${MAX_LIST_ITEMS} items.`);
		expect(text).toContain(`Showing items 31-${items} of ${items} items.`);
		expect(text).toContain(`question ${items - 1}`);
		expect(text).not.toContain("question 29");
	});

	it("lists a branch summary read-only and filters to it by kind", async () => {
		const sessionManager = SessionManager.inMemory();
		const userId = sessionManager.appendMessage(userMessage("run the tests"));
		const summaryId = sessionManager.branchWithSummary(userId, "what this path covered");

		const { text } = await execute(sessionManager, { action: "list", size: 10 });

		expect(text).toContain(`${summaryId} branch_summary [read-only]`);
		expect(text).toContain("what this path covered");

		const filtered = await execute(sessionManager, { action: "list", size: 10, kind: "branch_summary" });

		expect(filtered.text).toContain(`${summaryId} branch_summary [read-only]`);
		expect(filtered.text).not.toContain("run the tests");
	});

	it("labels a successful tool result without an error marker", async () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("run the tests"));
		sessionManager.appendMessage(assistantMessage("let me run them", [toolCall("call_1", "bash")]));
		sessionManager.appendMessage(toolResultMessage("call_1", "all tests passed", false));

		const { text } = await execute(sessionManager, { action: "list", size: 10 });

		expect(text).toContain("tool_result bash [projected]");
		expect(text).toContain("all tests passed");
		expect(text).not.toContain("(error)");
	});
});

describe("context tool schema", () => {
	// The agent loop validates arguments before execute(), which is why execute() checks no minimum itself.
	it("rejects a size below one and a negative offset", () => {
		const tool = { name: CONTEXT_TOOL_NAME, description: "the context tool", parameters: contextSchema };

		expect(() =>
			validateToolArguments(tool, {
				type: "toolCall",
				id: "call_1",
				name: CONTEXT_TOOL_NAME,
				arguments: { action: "list", size: 0 },
			}),
		).toThrow(/size/);
		expect(() =>
			validateToolArguments(tool, {
				type: "toolCall",
				id: "call_1",
				name: CONTEXT_TOOL_NAME,
				arguments: { action: "list", size: 5, offset: -1 },
			}),
		).toThrow(/offset/);

		expect(
			validateToolArguments(tool, {
				type: "toolCall",
				id: "call_1",
				name: CONTEXT_TOOL_NAME,
				arguments: { action: "list", size: 1 },
			}),
		).toMatchObject({ action: "list", size: 1 });
	});
});
