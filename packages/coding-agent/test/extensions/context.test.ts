import type { AssistantMessage, ToolCall, ToolResultMessage, Usage, UserMessage } from "@earendil-works/pi-ai";
import { describe, expect, it } from "vitest";
import type { ContextEditReplacement, ExtensionToolContext } from "../../src/core/extensions/types.ts";
import { SessionManager } from "../../src/core/session-manager.ts";
import { buildContextBranchView, currentAttemptIds, omitGroupIds } from "../../src/extensions/context/items.ts";
import {
	type ContextToolDetails,
	type ContextToolParams,
	createContextToolDefinition,
	MAX_REPLACEMENT_CHARS,
	MAX_TARGETS_PER_CALL,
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

function assistantMessage(text: string, toolCalls: ToolCall[] = []): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text }, ...toolCalls],
		api: "openai_responses",
		provider: "openai",
		model: "gpt-5",
		usage,
		stopReason: toolCalls.length === 0 ? "stop" : "toolUse",
		timestamp: 2,
	};
}

function toolCall(id: string, name: string): ToolCall {
	return { type: "toolCall", id, name, arguments: { path: "a.ts" } };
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
	options: { toolCallId?: string } = {},
): Promise<{
	text: string;
	details: ContextToolDetails;
	edits: { targetId: string; replacement: ContextEditReplacement }[];
}> {
	const edits: { targetId: string; replacement: ContextEditReplacement }[] = [];
	const tool = createContextToolDefinition({
		api: {
			appendContextEdit: (targetId, replacement) => {
				edits.push({ targetId, replacement });
				return sessionManager.appendContextEdit(targetId, replacement);
			},
		},
	});
	const result = await tool.execute(options.toolCallId ?? "call_current", params, undefined, undefined, {
		sessionManager,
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
		sessionManager.appendContextEdit(resultId, null);
		sessionManager.appendContextEdit(user.id, { content: "run the tests, quietly" });
		const edited = buildContextBranchView(sessionManager);
		expect(edited.items.find((item) => item.id === resultId)?.state).toBe("omitted");
		expect(edited.items.find((item) => item.id === resultId)?.tokens).toBe(0);
		expect(edited.items.find((item) => item.id === user.id)?.state).toBe("replaced");
	});

	it("expands an omit target to its whole attempt group", () => {
		const sessionManager = createSession();
		const view = buildContextBranchView(sessionManager);
		const [user, assistant, result] = view.items;

		expect(omitGroupIds(view, assistant.id)).toEqual([assistant.id, result.id]);
		expect(omitGroupIds(view, result.id)).toEqual([assistant.id, result.id]);
		expect(omitGroupIds(view, user.id)).toEqual([user.id]);
	});

	it("names the entries of the attempt currently running", () => {
		const sessionManager = SessionManager.inMemory();
		sessionManager.appendMessage(userMessage("go"));
		sessionManager.appendMessage(assistantMessage("working", [toolCall("call_current", "bash")]));
		const view = buildContextBranchView(sessionManager);

		expect(currentAttemptIds(view, "call_current")).toEqual([view.items[1].id]);
		expect(currentAttemptIds(view, "call_unknown")).toEqual([]);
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
		const { text, details } = await execute(sessionManager, { action: "list" });

		expect(text).toContain("user");
		expect(text).toContain("tool_result bash (error)");
		expect(text).toContain("[projected]");
		expect(details).toEqual({ omitted: [], replaced: [], tokensFreed: 0 });
	});

	it("replaces one item's content", async () => {
		const sessionManager = createSession();
		const resultId = buildContextBranchView(sessionManager).items[2].id;

		const { details, edits } = await execute(sessionManager, {
			action: "replace",
			target: resultId,
			content: "failed: command not found",
		});

		expect(edits).toEqual([{ targetId: resultId, replacement: { content: "failed: command not found" } }]);
		expect(details.replaced).toEqual([resultId]);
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
		await expect(execute(sessionManager, { action: "replace" })).rejects.toThrow(/requires target/);
		await expect(execute(sessionManager, { action: "replace", target: "x" })).rejects.toThrow(/requires content/);
	});

	it("names unknown entry ids", async () => {
		const sessionManager = createSession();

		await expect(execute(sessionManager, { action: "omit", targets: ["deadbeef"] })).rejects.toThrow(
			/Unknown entry ids: deadbeef/,
		);
	});

	it("caps the targets of one call", async () => {
		const sessionManager = createSession();
		const targets = Array.from({ length: MAX_TARGETS_PER_CALL + 1 }, (_, index) => `dead${index}`);

		await expect(execute(sessionManager, { action: "omit", targets })).rejects.toThrow(/At most 20 targets per call/);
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
