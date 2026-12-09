import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxToolCall, type ToolCall, type TranscriptContext } from "@earendil-works/pi-ai";
import type { ToolResultMessage } from "@earendil-works/pi-ai/compat";
import { afterEach, describe, expect, it } from "vitest";
import type { InlineExtension } from "../../src/core/extensions/types.ts";
import type { CompactionSummaryMessage } from "../../src/core/messages.ts";
import { SessionManager } from "../../src/core/session-manager.ts";
import type { Settings } from "../../src/core/settings-manager.ts";
import { createContextExtension } from "../../src/extensions/context/index.ts";
import { createHarness, getMessageText, type Harness } from "./harness.ts";

/** Zero usage keeps the token estimates content-based. */
const usage = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

describe("AgentSession context tool", () => {
	const harnesses: Harness[] = [];

	afterEach(() => {
		while (harnesses.length > 0) harnesses.pop()?.cleanup();
	});

	interface PlantedHarnessOptions {
		/** Session to use instead of an in-memory one, for example a file-backed session. */
		sessionManager?: SessionManager;
		settings?: Partial<Settings>;
		/** Extra extension factories, alongside the context extension. */
		extraFactories?: InlineExtension[];
	}

	/** A harness with the tool active and one finished attempt in its history. */
	async function createPlantedHarness(
		options: PlantedHarnessOptions = {},
	): Promise<{ harness: Harness; userEntryId: string; resultEntryId: string }> {
		const harness = await createHarness({
			initialActiveToolNames: ["context"],
			extensionFactories: [createContextExtension(), ...(options.extraFactories ?? [])],
			sessionManager: options.sessionManager,
			settings: options.settings,
		});
		harnesses.push(harness);
		const userEntryId = harness.sessionManager.appendMessage({
			role: "user",
			content: [{ type: "text", text: "run the tests" }],
			timestamp: 1,
		});
		harness.sessionManager.appendMessage({
			role: "assistant",
			content: [
				{ type: "text", text: "let me run them" },
				{ type: "toolCall", id: "call_1", name: "bash", arguments: {} },
			],
			api: "openai_responses",
			provider: "openai",
			model: "gpt-5",
			usage,
			stopReason: "toolUse",
			timestamp: 2,
		});
		const resultEntryId = harness.sessionManager.appendMessage({
			role: "toolResult",
			toolCallId: "call_1",
			toolName: "bash",
			content: [{ type: "text", text: "command not found" }],
			isError: true,
			timestamp: 3,
		});
		await harness.session.bindExtensions({});
		return { harness, userEntryId, resultEntryId };
	}

	it("omits an attempt and its results from the next request", async () => {
		const { harness, resultEntryId } = await createPlantedHarness();
		const requests: string[][] = [];
		harness.setResponses([
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage([fauxToolCall("context", { action: "omit", targets: [resultEntryId] })], {
					stopReason: "toolUse",
				});
			},
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage("done");
			},
		]);

		await harness.session.prompt("go");

		expect(requests[0].some((text) => text.includes("let me run them"))).toBe(true);
		expect(requests[1].some((text) => text.includes("let me run them"))).toBe(false);
		expect(requests[1].some((text) => text.includes("command not found"))).toBe(false);
		// The session keeps the original entries.
		expect(harness.sessionManager.getBranch().some((entry) => entry.id === resultEntryId)).toBe(true);
	});

	it("reports the context total against the model's window", async () => {
		const { harness } = await createPlantedHarness();
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("context", { action: "list", size: 10 })], { stopReason: "toolUse" }),
			fauxAssistantMessage("done"),
		]);

		await harness.session.prompt("go");

		const result = harness.session.messages.findLast(
			(message): message is ToolResultMessage => message.role === "toolResult" && message.toolName === "context",
		);
		// The faux model declares a 128000-token window, which is what getContextUsage() reports to the tool.
		expect(getMessageText(result)).toMatch(/^Context: \d+ of 128000 tokens \(\d+%\), \d+ free, across \d+ items\./);
	});

	it("reports the size on size without item lines", async () => {
		const { harness } = await createPlantedHarness();
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("context", { action: "size" })], { stopReason: "toolUse" }),
			fauxAssistantMessage("done"),
		]);

		await harness.session.prompt("go");

		const result = harness.session.messages.findLast(
			(message): message is ToolResultMessage => message.role === "toolResult" && message.toolName === "context",
		);
		expect(getMessageText(result)).toMatch(/^Context: \d+ of 128000 tokens \(\d+%\), \d+ free, across \d+ items\./);
		expect(getMessageText(result)).not.toContain("Context items:");
	});

	it("nudges to prune on list when the context passes the pruning budget", async () => {
		const { harness } = await createPlantedHarness({ settings: { contextPruning: { tokens: 1 } } });
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("context", { action: "list", size: 10 })], { stopReason: "toolUse" }),
			fauxAssistantMessage("done"),
		]);

		await harness.session.prompt("go");

		const result = harness.session.messages.findLast(
			(message): message is ToolResultMessage => message.role === "toolResult" && message.toolName === "context",
		);
		expect(getMessageText(result)).toContain("pruning budget");
	});

	it("fires the threshold rule against the compaction threshold from getContextUsage", async () => {
		// A fraction of 0 fires on any tokens; the line only appears because getContextUsage()
		// reports a real compaction threshold for the model (window minus the reserve).
		const { harness } = await createPlantedHarness({ settings: { contextPruning: { fraction: 0 } } });
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("context", { action: "list", size: 10 })], { stopReason: "toolUse" }),
			fauxAssistantMessage("done"),
		]);

		await harness.session.prompt("go");

		const result = harness.session.messages.findLast(
			(message): message is ToolResultMessage => message.role === "toolResult" && message.toolName === "context",
		);
		expect(getMessageText(result)).toMatch(/at \d+% of the compaction threshold/);
	});

	it("stays quiet when the prune rule is disabled", async () => {
		const { harness } = await createPlantedHarness({
			settings: { contextPruning: { enabled: false, tokens: 0 } },
		});
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("context", { action: "list", size: 10 })], { stopReason: "toolUse" }),
			fauxAssistantMessage("done"),
		]);

		await harness.session.prompt("go");

		const result = harness.session.messages.findLast(
			(message): message is ToolResultMessage => message.role === "toolResult" && message.toolName === "context",
		);
		expect(getMessageText(result)).not.toContain("Prune with omit");
	});

	it("hides omitted items from the list unless includeOmitted is true", async () => {
		const { harness, resultEntryId } = await createPlantedHarness();
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("context", { action: "omit", targets: [resultEntryId] })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("context", { action: "list", size: 10 })], { stopReason: "toolUse" }),
			fauxAssistantMessage("done"),
		]);

		await harness.session.prompt("go");

		const result = harness.session.messages.findLast(
			(message): message is ToolResultMessage => message.role === "toolResult" && message.toolName === "context",
		);
		const text = getMessageText(result);
		expect(text).toContain("2 items omitted, not listed");
		expect(text).not.toContain("command not found");
	});

	it("searches text of an omitted item", async () => {
		const { harness, resultEntryId } = await createPlantedHarness();
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("context", { action: "omit", targets: [resultEntryId] })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("context", { action: "search", query: "command not found" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("done"),
		]);

		await harness.session.prompt("go");

		const result = harness.session.messages.findLast(
			(message): message is ToolResultMessage => message.role === "toolResult" && message.toolName === "context",
		);
		const text = getMessageText(result);
		expect(text).toContain(`>>command not found<<`);
		expect(text).toContain("[omitted]");
	});

	it("replaces one item's content in the next request", async () => {
		const { harness, resultEntryId } = await createPlantedHarness();
		const requests: string[][] = [];
		harness.setResponses([
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage(
					[fauxToolCall("context", { action: "replace", target: resultEntryId, content: "failed: not found" })],
					{ stopReason: "toolUse" },
				);
			},
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage("done");
			},
		]);

		await harness.session.prompt("go");

		expect(requests[1].some((text) => text.includes("failed: not found"))).toBe(true);
		expect(requests[1].some((text) => text.includes("command not found"))).toBe(false);
	});

	it("brings an omitted item back when a later edit replaces it", async () => {
		const { harness, userEntryId } = await createPlantedHarness();
		const requests: string[][] = [];
		harness.setResponses([
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage([fauxToolCall("context", { action: "omit", targets: [userEntryId] })], {
					stopReason: "toolUse",
				});
			},
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage(
					[fauxToolCall("context", { action: "replace", target: userEntryId, content: "ask again" })],
					{ stopReason: "toolUse" },
				);
			},
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage("done");
			},
		]);

		await harness.session.prompt("go");

		expect(requests[1].some((text) => text.includes("run the tests"))).toBe(false);
		expect(requests[2].some((text) => text.includes("ask again"))).toBe(true);
	});

	it("restores an omitted attempt in the next request", async () => {
		const { harness, resultEntryId } = await createPlantedHarness();
		const requests: string[][] = [];
		harness.setResponses([
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage([fauxToolCall("context", { action: "omit", targets: [resultEntryId] })], {
					stopReason: "toolUse",
				});
			},
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage([fauxToolCall("context", { action: "restore", targets: [resultEntryId] })], {
					stopReason: "toolUse",
				});
			},
			(context: TranscriptContext) => {
				requests.push(context.messages.map(getMessageText));
				return fauxAssistantMessage("done");
			},
		]);

		await harness.session.prompt("go");

		expect(requests[1]?.some((message) => message.includes("command not found"))).toBe(false);
		// The attempt comes back whole: the assistant message and its result, so the request stays valid.
		expect(requests[2]?.some((message) => message.includes("let me run them"))).toBe(true);
		expect(requests[2]?.some((message) => message.includes("command not found"))).toBe(true);

		const result = harness.session.messages.findLast(
			(message): message is ToolResultMessage => message.role === "toolResult" && message.toolName === "context",
		);
		expect(getMessageText(result)).toMatch(/^Restored 2 items: /);
	});

	it("reports an unknown entry id as a tool error", async () => {
		const { harness } = await createPlantedHarness();
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("context", { action: "omit", targets: ["deadbeef"] })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("done"),
		]);

		await harness.session.prompt("go");

		const result = harness.session.messages.findLast(
			(message): message is ToolResultMessage => message.role === "toolResult" && message.toolName === "context",
		);
		expect(result?.isError).toBe(true);
		expect(getMessageText(result)).toContain("Unknown entry ids: deadbeef");
	});

	it("shows an omitted item again when navigating before the edit, and omits it again after navigating back", async () => {
		const { harness, resultEntryId } = await createPlantedHarness();
		const requests: string[][] = [];
		const capture = (context: TranscriptContext) => requests.push(context.messages.map(getMessageText));
		harness.setResponses([
			(context) => {
				capture(context);
				return fauxAssistantMessage([fauxToolCall("context", { action: "omit", targets: [resultEntryId] })], {
					stopReason: "toolUse",
				});
			},
			(context) => {
				capture(context);
				return fauxAssistantMessage("done");
			},
		]);
		await harness.session.prompt("go");
		expect(requests[1]?.some((text) => text.includes("command not found"))).toBe(false);

		// The edit entry sits mid-branch; navigating to the target reveals the original content again.
		const editEntry = harness.sessionManager.getEntries().findLast((entry) => entry.type === "context_edit");
		if (!editEntry) throw new Error("expected a context_edit entry");
		await harness.session.navigateTree(resultEntryId);
		harness.appendResponses([
			(context) => {
				capture(context);
				return fauxAssistantMessage("restored");
			},
		]);
		await harness.session.prompt("again");
		expect(requests[2]?.some((text) => text.includes("let me run them"))).toBe(true);
		expect(requests[2]?.some((text) => text.includes("command not found"))).toBe(true);

		await harness.session.navigateTree(editEntry.id);
		harness.appendResponses([
			(context) => {
				capture(context);
				return fauxAssistantMessage("omitted again");
			},
		]);
		await harness.session.prompt("third");
		// Back on the edited branch, the omission applies again.
		expect(requests[3]?.some((text) => text.includes("let me run them"))).toBe(false);
		expect(requests[3]?.some((text) => text.includes("command not found"))).toBe(false);
	});

	it("keeps an omitted attempt out of the context after compaction", async () => {
		const { harness, resultEntryId } = await createPlantedHarness({
			settings: { compaction: { keepRecentTokens: 1 } },
			extraFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => ({
						compaction: {
							summary: "summarized away the early attempts",
							firstKeptEntryId: event.preparation.firstKeptEntryId,
							tokensBefore: event.preparation.tokensBefore,
						},
					}));
				},
			],
		});
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("context", { action: "omit", targets: [resultEntryId] })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("done"),
		]);
		await harness.session.prompt("go");

		// Grow the history so compaction summarizes the early attempt away.
		for (let index = 0; index < 5; index++) {
			harness.sessionManager.appendMessage({
				role: "user",
				content: [{ type: "text", text: `filler question ${index}` }],
				timestamp: 10 + index,
			});
			harness.sessionManager.appendMessage({
				role: "assistant",
				content: [{ type: "text", text: `filler answer ${index}` }],
				api: "openai_responses",
				provider: "openai",
				model: "gpt-5",
				usage,
				stopReason: "stop",
				timestamp: 11 + index,
			});
		}

		await harness.session.compact();

		const messages = harness.sessionManager.buildSessionContext().messages;
		const summary = messages.find(
			(message): message is CompactionSummaryMessage => message.role === "compactionSummary",
		);
		expect(summary?.summary).toContain("summarized away");
		expect(messages.some((message) => getMessageText(message).includes("let me run them"))).toBe(false);
		expect(messages.some((message) => getMessageText(message).includes("command not found"))).toBe(false);

		// Every tool result in the context still has its call in the context (the #11227 shape).
		const toolCallIds = new Set(
			messages.flatMap((message) =>
				message.role === "assistant"
					? message.content
							.filter((block): block is ToolCall => block.type === "toolCall")
							.map((block) => block.id)
					: [],
			),
		);
		for (const message of messages) {
			if (message.role === "toolResult") {
				expect(toolCallIds.has(message.toolCallId)).toBe(true);
			}
		}
	});

	it("persists the edits so a reopened session still omits the attempt", async () => {
		const dir = await mkdtemp(join(tmpdir(), "pi-context-session-"));
		const sessionManager = SessionManager.create(dir, dir);
		try {
			const { harness, resultEntryId } = await createPlantedHarness({ sessionManager });
			harness.setResponses([
				fauxAssistantMessage([fauxToolCall("context", { action: "omit", targets: [resultEntryId] })], {
					stopReason: "toolUse",
				}),
				fauxAssistantMessage("done"),
			]);
			await harness.session.prompt("go");

			const path = sessionManager.getSessionFile();
			expect(path).toBeDefined();
			if (!path) throw new Error("expected a session file");

			const reopened = SessionManager.open(path);
			expect(reopened.getEntries().some((entry) => entry.type === "context_edit")).toBe(true);
			const messages = reopened.buildSessionContext().messages;
			expect(messages.some((message) => getMessageText(message).includes("let me run them"))).toBe(false);
			expect(messages.some((message) => getMessageText(message).includes("command not found"))).toBe(false);
		} finally {
			await rm(dir, { recursive: true });
		}
	});
});
