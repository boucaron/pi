// Tests for the delegate example extension: depth-bounded in-process child sessions.

import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import delegateExtension from "../examples/extensions/delegate/index.ts";
import type { ExtensionAPI, ExtensionToolContext, ToolDefinition } from "../src/core/extensions/index.ts";
import { createHarness, type Harness } from "./suite/harness.ts";

/**
 * The child session factory is stubbed: a real child session needs a provider and auth, which suite
 * tests must not use. The stub proves the tool's own wiring; it cannot prove that a real nested
 * session runs.
 */
const mocks = vi.hoisted(() => ({ createAgentSession: vi.fn(), modelRuntimeCreate: vi.fn() }));

vi.mock("@earendil-works/pi-coding-agent", async (importOriginal) => {
	const actual = await importOriginal<typeof import("@earendil-works/pi-coding-agent")>();
	return {
		...actual,
		createAgentSession: mocks.createAgentSession,
		getAgentDir: () => "/tmp/pi-delegate-agent",
		// The child runtime is stubbed too: the real one reads the agent dir's auth.json and models.json.
		ModelRuntime: { create: mocks.modelRuntimeCreate },
	};
});

interface FakeChild {
	subscribe(listener: (event: unknown) => void): () => void;
	abort(): void;
	prompt(text: string): Promise<void>;
	getLastAssistantText(): string | undefined;
	state: { messages: ReturnType<typeof fauxAssistantMessage>[] };
	dispose(): void;
}

interface CreateOptions {
	sessionManager: SessionManager;
	resourceLoader: unknown;
	modelRuntime: unknown;
	cwd: string;
	model: unknown;
	thinkingLevel: string;
	tools: string[];
}

/** The parent's registrations the child runtime must receive, one of each kind. */
const PARENT_PROVIDERS = {
	nativeId: "native-provider",
	native: { id: "native-provider", api: "openai-completions" },
	configId: "config-provider",
	config: { api: "openai-completions", baseUrl: "http://127.0.0.1:8080/v1" },
};

function createTool(): ToolDefinition {
	let registered: ToolDefinition | undefined;
	const api = {
		on: vi.fn(),
		registerTool(tool: ToolDefinition) {
			registered = tool;
		},
	} as unknown as ExtensionAPI;
	delegateExtension(api);
	if (!registered) throw new Error("delegate extension did not register its tool");
	return registered;
}

function createContext(
	sessionManager: object,
	ui: { hasUI: boolean; setWidget: (key: string, lines?: string[] | undefined) => void } = {
		hasUI: false,
		setWidget: () => {},
	},
): ExtensionToolContext {
	return {
		cwd: "/tmp",
		hasUI: ui.hasUI,
		ui,
		sessionManager,
		model: { provider: "faux", id: "faux-model" },
		thinkingLevel: "high",
		modelRegistry: {
			getRegisteredProviderIds: () => [PARENT_PROVIDERS.nativeId, PARENT_PROVIDERS.configId],
			getRegisteredNativeProvider: (id: string) =>
				id === PARENT_PROVIDERS.nativeId ? PARENT_PROVIDERS.native : undefined,
			getRegisteredProviderConfig: (id: string) =>
				id === PARENT_PROVIDERS.configId ? PARENT_PROVIDERS.config : undefined,
		},
	} as unknown as ExtensionToolContext;
}

describe("delegate example extension", () => {
	let tempDir: string;
	let tool: ToolDefinition;
	const harnesses: Harness[] = [];

	function createFakeChild(options: {
		text?: string;
		stopReason?: "stop" | "error";
		deltas?: string[];
		/** Agent events to emit after subscribing, for the activity view. */
		events?: unknown[];
	}): {
		child: FakeChild;
		calls: { abort: ReturnType<typeof vi.fn>; subscribe: ReturnType<typeof vi.fn>; prompts: string[] };
	} {
		const calls = { abort: vi.fn(), subscribe: vi.fn(), prompts: [] as string[] };
		const child: FakeChild = {
			subscribe(listener) {
				calls.subscribe(listener);
				for (const delta of options.deltas ?? []) {
					listener({ type: "message_update", assistantMessageEvent: { type: "text_delta", delta } });
				}
				for (const event of options.events ?? []) {
					listener(event);
				}
				return () => {};
			},
			abort: calls.abort,
			prompt: async (text: string) => {
				calls.prompts.push(text);
			},
			getLastAssistantText: () => options.text,
			state: {
				messages:
					options.stopReason === undefined
						? []
						: [fauxAssistantMessage("partial", { stopReason: options.stopReason })],
			},
			dispose: vi.fn(),
		};
		return { child, calls };
	}

	function stubChild(
		options: { text?: string; stopReason?: "stop" | "error"; deltas?: string[]; events?: unknown[] } = {},
	): {
		child: FakeChild;
		calls: { abort: ReturnType<typeof vi.fn>; subscribe: ReturnType<typeof vi.fn>; prompts: string[] };
		options: CreateOptions[];
	} {
		const { child, calls } = createFakeChild(options);
		const created: CreateOptions[] = [];
		mocks.createAgentSession.mockImplementation(async (createOptions: CreateOptions) => {
			created.push(createOptions);
			return { session: child };
		});
		return { child, calls, options: created };
	}

	beforeEach(() => {
		tempDir = mkdtempSync(join(tmpdir(), "pi-delegate-test-"));
		mocks.createAgentSession.mockReset();
		mocks.modelRuntimeCreate.mockReset();
		mocks.modelRuntimeCreate.mockResolvedValue({
			registerNativeProvider: vi.fn(),
			registerProvider: vi.fn(),
			dispose: vi.fn(),
		});
		tool = createTool();
	});

	afterEach(() => {
		while (harnesses.length > 0) harnesses.pop()?.cleanup();
		rmSync(tempDir, { recursive: true, force: true });
	});

	describe("tool registration", () => {
		it("registers the delegate tool with a required task", () => {
			expect(tool.name).toBe("delegate");
			expect(tool.label).toBe("Delegate");
			const schema = tool.parameters as { properties: Record<string, unknown>; required?: string[] };
			expect(schema.properties.task).toBeDefined();
			expect(schema.required).toContain("task");
			expect(schema.required).not.toContain("expectation");
			expect(tool.promptGuidelines?.length).toBeGreaterThan(0);
		});
	});

	describe("depth bound", () => {
		/**
		 * Walk the chain without recursion: each stubbed call returns the manager registered for its
		 * child, and that manager is then used as the next call's session manager.
		 */
		async function descend(depth: number): Promise<{ manager: object; options: CreateOptions[] }> {
			const stub = stubChild({ text: "answer" });
			let manager: object = SessionManager.inMemory(tempDir);
			for (let i = 0; i < depth; i++) {
				await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));
				const created = stub.options.at(-1);
				if (!created) throw new Error("no child session was created");
				manager = created.sessionManager;
			}
			return { manager, options: stub.options };
		}

		it("refuses to delegate once the depth limit is reached", async () => {
			const { manager, options } = await descend(3);
			const before = options.length;

			const result = await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));

			expect(result.isError).toBe(true);
			expect(result.content[0]).toMatchObject({
				type: "text",
				text: expect.stringContaining("Depth limit reached (3)"),
			});
			expect(options).toHaveLength(before);
		});

		it("records the child depth before the session is created", async () => {
			const { manager } = await descend(1);

			const result = await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));

			// The first call registered its child manager at depth 1, so delegating from that manager
			// reads depth 1 and produces a child at depth 2. The registration happened before the
			// session was created, otherwise the lookup here would miss and the depth would stay 0.
			expect(result.details).toMatchObject({ depth: 2 });
		});
	});

	describe("child session wiring", () => {
		it("creates an in-memory child that inherits model and thinking level", async () => {
			const stub = stubChild({ text: "answer" });

			await tool.execute("test", { task: "do the thing" }, undefined, undefined, createContext({}));

			const options = stub.options[0];
			expect(options.sessionManager).toBeInstanceOf(SessionManager);
			expect(options.cwd).toBe("/tmp");
			expect(options.model).toEqual({ provider: "faux", id: "faux-model" });
			expect(options.thinkingLevel).toBe("high");
			expect(options.tools).toEqual(["+context"]);
		});

		it("leaves the child session alive after the call", async () => {
			const { child } = stubChild({ text: "answer" });

			await tool.execute("test", { task: "task" }, undefined, undefined, createContext({}));

			expect(child.dispose).not.toHaveBeenCalled();
		});

		it("copies the parent's provider registrations into the child runtime", async () => {
			const stub = stubChild({ text: "answer" });

			await tool.execute("test", { task: "task" }, undefined, undefined, createContext({}));

			const childRuntime = (await mocks.modelRuntimeCreate.mock.results[0]?.value) as {
				registerNativeProvider: ReturnType<typeof vi.fn>;
				registerProvider: ReturnType<typeof vi.fn>;
			};
			expect(childRuntime.registerNativeProvider).toHaveBeenCalledWith(PARENT_PROVIDERS.native);
			expect(childRuntime.registerProvider).toHaveBeenCalledWith(PARENT_PROVIDERS.configId, PARENT_PROVIDERS.config);
			// The session runs on the runtime the registrations were copied into.
			expect(stub.options[0].modelRuntime).toBe(childRuntime);
		});
	});

	describe("activity widget", () => {
		const toolEvents = (partialText?: string) => [
			{
				type: "tool_execution_start",
				toolCallId: "call-1",
				toolName: "bash",
				args: { command: "find src -name '*.ts'" },
			},
			{
				type: "tool_execution_update",
				toolCallId: "call-1",
				toolName: "bash",
				partialResult:
					partialText === undefined
						? undefined
						: { content: [{ type: "text", text: `src/a.ts\n${partialText}` }] },
			},
			{ type: "tool_execution_end", toolCallId: "call-1", toolName: "bash", isError: false, durationMs: 1500 },
		];

		it("shows what the child is doing in the parent widget", async () => {
			const setWidget = vi.fn();
			stubChild({ text: "answer", events: toolEvents("src/b.ts") });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext({}, { hasUI: true, setWidget }),
			);

			const snapshots = setWidget.mock.calls.map((call) => call[1] as string[] | undefined).filter(Boolean);
			const shown = snapshots.at(-1) ?? [];
			expect(shown.some((line) => line.includes("bash find src -name '*.ts'"))).toBe(true);
			expect(shown.some((line) => line.includes("src/b.ts"))).toBe(true);
			expect(shown.some((line) => line.startsWith("v bash") && line.endsWith("(1.5s)"))).toBe(true);
		});

		it("clears the widget once the child finishes", async () => {
			const setWidget = vi.fn();
			stubChild({ text: "answer", events: toolEvents("src/b.ts") });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext({}, { hasUI: true, setWidget }),
			);

			expect(setWidget.mock.calls.at(-1)?.[1]).toBeUndefined();
		});

		/** Widget snapshots, skipping the final clear (which passes undefined). */
		function widgetLines(setWidget: ReturnType<typeof vi.fn>): string[][] {
			return setWidget.mock.calls.map((call) => call[1]).filter((lines): lines is string[] => Array.isArray(lines));
		}

		it("shows the child's thinking as it happens", async () => {
			const setWidget = vi.fn();
			stubChild({
				text: "answer",
				events: [
					{ type: "message_update", assistantMessageEvent: { type: "thinking_delta", delta: "let me look\n" } },
					{ type: "message_update", assistantMessageEvent: { type: "thinking_delta", delta: "at the src tree" } },
				],
			});

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext({}, { hasUI: true, setWidget }),
			);

			const shown = widgetLines(setWidget).at(-1) ?? [];
			// Thinking accumulates; the widget shows its latest line, not the whole stream.
			expect(shown).toContainEqual("~ thinking at the src tree");
		});

		it("marks a failed call, a turn count, and the result", async () => {
			const setWidget = vi.fn();
			stubChild({
				text: "answer",
				events: [
					{ type: "turn_start" },
					{ type: "turn_start" },
					{
						type: "tool_execution_start",
						toolCallId: "call-1",
						toolName: "bash",
						args: { command: "false" },
					},
					{
						type: "tool_execution_end",
						toolCallId: "call-1",
						toolName: "bash",
						result: { content: [{ type: "text", text: "command failed" }] },
						isError: true,
						durationMs: 250,
					},
				],
			});

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext({}, { hasUI: true, setWidget }),
			);

			const shown = widgetLines(setWidget).at(-1) ?? [];
			expect(shown).toContainEqual("turn 2");
			expect(
				shown.some(
					(line) => line.startsWith("x bash false") && line.includes("command failed") && line.endsWith("(0.3s)"),
				),
			).toBe(true);
		});

		it("leaves the widget alone when there is no UI", async () => {
			const setWidget = vi.fn();
			stubChild({ text: "answer", events: toolEvents("src/b.ts") });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext({}, { hasUI: false, setWidget }),
			);

			expect(setWidget).not.toHaveBeenCalled();
		});
	});

	describe("streaming and cancellation", () => {
		it("forwards child text deltas to onUpdate", async () => {
			stubChild({ text: "done", deltas: ["hello", " world"] });
			const updates: { content: Array<{ text: string }>; details: Record<string, unknown> }[] = [];

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				(result) => updates.push(result as never),
				createContext({}),
			);

			expect(updates.map((update) => update.content[0].text)).toEqual(["hello", "hello world"]);
			expect(updates[0].details).toMatchObject({ depth: 1, done: false });
		});

		it("aborts the child when the signal is already aborted", async () => {
			const { calls } = stubChild({ text: "answer" });
			const controller = new AbortController();
			controller.abort();

			await tool.execute("test", { task: "task" }, controller.signal, undefined, createContext({}));

			expect(calls.abort).toHaveBeenCalledTimes(1);
		});

		it("removes the abort listener once the child finishes", async () => {
			const { calls } = stubChild({ text: "answer" });
			const controller = new AbortController();

			await tool.execute("test", { task: "task" }, controller.signal, undefined, createContext({}));
			controller.abort();

			expect(calls.abort).not.toHaveBeenCalled();
		});
	});

	describe("instruction", () => {
		it("appends the caller's expectation to the child instruction", async () => {
			const { calls } = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "summarise this directory", expectation: "two sentences, no preamble" },
				undefined,
				undefined,
				createContext({}),
			);

			expect(calls.prompts).toHaveLength(1);
			expect(calls.prompts[0]).toContain("summarise this directory");
			expect(calls.prompts[0]).toContain("Return format the caller expects:");
			expect(calls.prompts[0]).toContain("two sentences, no preamble");
		});

		it("sends a bare task when no expectation is given", async () => {
			const { calls } = stubChild({ text: "answer" });

			await tool.execute("test", { task: "summarise this directory" }, undefined, undefined, createContext({}));

			expect(calls.prompts).toEqual(["summarise this directory"]);
		});
	});

	describe("result", () => {
		it("returns the child's final text with its depth", async () => {
			stubChild({ text: "the answer" });

			const result = await tool.execute("test", { task: "task" }, undefined, undefined, createContext({}));

			expect(result.isError).toBeUndefined();
			expect(result.content[0]).toMatchObject({ type: "text", text: "the answer" });
			expect(result.details).toMatchObject({ depth: 1, aborted: false });
		});

		it("marks an errored child as an error result and keeps its streamed text", async () => {
			stubChild({ stopReason: "error", deltas: ["half a thought"] });

			const result = await tool.execute("test", { task: "task" }, undefined, undefined, createContext({}));

			expect(result.isError).toBe(true);
			expect(result.content[0]).toMatchObject({ type: "text", text: "half a thought" });
			expect(result.details).toMatchObject({ depth: 1, stopReason: "error", partial: true });
		});
	});

	describe("parent session integration", () => {
		it("puts only the child's final text in the parent transcript", async () => {
			stubChild({ text: "the child's answer" });
			const harness = await createHarness({ extensionFactories: [delegateExtension] });
			harnesses.push(harness);
			harness.setResponses([
				fauxAssistantMessage(fauxToolCall("delegate", { task: "summarise this directory" }), {
					stopReason: "toolUse",
				}),
				fauxAssistantMessage("done"),
			]);

			await harness.session.prompt("delegate the work");

			const toolResult = harness.session.messages.find(
				(message) => message.role === "toolResult" && message.toolName === "delegate",
			);
			expect(toolResult?.role).toBe("toolResult");
			if (toolResult?.role === "toolResult") {
				expect(toolResult.isError).toBe(false);
				expect(toolResult.content.map((block) => (block.type === "text" ? block.text : "")).join("")).toContain(
					"the child's answer",
				);
			}
		});
	});
});
