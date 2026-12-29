// Tests for the delegate example extension: depth-bounded in-process child sessions.

import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage, fauxText, fauxThinking, fauxToolCall } from "@earendil-works/pi-ai";
import type { Usage } from "@earendil-works/pi-ai/compat";
import { type CustomEntry, DefaultResourceLoader, SessionManager, type Theme } from "@earendil-works/pi-coding-agent";
import type { Mock } from "vitest";
import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import delegateExtension from "../examples/extensions/delegate/index.ts";
import type {
	ExtensionAPI,
	ExtensionCommandContext,
	ExtensionToolContext,
	ToolDefinition,
	UsageRecord,
} from "../src/core/extensions/index.ts";
import { createHarness, getMessageText, type Harness } from "./suite/harness.ts";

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
	/** Steering is what the parent does with a message typed while the child runs. */
	steer(text: string): Promise<void>;
	getLastAssistantText(): string | undefined;
	state: { messages: AgentMessage[] };
	dispose(): void;
}

/** What the extension did to the fake child, so a test can assert on it. */
interface FakeChildCalls {
	abort: Mock<() => void>;
	subscribe: Mock<(listener: (event: unknown) => void) => void>;
	prompts: string[];
	steered: string[];
	onPromptStart: ((text: string) => void) | undefined;
	/** Every listener subscribed, in order: a test drives one after the run has returned. */
	listeners: Array<(event: unknown) => void>;
	/** One unsubscribe per subscription, so a test can prove the extension detached one. */
	unsubscribed: Mock<() => void>[];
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

/** A command as the extension registers it, with the handler the test drives directly. */
interface FakeCommand {
	description?: string;
	handler: (args: string, ctx: ExtensionCommandContext) => Promise<void>;
}

type EventHandler = (event: unknown, ctx: ExtensionCommandContext) => unknown;

/** A custom entry the extension appended through the API, in the order it appended them. */
interface FakeAppend {
	customType: string;
	data?: unknown;
}

/** A registered entry renderer as the tests drive it: a hand-built entry, the render options the TUI
 * passes, and the fake theme. */
type FakeEntryRenderer = (
	entry: CustomEntry<unknown>,
	options: { expanded: boolean },
	theme: Theme,
) => DetailComponent | undefined;

function createExtension(): {
	tool: ToolDefinition;
	commands: Map<string, FakeCommand>;
	events: Map<string, EventHandler>;
	/** What the extension appended to the session through the API. */
	appended: FakeAppend[];
	usageRecords: UsageRecord[];
	/** Entry renderers the extension registered, keyed by their custom type. */
	renderers: Map<string, FakeEntryRenderer>;
} {
	let registered: ToolDefinition | undefined;
	const commands = new Map<string, FakeCommand>();
	const events = new Map<string, EventHandler>();
	const appended: FakeAppend[] = [];
	const usageRecords: UsageRecord[] = [];
	const renderers = new Map<string, FakeEntryRenderer>();
	const api = {
		on(event: string, handler: EventHandler) {
			events.set(event, handler);
		},
		registerTool(tool: ToolDefinition) {
			registered = tool;
		},
		registerCommand(name: string, command: FakeCommand) {
			commands.set(name, command);
		},
		registerEntryRenderer(customType: string, renderer: FakeEntryRenderer) {
			renderers.set(customType, renderer);
		},
		appendEntry<T>(customType: string, data?: T) {
			appended.push({ customType, data });
		},
		appendUsage(record: UsageRecord) {
			usageRecords.push(record);
		},
	} as unknown as ExtensionAPI;
	delegateExtension(api);
	if (!registered) throw new Error("delegate extension did not register its tool");
	return { tool: registered, commands, events, appended, usageRecords, renderers };
}

/** A command context: enough of `ExtensionCommandContext` for the handlers, which read the session
 * manager and the UI only. */
function createCommandContext(
	sessionManager: object,
	ui: { notify: ReturnType<typeof vi.fn> },
): ExtensionCommandContext {
	return {
		sessionManager,
		ui,
	} as unknown as ExtensionCommandContext;
}

/** The developed view: a component the TUI renders, so a test renders it to read its lines. */
interface DetailComponent {
	render(width: number): readonly string[];
}

/** The widget setter a UI context exposes, so tests can type the mock they pass in. The developed view
 * arrives as a component factory rather than as lines, which is what lets it outgrow the TUI's line cap. */
type WidgetSetter = (
	key: string,
	content?: string[] | ((tui: object, theme: object) => DetailComponent) | undefined,
) => void;

/** Lines the developed view may take, mirroring DETAIL_LINES in the example. */
const DETAIL_LINES = 14;

/** The theme a UI context carries: colours and backgrounds are identity here, so tests read the text they wrap. */
const FAKE_THEME = {
	fg: (_color: string, text: string) => text,
	bg: (_color: string, text: string) => text,
} as unknown as Theme;

function createContext(
	sessionManager: object,
	ui: {
		hasUI: boolean;
		setWidget: WidgetSetter;
		/** Omitted where a test does not care about the footer label. */
		setStatus?: (key: string, text?: string | undefined) => void;
	} = {
		hasUI: false,
		setWidget: () => {},
	},
): ExtensionToolContext {
	return {
		cwd: "/tmp",
		hasUI: ui.hasUI,
		ui: { setStatus: () => {}, theme: FAKE_THEME, ...ui },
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
	let commands: Map<string, FakeCommand>;
	let events: Map<string, EventHandler>;
	/** Custom entries the extension appended through the API during this test. */
	let appended: FakeAppend[] = [];
	/** Usage records the extension appended through the API during this test. */
	let usageRecords: UsageRecord[] = [];
	/** Entry renderers the extension registered, keyed by their custom type. */
	let renderers: Map<string, FakeEntryRenderer>;
	const harnesses: Harness[] = [];

	function createFakeChild(options: {
		text?: string;
		stopReason?: "stop" | "aborted" | "error";
		deltas?: string[];
		/** Agent events to emit after subscribing, for the activity view. */
		events?: unknown[];
		/** The child's transcript, for `/child-log`. */
		messages?: FakeChild["state"]["messages"];
		/** Awaited inside `prompt()`, so a test can call a command while the run is in flight. */
		promptWait?: Promise<void>;
		/** Set when the child's run fails outright: `prompt()` rejects. */
		promptError?: Error;
	}): {
		child: FakeChild;
		calls: FakeChildCalls;
	} {
		const calls: FakeChildCalls = {
			abort: vi.fn<() => void>(),
			subscribe: vi.fn<(listener: (event: unknown) => void) => void>(),
			prompts: [] as string[],
			steered: [] as string[],
			onPromptStart: undefined as ((text: string) => void) | undefined,
			listeners: [],
			unsubscribed: [],
		};
		const child: FakeChild = {
			subscribe(listener) {
				calls.subscribe(listener);
				calls.listeners.push(listener);
				for (const delta of options.deltas ?? []) {
					listener({ type: "message_update", assistantMessageEvent: { type: "text_delta", delta } });
				}
				for (const event of options.events ?? []) {
					listener(event);
				}
				const unsubscribe = vi.fn<() => void>();
				calls.unsubscribed.push(unsubscribe);
				return unsubscribe;
			},
			abort: calls.abort,
			steer: async (text: string) => {
				calls.steered.push(text);
			},
			prompt: async (text: string) => {
				calls.prompts.push(text);
				await options.promptWait;
				if (options.promptError) throw options.promptError;
				calls.onPromptStart?.(text);
			},
			getLastAssistantText: () => options.text,
			state: {
				messages:
					options.messages ??
					(options.stopReason === undefined
						? []
						: [fauxAssistantMessage("partial", { stopReason: options.stopReason })]),
			},
			dispose: vi.fn(),
		};
		return { child, calls };
	}

	function stubChild(
		options: {
			text?: string;
			stopReason?: "stop" | "aborted" | "error";
			deltas?: string[];
			events?: unknown[];
			messages?: FakeChild["state"]["messages"];
			promptWait?: Promise<void>;
			promptError?: Error;
		} = {},
	): {
		child: FakeChild;
		calls: FakeChildCalls;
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

	/** A child run held open, so a command reaches its child while the run is in flight. Passing one manager
	 * to several calls puts their children in one registry, which is what addressing them by id needs. */
	function heldRun(task: string, setWidget: Mock<WidgetSetter>, manager: object = SessionManager.inMemory(tempDir)) {
		let release!: () => void;
		const blocking = new Promise<void>((resolve) => {
			release = resolve;
		});
		const stub = stubChild({ text: "answer", promptWait: blocking });
		const run = tool.execute(
			"test",
			{ task },
			undefined,
			undefined,
			createContext(manager, { hasUI: true, setWidget }),
		);
		return { stub, release, run, manager };
	}

	/** Widget snapshots, skipping the final clear (which passes undefined). */
	function widgetLines(setWidget: Mock<WidgetSetter>): string[][] {
		return setWidget.mock.calls.map((call) => call[1]).filter((lines): lines is string[] => Array.isArray(lines));
	}

	/** Render the developed view a setWidget call carries, so a test can read its lines. */
	function detailLines(setWidget: Mock<WidgetSetter>, width = 80): readonly string[] {
		const factory = [...setWidget.mock.calls]
			.map((call) => call[1])
			.find((content): content is (tui: object, theme: object) => DetailComponent => typeof content === "function");
		if (!factory) throw new Error("no developed view was drawn");
		return factory({}, FAKE_THEME).render(width);
	}

	/** Render one delegation record through the registered entry renderer, so a test can read its lines. */
	function entryLines(data: unknown, expanded = false, width = 80): readonly string[] {
		const renderer = renderers.get("delegate");
		if (!renderer) throw new Error("no delegate entry renderer registered");
		const entry: CustomEntry<unknown> = {
			type: "custom",
			customType: "delegate",
			id: "entry-1",
			parentId: null,
			timestamp: new Date(0).toISOString(),
			data,
		};
		const component = renderer(entry, { expanded }, FAKE_THEME);
		if (!component) throw new Error("the delegate entry renderer returned no component");
		return component.render(width);
	}

	/** A registered command by name, so a test can drive it directly. */
	function command(name: string): FakeCommand {
		const found = commands.get(name);
		if (!found) throw new Error(`no ${name} command registered`);
		return found;
	}

	/** Usage as a provider reports it; cache writes are zero throughout these tests. */
	function usage(input: number, output: number, cache = 0): Usage {
		return {
			input,
			output,
			cacheRead: cache,
			cacheWrite: 0,
			totalTokens: input + output,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		};
	}

	/** An assistant message carrying usage, which is what the tally adds up. */
	function messageWithUsage(input: number, output: number, cache = 0): AgentMessage {
		return { ...fauxAssistantMessage("answer"), usage: usage(input, output, cache) };
	}

	/** The last tally text drawn, or undefined where no tally was drawn. */
	function lastTally(setStatus: ReturnType<typeof vi.fn>): string | undefined {
		return setStatus.mock.calls.filter((call) => call[0] === "delegate-tally").at(-1)?.[1];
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
		const extension = createExtension();
		tool = extension.tool;
		commands = extension.commands;
		events = extension.events;
		appended = extension.appended;
		usageRecords = extension.usageRecords;
		renderers = extension.renderers;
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

		it("records the refusal in the parent's transcript", async () => {
			const { manager, options } = await descend(3);
			const usageBefore = usageRecords.length;

			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));

			// The guard fired at depth 3 and created no child, so the record names no session.
			expect(appended.at(-1)).toEqual({ customType: "delegate", data: { kind: "refused", depth: 3 } });
			// The refusal created no child session — the three children are descend()'s — and recorded no
			// spend of its own.
			expect(options).toHaveLength(3);
			expect(usageRecords).toHaveLength(usageBefore);
		});

		it("records the child depth before the session is created", async () => {
			const { manager } = await descend(1);

			const result = await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));

			// The first call registered its child manager at depth 1, so delegating from that manager
			// reads depth 1 and produces a child at depth 2. The registration happened before the
			// session was created, otherwise the lookup here would miss and the depth would stay 0.
			expect(result.details).toMatchObject({ depth: 2 });
		});

		it("runs at the deepest level allowed and refuses one past it", async () => {
			// descend() installs its own stub, so its options array is the one the deepest call records into.
			const { manager, options } = await descend(2);

			const deepest = await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));
			expect(deepest.details).toMatchObject({ depth: 3 });

			const childManager = options.at(-1)?.sessionManager;
			if (!childManager) throw new Error("no child session was created");
			const refused = await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(childManager),
			);

			expect(refused.isError).toBe(true);
			// Three children were created (depths 1, 2, 3); the refused call created none.
			expect(options).toHaveLength(3);
		});

		it("keeps the depth of a child continued with /child", async () => {
			const stub = stubChild({ text: "answer" });
			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);
			const childManager = stub.options.at(-1)?.sessionManager;
			if (!childManager) throw new Error("no child session was created");

			await command("child").handler("check again", createCommandContext(childManager, { notify: vi.fn() }));
			const result = await tool.execute("test", { task: "task" }, undefined, undefined, createContext(childManager));

			// Continuing reuses the child's own session, so it delegates as the depth it already has.
			expect(result.details).toMatchObject({ depth: 2 });
		});
	});

	describe("child session wiring", () => {
		it("creates a child that inherits model and thinking level", async () => {
			const stub = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "do the thing" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			const options = stub.options[0];
			expect(options.sessionManager).toBeInstanceOf(SessionManager);
			expect(options.cwd).toBe("/tmp");
			expect(options.model).toEqual({ provider: "faux", id: "faux-model" });
			expect(options.thinkingLevel).toBe("high");
			// The child requests no tool names: built-in extensions are unavailable to it, so activating a
			// builtin by name would name a tool the child cannot register. Its loadout is whatever the
			// discovered extensions provide.
			expect(options.tools).toBeUndefined();
		});

		it("links a persisted child to its parent's session file", async () => {
			const stub = stubChild({ text: "answer" });
			const parent = SessionManager.create(tempDir, tempDir);

			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(parent));

			const childManager = stub.options[0]?.sessionManager;
			if (!childManager) throw new Error("no child session was created");
			// The child keeps its own file beside the parent's, and its header names the parent's file, so
			// either side leads to the other. A nested delegation chains the same way: the grandchild's header
			// names this child's file.
			expect(childManager.getSessionDir()).toBe(parent.getSessionDir());
			expect(childManager.getHeader()?.parentSession).toBe(parent.getSessionFile());
			expect(childManager.getSessionId()).not.toBe(parent.getSessionId());
		});

		it("puts the child beside a parent opened from an arbitrary path", async () => {
			const stub = stubChild({ text: "answer" });
			// A parent opened with `pi --session <path>` keeps no session directory of its own: its file can
			// sit anywhere, and getSessionDir() is the cwd default rather than the file's directory.
			const parent = SessionManager.open(join(tempDir, "sessions", "parent.jsonl"), undefined, "/tmp");
			const parentFile = parent.getSessionFile();
			if (!parentFile) throw new Error("parent has no session file");
			expect(parent.getSessionDir()).not.toBe(dirname(parentFile));

			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(parent));

			const childManager = stub.options[0]?.sessionManager;
			if (!childManager) throw new Error("no child session was created");
			// The child lands beside the parent's file, not in the cwd default directory, and links back to it.
			expect(childManager.getSessionDir()).toBe(dirname(parentFile));
			expect(childManager.getHeader()?.parentSession).toBe(parentFile);
		});

		it("lists the child beside the parent with its parent path", async () => {
			const stub = stubChild({ text: "answer" });
			const dir = join(tempDir, "sessions");
			const parent = SessionManager.open(join(dir, "parent.jsonl"), undefined, "/tmp");
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(parent));

			const childManager = stub.options[0]?.sessionManager;
			if (!childManager) throw new Error("no child session was created");
			// pi writes a session file once the session has a conversation message, so appending one puts the
			// child's file on disk beside the parent's.
			childManager.appendMessage({ role: "user", content: "task", timestamp: 1 });

			const sessions = await SessionManager.list("/tmp", dir);
			const child = sessions.find((session) => session.id === childManager.getSessionId());
			// The session selector groups by this link, so the child shows under the parent.
			expect(child?.parentSessionPath).toBe(parent.getSessionFile());
		});

		it("chains the grandchild's header to the child's session file", async () => {
			const first = stubChild({ text: "answer" });
			const parent = SessionManager.create(tempDir, tempDir);
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(parent));

			const childManager = first.options[0]?.sessionManager;
			if (!childManager) throw new Error("no child session was created");
			const childFile = childManager.getSessionFile();
			if (!childFile) throw new Error("child has no session file");

			// The child delegates again from its own manager: the grandchild lands beside the child's file and
			// its header names that file, so the chain links both ways at every level.
			const second = stubChild({ text: "answer" });
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(childManager));

			const grandchildManager = second.options[0]?.sessionManager;
			expect(grandchildManager?.getSessionDir()).toBe(dirname(childFile));
			expect(grandchildManager?.getHeader()?.parentSession).toBe(childFile);
		});

		it("keeps the child in memory when the parent keeps no session file", async () => {
			const stub = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			expect(stub.options[0]?.sessionManager.getSessionFile()).toBeUndefined();
		});

		it("records which child ran and how deep it went", async () => {
			const stub = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			const childManager = stub.options[0]?.sessionManager;
			expect(appended).toEqual([
				{
					customType: "delegate",
					data: {
						kind: "delegated",
						child: "#1",
						sessionId: childManager?.getSessionId(),
						sessionFile: undefined,
						depth: 1,
						aborted: false,
					},
				},
			]);
		});

		it("names the child's session file when the child has one", async () => {
			const stub = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.create(tempDir, tempDir)),
			);

			const childManager = stub.options[0]?.sessionManager;
			expect(appended.at(-1)).toMatchObject({
				customType: "delegate",
				data: { kind: "delegated", sessionFile: childManager?.getSessionFile(), depth: 1 },
			});
			expect(childManager?.getSessionFile()).toBeDefined();
		});

		it("omits the child's session file when a run aborted before its first message", async () => {
			stubChild({ text: "answer" });
			const controller = new AbortController();
			controller.abort();

			await tool.execute(
				"test",
				{ task: "task" },
				controller.signal,
				undefined,
				createContext(SessionManager.create(tempDir, tempDir)),
			);

			// The stub child produced no message, so pi never wrote its session file even though the parent is
			// persisted: the entry names the run and omits the path rather than dangling one.
			const entry = appended.at(-1);
			expect(entry?.customType).toBe("delegate");
			const data = entry?.data as { kind: string; aborted: boolean; sessionFile?: string; stopReason?: string };
			expect(data.kind).toBe("delegated");
			expect(data.aborted).toBe(true);
			expect(data.sessionFile).toBeUndefined();
			expect(data.stopReason).toBeUndefined();
		});

		it("records the child's stop reason so completion, cancellation and failure differ", async () => {
			for (const stopReason of ["stop", "aborted", "error"] as const) {
				stubChild({ text: "answer", stopReason });
				await tool.execute(
					"test",
					{ task: "task" },
					undefined,
					undefined,
					createContext(SessionManager.inMemory(tempDir)),
				);
				expect(appended.at(-1)).toMatchObject({
					customType: "delegate",
					data: { kind: "delegated", stopReason },
				});
			}
		});

		it("leaves the child session alive after the call", async () => {
			const { child } = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			expect(child.dispose).not.toHaveBeenCalled();
		});

		it("copies the parent's provider registrations into the child runtime", async () => {
			const stub = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			const childRuntime = (await mocks.modelRuntimeCreate.mock.results[0]?.value) as {
				registerNativeProvider: ReturnType<typeof vi.fn>;
				registerProvider: ReturnType<typeof vi.fn>;
			};
			expect(childRuntime.registerNativeProvider).toHaveBeenCalledWith(PARENT_PROVIDERS.native);
			expect(childRuntime.registerProvider).toHaveBeenCalledWith(PARENT_PROVIDERS.configId, PARENT_PROVIDERS.config);
			// The session runs on the runtime the registrations were copied into.
			expect(stub.options[0].modelRuntime).toBe(childRuntime);
		});

		it("reloads the child's resource loader before creating the session", async () => {
			const stub = stubChild({ text: "answer" });
			// mockResolvedValue keeps the real reload, which reads settings and context files, out of the test.
			const reload = vi.spyOn(DefaultResourceLoader.prototype, "reload").mockResolvedValue(undefined);
			let reloadOrder = 0;

			try {
				await tool.execute(
					"test",
					{ task: "task" },
					undefined,
					undefined,
					createContext(SessionManager.inMemory(tempDir)),
				);
				expect(reload).toHaveBeenCalledTimes(1);
				reloadOrder = reload.mock.invocationCallOrder[0];
			} finally {
				reload.mockRestore();
			}

			expect(stub.options[0].resourceLoader).toBeInstanceOf(DefaultResourceLoader);
			// A fresh loader reports no extensions until it is reloaded, so the order is the guarantee:
			// reloading after the session is created leaves the child without any extension tool.
			expect(reloadOrder).toBeLessThan(mocks.createAgentSession.mock.invocationCallOrder[0]);
		});
	});

	/** The transcript record each delegation appends renders itself; these drive the registered renderer. */
	describe("delegation entry rendering", () => {
		it("registers a renderer for the delegate entry type", () => {
			expect(renderers.has("delegate")).toBe(true);
		});

		it("renders label, session id prefix, depth and end state", () => {
			const text = entryLines({
				kind: "delegated",
				child: "#1",
				sessionId: "3f2a9c1b-9dab-4c9e-8a85-1c2f6d0e4b71",
				sessionFile: join(tempDir, "sessions", "child.jsonl"),
				depth: 1,
				aborted: false,
				stopReason: "stop",
			})
				.map((line) => line.trim())
				.join("\n");
			expect(text).toContain("#1");
			expect(text).toContain("3f2a9c1b");
			expect(text).toContain("L1");
			expect(text).toContain("completed");
			// Collapsed shows the session file's name, not its whole path.
			expect(text).toContain("child.jsonl");
			expect(text).not.toContain(join(tempDir, "sessions", "child.jsonl"));
		});

		it("shows the full session file path when expanded", () => {
			// A wide render, so the whole path sits on one line instead of wrapping.
			const text = entryLines(
				{
					kind: "delegated",
					child: "#1",
					sessionId: "3f2a9c1b-9dab-4c9e-8a85-1c2f6d0e4b71",
					sessionFile: join(tempDir, "sessions", "child.jsonl"),
					depth: 1,
					aborted: false,
					stopReason: "stop",
				},
				true,
				120,
			)
				.map((line) => line.trim())
				.join("\n");
			expect(text).toContain(join(tempDir, "sessions", "child.jsonl"));
		});

		it("names aborted, failed and silent end states", () => {
			const aborted = entryLines({
				kind: "delegated",
				child: "#2",
				sessionId: "aaaaaaaa-0000-4000-8000-000000000000",
				depth: 1,
				aborted: true,
				stopReason: "aborted",
			})
				.map((line) => line.trim())
				.join("\n");
			expect(aborted).toContain("aborted");

			const failed = entryLines({
				kind: "delegated",
				child: "#3",
				sessionId: "bbbbbbbb-0000-4000-8000-000000000000",
				depth: 1,
				aborted: false,
				stopReason: "error",
			})
				.map((line) => line.trim())
				.join("\n");
			expect(failed).toContain("failed");

			// No stop reason at all: the child produced no assistant message.
			const silent = entryLines({
				kind: "delegated",
				child: "#4",
				sessionId: "cccccccc-0000-4000-8000-000000000000",
				depth: 1,
				aborted: false,
			})
				.map((line) => line.trim())
				.join("\n");
			expect(silent).toContain("no output");
		});

		it("names the depth guard for a refusal", () => {
			const text = entryLines({ kind: "refused", depth: 3 })
				.map((line) => line.trim())
				.join("\n");
			expect(text).toContain("refused");
			expect(text).toContain("L3");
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
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);

			const snapshots = setWidget.mock.calls.map((call) => call[1] as string[] | undefined).filter(Boolean);
			const shown = snapshots.at(-1) ?? [];
			expect(shown.some((line) => line.includes("bash find src -name '*.ts'"))).toBe(true);
			expect(shown.some((line) => line.includes("src/b.ts"))).toBe(true);
			expect(shown.some((line) => line.startsWith("v bash") && line.endsWith("(1.5s)"))).toBe(true);
		});

		it("names the child on the panel's first line", async () => {
			const setWidget = vi.fn();
			stubChild({ text: "answer", events: toolEvents() });

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);

			const shown = widgetLines(setWidget).at(-1) ?? [];
			// The header names the child, so panels of concurrent children tell apart.
			expect(shown[0]).toContain("#1");
			expect(shown[0]).toContain("count the files");
			expect(shown[0]).toContain("(L1)");
		});

		it("keeps the panel within the lines the TUI shows, newest last", async () => {
			const setWidget = vi.fn();
			// Fourteen calls: more than the eight activity lines that fit under the header and the marker, so the
			// earliest scroll off.
			const events = Array.from({ length: 14 }, (_, index) => [
				{
					type: "tool_execution_start",
					toolCallId: `call-${index}`,
					toolName: "bash",
					args: { command: `cmd-${index}` },
				},
				{
					type: "tool_execution_end",
					toolCallId: `call-${index}`,
					toolName: "bash",
					isError: false,
					durationMs: 100,
				},
			]).flat();
			stubChild({ text: "answer", events });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);

			const snapshots = setWidget.mock.calls.flatMap((call) => {
				const lines = call[1] as string[] | undefined;
				return lines ? [lines] : [];
			});
			// The TUI keeps ten lines and prints its own "... (widget truncated)" past that, so staying at ten
			// is what keeps the newest line on screen instead of the oldest.
			for (const snapshot of snapshots) expect(snapshot.length).toBeLessThanOrEqual(10);

			const last = snapshots.at(-1) ?? [];
			expect(last).toHaveLength(10);
			// The header names the child on top, and the marker counts what scrolled off below it.
			expect(last[0]).toContain("#1");
			expect(last[1]).toBe("... 6 earlier");
			expect(last.at(-1)).toContain("cmd-13");
			expect(last.some((line) => line.includes("cmd-0"))).toBe(false);
		});

		it("counts what scrolled off as the child works", async () => {
			const setWidget = vi.fn();
			const events = Array.from({ length: 12 }, (_, index) => [
				{
					type: "tool_execution_start",
					toolCallId: `call-${index}`,
					toolName: "bash",
					args: { command: `cmd-${index}` },
				},
				{
					type: "tool_execution_end",
					toolCallId: `call-${index}`,
					toolName: "bash",
					isError: false,
					durationMs: 100,
				},
			]).flat();
			stubChild({ text: "answer", events });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);

			const markers = [
				...new Set(
					setWidget.mock.calls.flatMap((call) => {
						const lines = (call[1] as string[] | undefined) ?? [];
						return lines.filter((line) => line.startsWith("... "));
					}),
				),
			];
			// The marker appears once more activity lines arrive than the eight that fit under the header, and its
			// count is the number dropped. Each state is drawn twice, once when the call starts and once when it
			// finishes, so duplicates collapse.
			expect(markers).toEqual(["... 1 earlier", "... 2 earlier", "... 3 earlier", "... 4 earlier"]);
		});

		it("clears the widget once the child finishes", async () => {
			const setWidget = vi.fn();
			stubChild({ text: "answer", events: toolEvents("src/b.ts") });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);

			expect(setWidget.mock.calls.at(-1)?.[1]).toBeUndefined();
		});

		it("shows the task, the child depth and the session id prefix in the footer status", async () => {
			const setStatus = vi.fn();
			const stub = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "count the TypeScript files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			const childManager = stub.options[0]?.sessionManager;
			if (!childManager) throw new Error("no child session was created");
			// The id prefix is what ties the footer line to the child's own session file.
			expect(setStatus.mock.calls.at(0)).toEqual([
				"delegate #1",
				`delegate #1 ${childManager.getSessionId().slice(0, 8)}: count the TypeScript files (L1)`,
			]);
		});

		it("clears the footer status once the child finishes", async () => {
			const setStatus = vi.fn();
			stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "count the TypeScript files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			expect(setStatus.mock.calls.at(-1)).toEqual(["delegate #1", undefined]);
		});

		it("labels the grandchild while the child delegates again", async () => {
			const setStatus = vi.fn();
			const stub = stubChild({
				text: "answer",
				events: [
					{
						type: "tool_execution_start",
						toolCallId: "inner",
						toolName: "delegate",
						args: { task: "count the Markdown files" },
					},
					{
						type: "tool_execution_end",
						toolCallId: "inner",
						toolName: "delegate",
						result: { content: [{ type: "text", text: "done" }] },
						isError: false,
						durationMs: 400,
					},
				],
			});

			await tool.execute(
				"test",
				{ task: "count the TypeScript files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			const childManager = stub.options[0]?.sessionManager;
			if (!childManager) throw new Error("no child session was created");
			const short = childManager.getSessionId().slice(0, 8);
			const labels = setStatus.mock.calls.map((call) => call[1]);
			// The child is headless, so the parent draws the nested level from its own event stream: the
			// grandchild's label replaces the child's while that call runs, and the child's label returns.
			const nested = labels.indexOf(`delegate #1 ${short}: count the Markdown files (L2)`);
			expect(nested).toBeGreaterThan(0);
			expect(labels[nested + 1]).toBe(`delegate #1 ${short}: count the TypeScript files (L1)`);
		});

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
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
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
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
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
				createContext(SessionManager.inMemory(tempDir), { hasUI: false, setWidget }),
			);

			expect(setWidget).not.toHaveBeenCalled();
		});

		it("draws the activity view again when a continued child works", async () => {
			const setWidget = vi.fn();
			const stub = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);
			expect(setWidget.mock.calls.at(-1)?.[1]).toBeUndefined();

			// The view went with the finished run, so the next turn of a continued child draws its own panel.
			stub.calls.listeners[0]?.({ type: "turn_start" });
			const redrawn = setWidget.mock.calls.at(-1)?.[1] as string[] | undefined;
			// The redrawn panel still names the child: the spawn options carry over, header included.
			expect(redrawn?.[0]).toContain("#1");
			expect(redrawn?.[0]).toContain("task");
		});

		it("keeps the child's depth and header when a continued turn redraws its panel", async () => {
			const setWidget = vi.fn<WidgetSetter>();
			const stub = stubChild({ text: "answer" });
			await tool.execute(
				"test",
				{ task: "first" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);
			const childManager = stub.options[0]?.sessionManager;
			if (!childManager) throw new Error("no child session was created");

			// Delegating from the child makes it a parent at depth 2, so its own activity is indented one level
			// and its panel header reads L2.
			const second = stubChild({ text: "answer" });
			await tool.execute(
				"test",
				{ task: "second" },
				undefined,
				undefined,
				createContext(childManager, { hasUI: true, setWidget }),
			);

			// The depth-2 child's run ended; its next turn draws a fresh panel from the spawn options.
			const listener = second.calls.listeners[0];
			if (!listener) throw new Error("the child was never subscribed");
			listener({ type: "turn_start" });
			listener({
				type: "message_update",
				assistantMessageEvent: { type: "thinking_delta", delta: "checking again" },
			});

			const shown = widgetLines(setWidget).at(-1) ?? [];
			expect(shown[0]).toContain("#1");
			expect(shown[0]).toContain("second");
			expect(shown[0]).toContain("(L2)");
			// The depth carried over too: the continued child's own line sits one level below its parent.
			expect(shown).toContainEqual("  ↳ ~ thinking checking again");
		});
	});

	describe("nested activity relay", () => {
		/** What a grandchild does: thinking, then a tool call that finishes. */
		const grandchildEvents = [
			{ type: "message_update", assistantMessageEvent: { type: "thinking_delta", delta: "looking at src" } },
			{ type: "tool_execution_start", toolCallId: "inner", toolName: "read", args: { path: "src/a.ts" } },
			{
				type: "tool_execution_end",
				toolCallId: "inner",
				toolName: "read",
				result: { content: [{ type: "text", text: "file contents" }] },
				isError: false,
				durationMs: 120,
			},
		];

		it("draws a grandchild's activity one level deeper in the parent widget", async () => {
			const parentSetWidget = vi.fn<WidgetSetter>();
			const childSetWidget = vi.fn<WidgetSetter>();
			const { stub, release, run } = heldRun("first", parentSetWidget);
			await new Promise((resolve) => setImmediate(resolve));
			const childManager = stub.options.at(-1)?.sessionManager;
			if (!childManager) throw new Error("no child session was created");

			// The child is headless: it draws nothing and reports what the grandchild does instead.
			stubChild({ text: "answer", events: grandchildEvents });
			await tool.execute(
				"test",
				{ task: "second" },
				undefined,
				undefined,
				createContext(childManager, { hasUI: false, setWidget: childSetWidget }),
			);

			expect(childSetWidget).not.toHaveBeenCalled();
			const shown = widgetLines(parentSetWidget).at(-1) ?? [];
			expect(shown).toContainEqual("  ↳ ~ thinking looking at src");
			expect(shown.some((line) => line.startsWith("  ↳ v read src/a.ts"))).toBe(true);

			release();
			await run;
		});

		it("leaves the child's own lines flat and indents only the nested level", async () => {
			const parentSetWidget = vi.fn<WidgetSetter>();
			const { stub, release, run } = heldRun("first", parentSetWidget);
			await new Promise((resolve) => setImmediate(resolve));
			const childManager = stub.options.at(-1)?.sessionManager;
			if (!childManager) throw new Error("no child session was created");

			// The child thinks out loud as well: its own line stays flat, the grandchild's is marked.
			stubChild({ text: "answer", events: [{ type: "turn_start" }, ...grandchildEvents] });
			stub.calls.listeners[0]?.({
				type: "message_update",
				assistantMessageEvent: { type: "thinking_delta", delta: "child thought" },
			});
			await tool.execute(
				"test",
				{ task: "second" },
				undefined,
				undefined,
				createContext(childManager, { hasUI: false, setWidget: vi.fn() }),
			);

			const shown = widgetLines(parentSetWidget).at(-1) ?? [];
			expect(shown).toContainEqual("~ thinking child thought");
			expect(shown).toContainEqual("  ↳ ~ thinking looking at src");

			release();
			await run;
		});

		it("reports nothing when no parent is listening", async () => {
			stubChild({ text: "answer", events: grandchildEvents });
			const setWidget = vi.fn();

			const result = await tool.execute(
				"test",
				{ task: "second" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);

			// A root session registers a sink for its own child, not for itself, so nothing is reported up and
			// the call behaves like any other delegation.
			expect(result.isError).toBeFalsy();
			expect(widgetLines(setWidget).flat()).not.toContainEqual(expect.stringContaining("↳"));
		});

		it("stops reporting once the parent session has ended", async () => {
			const parentSetWidget = vi.fn<WidgetSetter>();
			const { stub, release, run, manager } = heldRun("first", parentSetWidget);
			await new Promise((resolve) => setImmediate(resolve));
			const childManager = stub.options.at(-1)?.sessionManager;
			if (!childManager) throw new Error("no child session was created");

			events.get("session_shutdown")?.({}, createCommandContext(manager, { notify: vi.fn() }));

			stubChild({ text: "answer", events: grandchildEvents });
			await tool.execute(
				"test",
				{ task: "second" },
				undefined,
				undefined,
				createContext(childManager, { hasUI: false, setWidget: vi.fn() }),
			);

			// The relay went with the session, so a grandchild two levels down no longer reaches the widget.
			expect(widgetLines(parentSetWidget).flat()).not.toContainEqual(expect.stringContaining("↳"));

			release();
			await run;
		});

		it("keeps the relay of a finished concurrent child for its next turn", async () => {
			const parentSetWidget = vi.fn<WidgetSetter>();
			const first = heldRun("first", parentSetWidget);
			await new Promise((resolve) => setImmediate(resolve));
			const firstManager = first.stub.options.at(-1)?.sessionManager;
			if (!firstManager) throw new Error("no child session was created");

			// A later delegation no longer replaces the first child, so its relay survives the run: when a
			// continued turn draws a fresh panel, a grandchild below the child still reaches it.
			const second = heldRun("second", parentSetWidget);
			await new Promise((resolve) => setImmediate(resolve));
			first.release();
			await first.run;

			first.stub.calls.listeners[0]?.({ type: "turn_start" });
			stubChild({ text: "answer", events: grandchildEvents });
			await tool.execute(
				"test",
				{ task: "stale" },
				undefined,
				undefined,
				createContext(firstManager, { hasUI: false, setWidget: vi.fn() }),
			);
			const shown = widgetLines(parentSetWidget).at(-1) ?? [];
			expect(shown).toContainEqual("  ↳ ~ thinking looking at src");

			second.release();
			await second.run;
		});
	});

	describe("delegation tally", () => {
		it("adds what the child spent and keeps it after the run", async () => {
			const setStatus = vi.fn();
			stubChild({ events: [{ type: "message_end", message: messageWithUsage(1200, 340) }] });

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			// The tally is never cleared, so it is what remains on the footer once the label is dropped.
			expect(lastTally(setStatus)).toBe("delegations 1 · ↑1.2k ↓340");
			expect(setStatus.mock.calls.some((call) => call[0] === "delegate #1" && call[1] === undefined)).toBe(true);
		});

		it("updates the tally while the child is still running", async () => {
			const setStatus = vi.fn();
			stubChild({
				events: [
					{ type: "message_end", message: messageWithUsage(1200, 340) },
					{
						type: "tool_execution_start",
						toolCallId: "inner",
						toolName: "delegate",
						args: { task: "count the shell scripts" },
					},
					{ type: "message_end", message: messageWithUsage(800, 160) },
					{
						type: "tool_execution_end",
						toolCallId: "inner",
						toolName: "delegate",
						result: { content: [{ type: "text", text: "done" }] },
						isError: false,
						durationMs: 300,
					},
				],
			});

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			// The figure moves during the run, so the parent sees a nested delegation's spend before the
			// whole delegation returns.
			expect(setStatus.mock.calls.map((call) => call[1])).toContain("delegations 1 · ↑1.2k ↓340");
			expect(lastTally(setStatus)).toBe("delegations 1 · ↑2.0k ↓500");
		});

		it("shows cached prompt tokens next to the uncached ones", async () => {
			const setStatus = vi.fn();
			// What a caching provider reports for a child whose prompt is mostly a cache hit: the system
			// prompt, tool definitions and skills arrive as cacheRead, which `input` does not include.
			stubChild({ events: [{ type: "message_end", message: messageWithUsage(169, 289, 12000) }] });

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			expect(lastTally(setStatus)).toBe("delegations 1 · ↑169 ↓289 · 12k cache");
		});

		it("counts a child that emitted nothing as a delegation without tokens", async () => {
			const setStatus = vi.fn();
			stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			expect(lastTally(setStatus)).toBe("delegations 1 · ↑0 ↓0");
		});

		it("adds every depth to the same tally", async () => {
			const stub = stubChild({ events: [{ type: "message_end", message: messageWithUsage(1200, 340) }] });
			const setStatus = vi.fn();
			const options = { hasUI: true, setWidget: () => {}, setStatus };
			const manager: object = SessionManager.inMemory(tempDir);

			await tool.execute("test", { task: "first" }, undefined, undefined, createContext(manager, options));
			const childManager = stub.options.at(-1)?.sessionManager;
			if (!childManager) throw new Error("no child session was created");

			// The grandchild runs from the child's manager, which the parent recorded the tally under: its
			// tokens have to land in the same total instead of a tally nobody reads.
			await tool.execute("test", { task: "second" }, undefined, undefined, createContext(childManager, options));

			expect(lastTally(setStatus)).toBe("delegations 2 · ↑2.4k ↓680");
		});

		it("adds a nested child's compaction to the same total", async () => {
			const stub = stubChild({ events: [{ type: "message_end", message: messageWithUsage(1200, 340) }] });
			const setStatus = vi.fn();
			const options = { hasUI: true, setWidget: () => {}, setStatus };
			await tool.execute(
				"test",
				{ task: "first" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), options),
			);
			const childManager = stub.options.at(-1)?.sessionManager;
			if (!childManager) throw new Error("no child session was created");

			// The grandchild compresses its own history. That spend arrives as entry_appended rather than as
			// a streamed message, and the tally has to take it from a session two levels down.
			const childSessionManager = SessionManager.inMemory(tempDir);
			const id = childSessionManager.appendCompaction("summary", null, 1000, undefined, false, usage(700, 0));
			const entry = childSessionManager.getEntry(id);
			if (!entry) throw new Error("no compaction entry");
			stubChild({ events: [{ type: "entry_appended", entry }] });
			await tool.execute("test", { task: "second" }, undefined, undefined, createContext(childManager, options));

			expect(lastTally(setStatus)).toBe("delegations 2 · ↑1.9k ↓340");
		});

		it("counts what a failed nested child spent", async () => {
			const stub = stubChild({ events: [{ type: "message_end", message: messageWithUsage(1200, 340) }] });
			const setStatus = vi.fn();
			const options = { hasUI: true, setWidget: () => {}, setStatus };
			await tool.execute(
				"test",
				{ task: "first" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), options),
			);
			const childManager = stub.options.at(-1)?.sessionManager;
			if (!childManager) throw new Error("no child session was created");

			// The grandchild emits a turn and then its run fails. What it already spent is still spend, and
			// the subscription the parent set up before the run outlives the failure.
			stubChild({
				events: [{ type: "message_end", message: messageWithUsage(500, 60) }],
				promptError: new Error("provider failed"),
			});
			await expect(
				tool.execute("test", { task: "second" }, undefined, undefined, createContext(childManager, options)),
			).rejects.toThrow("provider failed");

			expect(lastTally(setStatus)).toBe("delegations 2 · ↑1.7k ↓400");
		});

		it("does not count a refusal as a delegation", async () => {
			const stub = stubChild({ events: [{ type: "message_end", message: messageWithUsage(1200, 340) }] });
			const setStatus = vi.fn();
			const options = { hasUI: true, setWidget: () => {}, setStatus };
			let manager: object = SessionManager.inMemory(tempDir);
			for (let i = 0; i < 3; i++) {
				await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager, options));
				const created = stub.options.at(-1)?.sessionManager;
				if (!created) throw new Error("no child session was created");
				manager = created;
			}

			const refused = await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(manager, options),
			);

			expect(refused.isError).toBe(true);
			// The guard runs before the delegation is counted, so a refused call leaves the footer line alone.
			expect(lastTally(setStatus)).toBe("delegations 3 · ↑3.6k ↓1.0k");
		});

		it("starts a fresh tally for another session", async () => {
			stubChild({ events: [{ type: "message_end", message: messageWithUsage(1200, 340) }] });
			const setStatus = vi.fn();
			const options = { hasUI: true, setWidget: () => {}, setStatus };

			await tool.execute(
				"test",
				{ task: "first" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), options),
			);
			await tool.execute(
				"test",
				{ task: "second" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), options),
			);

			// Keyed by session manager, so the second session's footer does not inherit the first's total.
			expect(lastTally(setStatus)).toBe("delegations 1 · ↑1.2k ↓340");
		});

		it("counts what a continued child spends after its run", async () => {
			const stub = stubChild({ events: [{ type: "message_end", message: messageWithUsage(1200, 340) }] });
			const setStatus = vi.fn();

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			// The child stays subscribed once the delegation has returned, so `/child` spend still counts.
			const listener = stub.calls.listeners[0];
			if (!listener) throw new Error("the child was never subscribed");
			listener({ type: "message_end", message: messageWithUsage(800, 160) });

			expect(lastTally(setStatus)).toBe("delegations 1 · ↑2.0k ↓500");
		});

		it("counts a compaction inside the child", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const id = manager.appendCompaction("summary", null, 1000, undefined, false, usage(1200, 340));
			const entry = manager.getEntry(id);
			if (!entry) throw new Error("no compaction entry");
			const setStatus = vi.fn();
			stubChild({ events: [{ type: "entry_appended", entry }] });

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			// What the child paid to compress its own history is spend like any other, and pi's own footer
			// counts it too.
			expect(lastTally(setStatus)).toBe("delegations 1 · ↑1.2k ↓340");
		});

		it("records what the delegation spent in the parent's session", async () => {
			stubChild({ events: [{ type: "message_end", message: messageWithUsage(1200, 340) }] });

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			// One record per run, named after the model the child ran. The cost block stays zero: the tally
			// counts tokens and carries no prices.
			expect(usageRecords).toEqual([
				{
					kind: "subagent",
					provider: "faux",
					model: "faux-model",
					usage: {
						input: 1200,
						output: 340,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 1540,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
				},
			]);
		});

		it("records one entry per run, not per message", async () => {
			stubChild({
				events: [
					{ type: "message_end", message: messageWithUsage(700, 100) },
					{ type: "message_end", message: messageWithUsage(500, 240) },
				],
			});

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			expect(usageRecords).toHaveLength(1);
			expect(usageRecords[0]?.usage).toMatchObject({ input: 1200, output: 340 });
		});

		it("records only what the current run spent", async () => {
			stubChild({ events: [{ type: "message_end", message: messageWithUsage(1000, 0) }] });
			const manager = SessionManager.inMemory(tempDir);

			await tool.execute("test", { task: "first" }, undefined, undefined, createContext(manager));
			await tool.execute("test", { task: "second" }, undefined, undefined, createContext(manager));

			// The shared tally holds both runs' tokens; each record carries only the run it belongs to.
			expect(usageRecords.map((record) => record.usage.input)).toEqual([1000, 1000]);
		});

		it("records each concurrent delegation's own tokens, not the shared total", async () => {
			// Two delegate calls in one assistant message run concurrently (the agent loop runs a message's
			// tool calls with Promise.all). Each record must carry only its own child's spend; a snapshot of
			// the shared total would report both at 3000.
			const first = createFakeChild({ events: [{ type: "message_end", message: messageWithUsage(1000, 0) }] });
			const second = createFakeChild({ events: [{ type: "message_end", message: messageWithUsage(0, 2000) }] });
			const setStatus = vi.fn();
			const created: CreateOptions[] = [];
			mocks.createAgentSession.mockImplementation(async (createOptions: CreateOptions) => {
				created.push(createOptions);
				return { session: created.length === 1 ? first.child : second.child };
			});

			const manager = SessionManager.inMemory(tempDir);
			const options = { hasUI: true, setWidget: () => {}, setStatus };
			await Promise.all([
				tool.execute("test", { task: "first" }, undefined, undefined, createContext(manager, options)),
				tool.execute("test", { task: "second" }, undefined, undefined, createContext(manager, options)),
			]);

			expect(usageRecords).toHaveLength(2);
			const usages = usageRecords.map((record) => record.usage);
			expect(usages).toContainEqual(expect.objectContaining({ input: 1000, output: 0 }));
			expect(usages).toContainEqual(expect.objectContaining({ input: 0, output: 2000 }));
			// The footer total is the sum of both runs, not inflated by either reporting the other's spend.
			expect(lastTally(setStatus)).toBe("delegations 2 · ↑1.0k ↓2.0k");
		});

		it("records what an errored run spent and leaves exactly one entry", async () => {
			stubChild({
				events: [{ type: "message_end", message: messageWithUsage(500, 60) }],
				promptError: new Error("provider failed"),
			});

			await expect(
				tool.execute(
					"test",
					{ task: "task" },
					undefined,
					undefined,
					createContext(SessionManager.inMemory(tempDir)),
				),
			).rejects.toThrow("provider failed");

			// The run failed after spending, and is still recorded once: one pointer entry, one usage record.
			expect(appended).toHaveLength(1);
			expect(appended[0]?.customType).toBe("delegate");
			expect(usageRecords).toHaveLength(1);
			expect(usageRecords[0]?.usage).toMatchObject({ input: 500, output: 60 });
		});

		it("skips the usage record when the context names no model", async () => {
			stubChild({ events: [{ type: "message_end", message: messageWithUsage(500, 60) }] });

			const ctx = { ...createContext(SessionManager.inMemory(tempDir)), model: undefined };
			await tool.execute("test", { task: "task" }, undefined, undefined, ctx);

			// Nothing to name the spend with. The run is still recorded and tallied; only the usage record
			// is skipped.
			expect(appended).toHaveLength(1);
			expect(usageRecords).toHaveLength(0);
		});

		it("does not count a delegation's own usage record twice", async () => {
			const recorded = SessionManager.inMemory(tempDir).appendUsage("subagent", "faux", "faux-model", usage(500, 0));
			const setStatus = vi.fn();
			stubChild({ events: [{ type: "entry_appended", entry: recorded }] });

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			// A delegation's record repeats spend the child's messages already counted, so the tally skips it;
			// a record from anywhere else still counts ("counts usage the child recorded outside its transcript").
			expect(lastTally(setStatus)).toBe("delegations 1 · ↑0 ↓0");
		});

		it("counts usage the child recorded outside its transcript", async () => {
			const recorded = SessionManager.inMemory(tempDir).appendUsage(
				"cache_warm",
				"faux",
				"faux-model",
				usage(500, 0),
			);
			const setStatus = vi.fn();
			stubChild({ events: [{ type: "entry_appended", entry: recorded }] });

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			expect(lastTally(setStatus)).toBe("delegations 1 · ↑500 ↓0");
		});

		it("keeps a subagent usage record out of the model-visible context", () => {
			const manager = SessionManager.inMemory(tempDir);
			manager.appendMessage({ role: "user", content: "hello", timestamp: 1 });
			manager.appendUsage("subagent", "faux", "faux-model", usage(500, 60));

			// pi renders usage entries as no context messages, so the record pi's totals count never enters a
			// model's window.
			const projection = manager.buildSessionProjection();
			expect(projection.messages).toHaveLength(1);
			expect(projection.messages[0]?.role).toBe("user");
		});

		it("counts a tool result that carried usage", async () => {
			const toolResult: AgentMessage = {
				role: "toolResult",
				toolCallId: "call",
				toolName: "read",
				content: [fauxText("output")],
				isError: false,
				timestamp: 0,
				usage: usage(1200, 340),
			};
			const setStatus = vi.fn();
			stubChild({ events: [{ type: "message_end", message: toolResult }] });

			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);

			expect(lastTally(setStatus)).toBe("delegations 1 · ↑1.2k ↓340");
		});

		it("keeps both concurrent children subscribed", async () => {
			const stub = stubChild();
			const setStatus = vi.fn();
			const options = { hasUI: true, setWidget: () => {}, setStatus };
			const manager: object = SessionManager.inMemory(tempDir);

			await tool.execute("test", { task: "first" }, undefined, undefined, createContext(manager, options));
			await tool.execute("test", { task: "second" }, undefined, undefined, createContext(manager, options));

			// One subscription per delegation, and neither is detached by the other: each child keeps its own
			// slot, so either stays steerable and counted. Eviction or the session ending detaches them.
			expect(stub.calls.unsubscribed).toHaveLength(2);
			expect(stub.calls.unsubscribed[0]).not.toHaveBeenCalled();
			expect(stub.calls.unsubscribed[1]).not.toHaveBeenCalled();
			expect(lastTally(setStatus)).toBe("delegations 2 · ↑0 ↓0");
		});

		it("drops the oldest finished child past the bound", async () => {
			const stub = stubChild();
			const options = { hasUI: false, setWidget: () => {} };
			const manager: object = SessionManager.inMemory(tempDir);

			for (let i = 0; i < 9; i++) {
				await tool.execute("test", { task: `task ${i}` }, undefined, undefined, createContext(manager, options));
			}

			// Nine children exceed the bound of eight live ones: the first finished child is dropped and its
			// subscription detached, while every newer child keeps its slot.
			expect(stub.calls.unsubscribed).toHaveLength(9);
			expect(stub.calls.unsubscribed[0]).toHaveBeenCalled();
			for (const unsubscribe of stub.calls.unsubscribed.slice(1)) {
				expect(unsubscribe).not.toHaveBeenCalled();
			}
		});

		it("detaches the child when the parent session ends", async () => {
			const stub = stubChild();
			const manager: object = SessionManager.inMemory(tempDir);
			await tool.execute("test", { task: "first" }, undefined, undefined, createContext(manager));

			const handler = events.get("session_shutdown");
			if (!handler) throw new Error("no session_shutdown handler registered");
			handler({ type: "session_shutdown" }, createCommandContext(manager, { notify: vi.fn() }));

			// The child outlives its run, so without this the subscription would live past the session.
			expect(stub.calls.unsubscribed[0]).toHaveBeenCalled();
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
				createContext(SessionManager.inMemory(tempDir)),
			);

			expect(updates.map((update) => update.content[0].text)).toEqual(["hello", "hello world"]);
			expect(updates[0].details).toMatchObject({ depth: 1, done: false });
		});

		it("aborts the child when the signal is already aborted", async () => {
			const { calls } = stubChild({ text: "answer" });
			const controller = new AbortController();
			controller.abort();

			await tool.execute(
				"test",
				{ task: "task" },
				controller.signal,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			expect(calls.abort).toHaveBeenCalledTimes(1);
		});

		it("removes the abort listener once the child finishes", async () => {
			const { calls } = stubChild({ text: "answer" });
			const controller = new AbortController();

			await tool.execute(
				"test",
				{ task: "task" },
				controller.signal,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);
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
				createContext(SessionManager.inMemory(tempDir)),
			);

			expect(calls.prompts).toHaveLength(1);
			expect(calls.prompts[0]).toContain("summarise this directory");
			expect(calls.prompts[0]).toContain("Return format the caller expects:");
			expect(calls.prompts[0]).toContain("two sentences, no preamble");
		});

		it("sends a bare task when no expectation is given", async () => {
			const { calls } = stubChild({ text: "answer" });

			await tool.execute(
				"test",
				{ task: "summarise this directory" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			expect(calls.prompts).toEqual(["summarise this directory"]);
		});
	});

	describe("result", () => {
		it("returns the child's final text with its depth", async () => {
			stubChild({ text: "the answer" });

			const result = await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			expect(result.isError).toBeUndefined();
			expect(result.content[0]).toMatchObject({ type: "text", text: "the answer" });
			expect(result.details).toMatchObject({ depth: 1, aborted: false });
		});

		it("marks an errored child as an error result and keeps its streamed text", async () => {
			stubChild({ stopReason: "error", deltas: ["half a thought"] });

			const result = await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir)),
			);

			expect(result.isError).toBe(true);
			expect(result.content[0]).toMatchObject({ type: "text", text: "half a thought" });
			expect(result.details).toMatchObject({ depth: 1, stopReason: "error", partial: true });
		});
	});

	/** Interaction with the child after a delegation: steer it while it runs, stop it, read it. */
	describe("child commands", () => {
		it("warns when no child session exists yet", async () => {
			const notify = vi.fn();

			await command("child").handler("go", createCommandContext({}, { notify }));
			await command("children").handler("", createCommandContext({}, { notify }));

			expect(notify).toHaveBeenCalledWith("No child sessions yet.", "warning");
		});

		it("asks for a message when /child has none", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			const { calls } = stubChild({ text: "answer" });
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));

			await command("child").handler("   ", createCommandContext(manager, { notify }));

			expect(notify).toHaveBeenCalledWith("Usage: /child [#id] <message>", "warning");
			expect(calls.prompts).toEqual(["task"]);
		});

		it("steers the child while its run is in flight", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			let release!: () => void;
			const blocking = new Promise<void>((resolve) => {
				release = resolve;
			});
			const { calls } = stubChild({ text: "answer", promptWait: blocking });
			const run = tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));
			await new Promise((resolve) => setImmediate(resolve));

			await command("child").handler("use rg, not find", createCommandContext(manager, { notify }));

			expect(calls.steered).toEqual(["use rg, not find"]);
			expect(calls.prompts).toEqual(["task"]);
			expect(notify).toHaveBeenCalledWith("Steered child #1: use rg, not find", "info");

			release();
			await run;
			expect(calls.steered).toHaveLength(1);
		});

		it("steers only the named child when two are running", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			const setWidget = vi.fn<WidgetSetter>();
			// Both runs share one parent session, so both children sit in one registry as live siblings. Each
			// run is awaited far enough for its handle to register before the next stub replaces the child
			// factory, and again before the command, so both are running when it arrives.
			const first = heldRun("first", setWidget, manager);
			await new Promise((resolve) => setImmediate(resolve));
			const second = heldRun("second", setWidget, manager);
			await new Promise((resolve) => setImmediate(resolve));

			await command("child").handler("#1 use rg, not find", createCommandContext(manager, { notify }));

			// The named child is steered while it runs; the other keeps running and its steer is never called.
			expect(first.stub.calls.steered).toEqual(["use rg, not find"]);
			expect(second.stub.calls.steered).toEqual([]);
			expect(notify).toHaveBeenCalledWith("Steered child #1: use rg, not find", "info");

			second.release();
			await second.run;
			first.release();
			await first.run;
		});

		it("steers the single live child when its id is left out", async () => {
			const setWidget = vi.fn<WidgetSetter>();
			const notify = vi.fn();
			const { stub, release, run, manager } = heldRun("task", setWidget);
			await new Promise((resolve) => setImmediate(resolve));

			// With one live child the id may be left out: resolution falls back to it, and the notification
			// still names which child was steered.
			await command("child").handler("use rg, not find", createCommandContext(manager, { notify }));

			expect(stub.calls.steered).toEqual(["use rg, not find"]);
			expect(notify).toHaveBeenCalledWith("Steered child #1: use rg, not find", "info");

			release();
			await run;
		});

		it("steers the whole message but notifies a one-line preview", async () => {
			const setWidget = vi.fn<WidgetSetter>();
			const notify = vi.fn();
			const { stub, release, run, manager } = heldRun("task", setWidget);
			await new Promise((resolve) => setImmediate(resolve));

			// Past the 200-character preview cap: the child receives every character, the notification shows
			// the one-line version oneLine produces.
			const message = `${"a".repeat(199)} tail`;
			await command("child").handler(message, createCommandContext(manager, { notify }));

			expect(stub.calls.steered).toEqual([message]);
			expect(notify).toHaveBeenCalledWith(`Steered child #1: ${"a".repeat(199)}…`, "info");

			release();
			await run;
		});

		it("continues the child after its run has finished", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			const { calls } = stubChild({ text: "the answer" });
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));

			await command("child").handler("now check the tests too", createCommandContext(manager, { notify }));

			expect(calls.prompts).toEqual(["task", "now check the tests too"]);
			expect(notify).toHaveBeenCalledWith("#1: the answer", "info");
		});

		it("addresses the named child when two delegations share a turn", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			// The agent loop runs one assistant message's tool calls concurrently, so both delegations
			// overlap. Labels are assigned at launch in call order: the first call is #1, the second #2, and
			// each keeps its own slot instead of replacing the other.
			const first = createFakeChild({ text: "first answer" });
			const second = createFakeChild({ text: "second answer" });
			let callCount = 0;
			mocks.createAgentSession.mockImplementation(async () => {
				const child = callCount === 0 ? first.child : second.child;
				callCount += 1;
				return { session: child };
			});

			await tool.execute("test", { task: "first" }, undefined, undefined, createContext(manager));
			await tool.execute("test", { task: "second" }, undefined, undefined, createContext(manager));

			await command("child").handler("#2 keep going", createCommandContext(manager, { notify }));

			// The named child is continued; the other keeps its own transcript and is left alone.
			expect(second.calls.prompts).toEqual(["second", "keep going"]);
			expect(first.calls.prompts).toEqual(["first"]);
			expect(notify).toHaveBeenCalledWith("#2: second answer", "info");
		});

		it("asks which child when two are live and none is named", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			stubChild({ text: "answer" });
			await tool.execute("test", { task: "first" }, undefined, undefined, createContext(manager));
			await tool.execute("test", { task: "second" }, undefined, undefined, createContext(manager));

			await command("child").handler("keep going", createCommandContext(manager, { notify }));

			expect(notify).toHaveBeenCalledWith("Which child? Live: #1, #2.", "warning");
		});

		it("lists the live children when an unknown id is given", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			stubChild({ text: "answer" });
			await tool.execute("test", { task: "first" }, undefined, undefined, createContext(manager));

			await command("child").handler("#9 keep going", createCommandContext(manager, { notify }));

			expect(notify).toHaveBeenCalledWith("No child #9. Live: #1.", "warning");
		});

		it("lists every live child with its state, depth, session id and task", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			let release!: () => void;
			const blocking = new Promise<void>((resolve) => {
				release = resolve;
			});
			const first = createFakeChild({ text: "a", promptWait: blocking });
			const second = createFakeChild({ text: "b" });
			const created: CreateOptions[] = [];
			let callCount = 0;
			mocks.createAgentSession.mockImplementation(async (createOptions: CreateOptions) => {
				created.push(createOptions);
				return { session: callCount++ === 0 ? first.child : second.child };
			});

			const running = tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(manager),
			);
			await new Promise((resolve) => setImmediate(resolve));
			await tool.execute("test", { task: "count the scripts" }, undefined, undefined, createContext(manager));

			const firstManager = created[0]?.sessionManager;
			const secondManager = created[1]?.sessionManager;
			if (!firstManager || !secondManager) throw new Error("no child sessions were created");

			await command("children").handler("", createCommandContext(manager, { notify }));

			// Each line carries the child's label, state, depth and the first eight characters of its session id,
			// which ties it to the child's own session file.
			expect(notify.mock.calls.map((call) => call[0])).toEqual([
				`#1 running L1 · ${firstManager.getSessionId().slice(0, 8)}: count the files`,
				`#2 done L1 · ${secondManager.getSessionId().slice(0, 8)}: count the scripts`,
			]);

			release();
			await running;
		});

		it("stops the child session on request", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			const { calls } = stubChild({ text: "answer" });
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));

			await command("child-cancel").handler("", createCommandContext(manager, { notify }));

			expect(calls.abort).toHaveBeenCalledTimes(1);
			expect(notify).toHaveBeenCalledWith("Cancelled child #1.", "info");
		});

		it("warns when there is no child to stop", async () => {
			const notify = vi.fn();

			await command("child-cancel").handler("", createCommandContext({}, { notify }));

			expect(notify).toHaveBeenCalledWith("No child sessions to stop.", "warning");
		});

		it("writes the child transcript to a file", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			stubChild({ text: "answer", messages: [fauxAssistantMessage("the child looked around")] });
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));

			await command("child-log").handler("", createCommandContext(manager, { notify }));

			const message = notify.mock.calls[0][0] as string;
			const path = message.slice(message.lastIndexOf(" ") + 1);
			expect(readFileSync(path, "utf8")).toContain("the child looked around");
			rmSync(path);
		});

		it("writes the live transcript of a persisted child", async () => {
			const stub = stubChild({ text: "answer", messages: [fauxAssistantMessage("the child looked around")] });
			const parent = SessionManager.create(tempDir, tempDir);
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(parent));

			// The child keeps a session file of its own beside the parent's, and /child-log still reads its
			// live transcript from the session state.
			const childManager = stub.options[0]?.sessionManager;
			expect(childManager?.getSessionFile()).toBeDefined();
			const notify = vi.fn();
			await command("child-log").handler("", createCommandContext(parent, { notify }));

			const message = notify.mock.calls[0][0] as string;
			const path = message.slice(message.lastIndexOf(" ") + 1);
			expect(readFileSync(path, "utf8")).toContain("the child looked around");
			rmSync(path);
		});

		it("warns when there is no child transcript to read", async () => {
			const notify = vi.fn();

			await command("child-log").handler("", createCommandContext({}, { notify }));

			expect(notify).toHaveBeenCalledWith("No child sessions to read.", "warning");
		});

		it("reports when the child produced no text", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			stubChild({});
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));

			await command("child").handler("keep going", createCommandContext(manager, { notify }));

			expect(notify).toHaveBeenCalledWith("#1: produced no text.", "info");
		});

		it("continues rather than steers a child whose run failed", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			// The failure happens once: after it, the child answers again.
			const childOptions = { promptError: new Error("provider failed") as Error | undefined };
			const { calls } = stubChild(childOptions);
			await expect(
				tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager)),
			).rejects.toThrow("provider failed");
			childOptions.promptError = undefined;

			await command("child").handler("try again", createCommandContext(manager, { notify }));

			expect(calls.prompts).toEqual(["task", "try again"]);
			expect(calls.steered).toEqual([]);
		});

		it("dispatches /child through a real session", async () => {
			const { calls } = stubChild({ text: "the answer" });
			const harness = await createHarness({ extensionFactories: [delegateExtension] });
			harnesses.push(harness);
			harness.setResponses([
				fauxAssistantMessage(fauxToolCall("delegate", { task: "summarise" }), { stopReason: "toolUse" }),
				fauxAssistantMessage("done"),
			]);
			await harness.session.prompt("delegate the work");
			expect(calls.prompts).toEqual(["summarise"]);

			// Typed into the session, so this covers registration and dispatch, not just the handler.
			await harness.session.prompt("/child keep going");

			// The child's run is over by then, so the command continues it instead of steering it.
			expect(calls.prompts).toEqual(["summarise", "keep going"]);
			expect(calls.steered).toEqual([]);
		});

		it("keeps the activity view when the child's run fails", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const setWidget = vi.fn();
			stubChild({ promptError: new Error("provider failed") });

			await expect(
				tool.execute(
					"test",
					{ task: "task" },
					undefined,
					undefined,
					createContext(manager, { hasUI: true, setWidget }),
				),
			).rejects.toThrow("provider failed");

			expect(setWidget.mock.calls.some(([, lines]) => lines === undefined)).toBe(false);
		});
	});

	/** `/child-detail` develops the newest entry: the panel keeps one line of it, this shows the whole text. */
	describe("developed child view", () => {
		/** A run held open, so a command reaches a view that is still drawn. The run is awaited far enough for
		 * the child session to exist and its handle to be registered, which is what the commands look up. */
		async function openRun(
			events: unknown[],
			messages?: FakeChild["state"]["messages"],
		): Promise<{
			setWidget: Mock<WidgetSetter>;
			manager: object;
			notify: ReturnType<typeof vi.fn>;
			release: () => void;
			run: Promise<unknown>;
		}> {
			let release!: () => void;
			const blocking = new Promise<void>((resolve) => {
				release = resolve;
			});
			const setWidget = vi.fn<WidgetSetter>();
			const notify = vi.fn();
			const manager: object = SessionManager.inMemory(tempDir);
			stubChild({ text: "answer", promptWait: blocking, events, messages });
			const run = tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(manager, { hasUI: true, setWidget }),
			);
			await new Promise((resolve) => setImmediate(resolve));
			return { setWidget, manager, notify, release, run };
		}

		const thinkingLine = (index: number) => `line ${index}`;
		const longThinking = Array.from({ length: 20 }, (_, index) => thinkingLine(index)).join("\n");

		it("develops the newest child line over more lines than the panel keeps", async () => {
			const { setWidget, manager, notify, release, run } = await openRun([
				{ type: "message_update", assistantMessageEvent: { type: "thinking_delta", delta: longThinking } },
			]);

			await command("child-detail").handler("", createCommandContext(manager, { notify }));

			const lines = detailLines(setWidget);
			// Label, the count of what scrolled off, and the last DETAIL_LINES lines. Twenty lines wrapped at 80
			// columns stay twenty, so six are dropped and counted instead of hidden.
			expect(lines).toHaveLength(DETAIL_LINES + 2);
			expect(lines[0]).toBe("~ thinking (L1)");
			expect(lines[1]).toBe("... 6 earlier");
			expect(lines.at(-1)).toBe(thinkingLine(19));

			release();
			await run;
		});

		it("develops a finished tool call with its output", async () => {
			const { setWidget, manager, notify, release, run } = await openRun([
				{ type: "tool_execution_start", toolCallId: "inner", toolName: "read", args: { path: "src/a.ts" } },
				{
					type: "tool_execution_end",
					toolCallId: "inner",
					result: { content: [{ type: "text", text: "the whole file contents" }] },
					isError: false,
					durationMs: 120,
				},
			]);

			await command("child-detail").handler("", createCommandContext(manager, { notify }));

			const lines = detailLines(setWidget);
			expect(lines[0]).toBe("v read src/a.ts (L1) (0.1s)");
			expect(lines.at(-1)).toBe("the whole file contents");

			release();
			await run;
		});

		it("toggles back to the compact panel", async () => {
			const { setWidget, manager, notify, release, run } = await openRun([
				{ type: "message_update", assistantMessageEvent: { type: "thinking_delta", delta: longThinking } },
			]);

			await command("child-detail").handler("", createCommandContext(manager, { notify }));
			await command("child-detail").handler("", createCommandContext(manager, { notify }));

			expect(notify).toHaveBeenLastCalledWith("Back to the compact panel.", "info");
			const shown = setWidget.mock.calls.at(-1)?.[1];
			expect(shown).toContainEqual(`~ thinking ${thinkingLine(19)}`);

			release();
			await run;
		});

		it("warns when there is no child activity to develop", async () => {
			const notify = vi.fn();

			await command("child-detail").handler("", createCommandContext({}, { notify }));

			expect(notify).toHaveBeenCalledWith("No child activity to develop.", "warning");
		});

		it("has nothing to develop once the run ended", async () => {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			stubChild({
				text: "answer",
				events: [
					{ type: "message_update", assistantMessageEvent: { type: "thinking_delta", delta: longThinking } },
				],
			});
			await tool.execute(
				"test",
				{ task: "task" },
				undefined,
				undefined,
				createContext(manager, { hasUI: true, setWidget: vi.fn() }),
			);

			await command("child-detail").handler("", createCommandContext(manager, { notify }));

			expect(notify).toHaveBeenCalledWith("No child activity to develop.", "warning");
		});

		it("appends the newest entry's whole text to the transcript file", async () => {
			const { manager, notify, release, run } = await openRun(
				[{ type: "message_update", assistantMessageEvent: { type: "thinking_delta", delta: longThinking } }],
				[fauxAssistantMessage("the child looked around")],
			);
			await command("child-log").handler("", createCommandContext(manager, { notify }));

			const message = notify.mock.calls[0][0] as string;
			const path = message.slice(message.lastIndexOf(" ") + 1);
			const contents = readFileSync(path, "utf8");
			expect(contents).toContain("the child looked around");
			expect(contents).toContain("## Newest");
			expect(contents).toContain(thinkingLine(19));
			rmSync(path);

			release();
			await run;
		});
	});

	/** `/child-log` renders the child's transcript, one line per message. */
	describe("child transcript rendering", () => {
		async function logFile(messages: AgentMessage[]): Promise<string> {
			const manager = SessionManager.inMemory(tempDir);
			const notify = vi.fn();
			stubChild({ text: "answer", messages });
			await tool.execute("test", { task: "task" }, undefined, undefined, createContext(manager));
			await command("child-log").handler("", createCommandContext(manager, { notify }));

			const message = notify.mock.calls[0][0] as string;
			const path = message.slice(message.lastIndexOf(" ") + 1);
			const contents = readFileSync(path, "utf8");
			rmSync(path);
			return contents;
		}

		it("renders every message kind, including a failed assistant message", async () => {
			const contents = await logFile([
				{ role: "user", content: "list the files", timestamp: 1 },
				fauxAssistantMessage([fauxThinking("let me look at src"), fauxToolCall("bash", { command: "ls src" })], {
					stopReason: "toolUse",
				}),
				{
					role: "toolResult",
					toolCallId: "tool_1",
					toolName: "bash",
					content: [fauxText("a.ts")],
					isError: false,
					timestamp: 2,
				},
				fauxAssistantMessage("the answer", { errorMessage: "quota exceeded" }),
			]);

			expect(contents).toContain("user: list the files");
			expect(contents).toContain("assistant: ~ thinking let me look at src | > bash");
			expect(contents).toContain("v bash a.ts");
			expect(contents).toContain("assistant (error: quota exceeded): the answer");
		});

		it("marks a failed tool result", async () => {
			const contents = await logFile([
				{
					role: "toolResult",
					toolCallId: "tool_1",
					toolName: "bash",
					content: [fauxText("command not found")],
					isError: true,
					timestamp: 2,
				},
			]);

			expect(contents).toContain("x bash command not found");
		});

		it("flattens newlines and truncates a long message", async () => {
			const contents = await logFile([
				{ role: "user", content: `line one\nline two ${"x".repeat(200)}`, timestamp: 1 },
			]);

			expect(contents).toContain("line one line two");
			expect(contents).toContain("…");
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

		it("appends exactly one delegate entry per run and copies no child transcript", async () => {
			stubChild({ text: "the child's answer", messages: [fauxAssistantMessage("internal step")] });
			const harness = await createHarness({ extensionFactories: [delegateExtension] });
			harnesses.push(harness);
			harness.setResponses([
				fauxAssistantMessage(fauxToolCall("delegate", { task: "summarise" }), { stopReason: "toolUse" }),
				fauxAssistantMessage("done"),
			]);

			await harness.session.prompt("delegate the work");

			// One run, one pointer entry in the parent's transcript.
			const delegateEntries = harness.sessionManager
				.getEntries()
				.filter((entry) => entry.type === "custom" && entry.customType === "delegate");
			expect(delegateEntries).toHaveLength(1);

			// The child's own transcript stays in the child's session: only its final text reaches the parent.
			const texts = harness.session.messages.map(getMessageText);
			expect(texts).not.toContain("internal step");
			expect(texts).toContain("the child's answer");
		});
	});

	/** What a delegation costs the session above it while children run: how long the call takes, how fast it
	 * works through the child's event stream, and what the panel and the footer cost under a flood of events.
	 * The timings are printed and never asserted, because wall clock belongs to the machine running the tests;
	 * only the bounds, the caps and the redraw counts below are checked. */
	describe("performance metrics", () => {
		/** Entries one view keeps, mirroring MAX_ENTRIES in the example: past it the oldest entry is dropped. */
		const ENTRY_CAP = 200;

		/** Lines the panel may show, the header and the marker included, mirroring WIDGET_LINE_LIMIT in the example. */
		const PANEL_LINES = 10;

		/** One collected figure: a row of the table this block prints once it is done. */
		interface Metric {
			scenario: string;
			measure: string;
			value: number;
			unit: string;
		}

		const metrics: Metric[] = [];

		function record(scenario: string, measure: string, value: number, unit: string): void {
			metrics.push({ scenario, measure, value, unit });
		}

		/** Print the collected figures as one table, so a reader sees the numbers without reading assertions.
		 * The package runs vitest with `silent: "passed-only"`, so the table needs `--silent=false` to appear. */
		function printMetrics(): void {
			if (metrics.length === 0) return;
			const scenarios = Math.max(...metrics.map((metric) => metric.scenario.length));
			const measures = Math.max(...metrics.map((metric) => metric.measure.length));
			console.log("delegate extension overhead, measured while the fake children ran (timings printed only):");
			for (const metric of metrics) {
				const value = Number.isInteger(metric.value) ? String(metric.value) : metric.value.toFixed(2);
				console.log(
					`  ${metric.scenario.padEnd(scenarios)}  ${metric.measure.padEnd(measures)}  ${value}${metric.unit}`,
				);
			}
		}

		afterAll(printMetrics);

		/** What one child emits per tool call: the start that opens its line and the end that finishes it. */
		function callEvents(count: number): unknown[] {
			return Array.from({ length: count }, (_, index) => [
				{
					type: "tool_execution_start",
					toolCallId: `call-${index}`,
					toolName: "bash",
					args: { command: `cmd-${index}` },
				},
				{
					type: "tool_execution_end",
					toolCallId: `call-${index}`,
					toolName: "bash",
					isError: false,
					durationMs: 40,
				},
			]).flat();
		}

		it("times one delegation and the events it processes", async () => {
			const calls = 300;
			const events = callEvents(calls);
			const setWidget = vi.fn<WidgetSetter>();
			stubChild({ text: "the answer", events });

			const startedAt = performance.now();
			const result = await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);
			const elapsedMs = performance.now() - startedAt;

			expect(result.content[0]).toMatchObject({ type: "text", text: "the answer" });
			// Whatever the child emitted, no panel draw ever exceeds the lines the TUI keeps.
			for (const snapshot of widgetLines(setWidget)) expect(snapshot.length).toBeLessThanOrEqual(PANEL_LINES);
			expect(usageRecords).toHaveLength(1);

			record("1 child", "events processed", events.length, "");
			record("1 child", "wall time of tool.execute", elapsedMs, "ms");
			record("1 child", "cost per event", (elapsedMs * 1000) / events.length, "µs");
			record("1 child", "event throughput", Math.round((events.length * 1000) / elapsedMs), "/s");
		});

		it("times several children running at once", async () => {
			const concurrent = 4;
			const callsPerChild = 50;
			const children = Array.from({ length: concurrent }, (_, index) =>
				createFakeChild({ text: `answer ${index}`, events: callEvents(callsPerChild) }),
			);
			// The agent loop creates a child per tool call of one assistant message, in call order.
			let launched = 0;
			mocks.createAgentSession.mockImplementation(async () => ({ session: children[launched++].child }));

			const setStatus = vi.fn();
			const manager: object = SessionManager.inMemory(tempDir);
			const options = { hasUI: true, setWidget: () => {}, setStatus };
			const startedAt = performance.now();
			// The loop runs one message's tool calls with Promise.all, so these overlap the way real ones do.
			const results = await Promise.all(
				Array.from({ length: concurrent }, (_, index) =>
					tool.execute("test", { task: `task ${index}` }, undefined, undefined, createContext(manager, options)),
				),
			);
			const elapsedMs = performance.now() - startedAt;
			const eventCount = concurrent * callsPerChild * 2;

			for (const [index, result] of results.entries()) {
				expect(result.content[0]).toMatchObject({ type: "text", text: `answer ${index}` });
			}
			// Four children at once: each kept its own label on the footer and its own usage record, and none was
			// evicted at four live children, so every subscription stayed attached to its own child.
			expect(usageRecords).toHaveLength(concurrent);
			const labelled = new Set(setStatus.mock.calls.map((call) => call[0] as string));
			for (let index = 1; index <= concurrent; index += 1) expect(labelled.has(`delegate #${index}`)).toBe(true);
			for (const child of children) expect(child.calls.unsubscribed[0]).not.toHaveBeenCalled();

			record(`${concurrent} children`, "events processed", eventCount, "");
			record(`${concurrent} children`, "wall time of the batch", elapsedMs, "ms");
			record(`${concurrent} children`, "cost per event", (elapsedMs * 1000) / eventCount, "µs");
			record(`${concurrent} children`, "event throughput", Math.round((eventCount * 1000) / elapsedMs), "/s");
		});

		it("holds the panel bounds under a flood of events", async () => {
			const calls = 500;
			const events = callEvents(calls);
			const setWidget = vi.fn<WidgetSetter>();
			stubChild({ text: "the answer", events });

			const startedAt = performance.now();
			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget }),
			);
			const elapsedMs = performance.now() - startedAt;

			const snapshots = widgetLines(setWidget);
			for (const snapshot of snapshots) expect(snapshot.length).toBeLessThanOrEqual(PANEL_LINES);
			// Two redraws per call, the one when it starts and the one when it ends: nothing else draws, so the
			// flood costs one draw per event and no more.
			expect(snapshots).toHaveLength(events.length);

			const shown = snapshots.at(-1) ?? [];
			// The header names the child on top. The marker counts what the view holds past the visible lines, so
			// its count names the entry cap: with the cap the view holds ENTRY_CAP entries and drops ENTRY_CAP less
			// the eight activity lines that fit under the header and the marker. Without it the marker would count
			// the whole flood, and the panel would carry more lines than the TUI keeps.
			expect(shown).toHaveLength(PANEL_LINES);
			expect(shown[0]).toContain("#1");
			expect(shown[1]).toBe(`... ${ENTRY_CAP - (PANEL_LINES - 2)} earlier`);
			expect(shown.at(-1)).toContain(`cmd-${calls - 1}`);

			record(`${calls}-call flood`, "events processed", events.length, "");
			record(`${calls}-call flood`, "panel redraws", snapshots.length, "");
			record(`${calls}-call flood`, "entries kept", ENTRY_CAP, "");
			record(`${calls}-call flood`, "lines dropped", ENTRY_CAP - (PANEL_LINES - 2), "");
			record(`${calls}-call flood`, "wall time of tool.execute", elapsedMs, "ms");
		});

		it("redraws the tally once per message of a burst", async () => {
			const bursts = 12;
			const setStatus = vi.fn();
			stubChild({
				text: "the answer",
				events: Array.from({ length: bursts }, (_, index) => ({
					type: "message_end",
					message: messageWithUsage(100, 20 * (index + 1)),
				})),
			});

			const startedAt = performance.now();
			await tool.execute(
				"test",
				{ task: "count the files" },
				undefined,
				undefined,
				createContext(SessionManager.inMemory(tempDir), { hasUI: true, setWidget: () => {}, setStatus }),
			);
			const elapsedMs = performance.now() - startedAt;

			// One redraw per message that spent, plus the one the finished run draws so the total is on the footer
			// before the parent goes idle. The footer renders once per message, not once per token.
			const tallyDraws = setStatus.mock.calls.filter((call) => call[0] === "delegate-tally").length;
			expect(tallyDraws).toBe(bursts + 1);
			expect(lastTally(setStatus)).toBe("delegations 1 · ↑1.2k ↓1.6k");

			record(`${bursts}-message burst`, "messages with usage", bursts, "");
			record(`${bursts}-message burst`, "tally redraws", tallyDraws, "");
			record(`${bursts}-message burst`, "footer updates", setStatus.mock.calls.length, "");
			record(`${bursts}-message burst`, "wall time of tool.execute", elapsedMs, "ms");
		});
	});
});
