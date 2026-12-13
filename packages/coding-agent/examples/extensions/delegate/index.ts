/**
 * Delegate Tool - hand a task to an in-process child session
 *
 * The child is a headless session created with `createAgentSession()` inside the parent's own
 * Node process: no fork, no child OS process. It gets a fresh message history, so its context is
 * engineered (system prompt + task) instead of inherited, and only its final text returns to the
 * parent transcript.
 *
 * Recursion is bounded by the depth passed at each call: a session at MAX_DEPTH refuses instead of
 * spawning, so a chain stops after four generations.
 *
 * Run: pi -e examples/extensions/delegate/index.ts
 */

import {
	createAgentSession,
	DefaultResourceLoader,
	type ExtensionAPI,
	getAgentDir,
	ModelRuntime,
	SessionManager,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const MAX_DEPTH = 3;

/**
 * Each session's depth, keyed by its session manager. The parent records a child's depth before
 * `createAgentSession()`, so the child reads its own depth with no race, no environment variable,
 * and no model-facing parameter. Keyed by session manager because that object is unique per session
 * and already present in every tool call.
 */
const sessionDepth = new WeakMap<object, number>();

export default function (pi: ExtensionAPI) {
	pi.registerTool({
		name: "delegate",
		label: "Delegate",
		description: `Hand a task to a child session with its own context and return its final answer. A session at depth ${MAX_DEPTH} cannot delegate further.`,
		promptGuidelines: [
			"Use delegate for a self-contained task whose answer fits in a few paragraphs, so the parent transcript stays small.",
		],
		parameters: Type.Object({
			task: Type.String({ description: "What the child should do. One focused job." }),
			expectation: Type.Optional(
				Type.String({ description: "What the caller wants back: shape, length, or fields." }),
			),
		}),

		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const myDepth = sessionDepth.get(ctx.sessionManager) ?? 0;
			if (myDepth >= MAX_DEPTH) {
				return {
					content: [
						{ type: "text", text: `Depth limit reached (${MAX_DEPTH}); this session cannot delegate further.` },
					],
					details: { depth: myDepth, refused: true },
					isError: true,
				};
			}

			const childDepth = myDepth + 1;
			const childManager = SessionManager.inMemory(ctx.cwd);
			sessionDepth.set(childManager, childDepth);

			// One loader shape at every depth: the child keeps extensions, the delegate tool, and
			// compaction exactly as the parent has them, so every level behaves the same.
			const resourceLoader = new DefaultResourceLoader({ cwd: ctx.cwd, agentDir: getAgentDir() });

			// A child session builds its own model runtime, which only knows the built-in providers:
			// providers registered by extensions live in the parent's runtime. Copy those registrations
			// across, or a child on an extension-provided provider (a custom or llama.cpp model) fails
			// with "No API key found". Credentials come from the agent dir's auth.json, so the copied
			// provider ids resolve to the same keys the parent uses.
			const childRuntime = await ModelRuntime.create({});
			for (const providerId of ctx.modelRegistry.getRegisteredProviderIds()) {
				const provider = ctx.modelRegistry.getRegisteredNativeProvider(providerId);
				if (provider) {
					childRuntime.registerNativeProvider(provider);
					continue;
				}
				const config = ctx.modelRegistry.getRegisteredProviderConfig(providerId);
				if (config) childRuntime.registerProvider(providerId, config);
			}

			const { session: child } = await createAgentSession({
				sessionManager: childManager,
				resourceLoader,
				modelRuntime: childRuntime,
				cwd: ctx.cwd,
				// Passed explicitly so the child does not silently fall back to the parent's defaults.
				model: ctx.model,
				thinkingLevel: ctx.thinkingLevel,
				// The context tool is a builtin extension registered inactive; this activates it.
				tools: ["+context"],
			});

			let partial = "";
			const unsubscribe = child.subscribe((event) => {
				if (event.type === "message_update" && event.assistantMessageEvent.type === "text_delta") {
					partial += event.assistantMessageEvent.delta;
					onUpdate?.({ content: [{ type: "text", text: partial }], details: { depth: childDepth, done: false } });
				}
			});

			// Abort is cooperative: the child shares this process, so cancelling asks it to stop
			// rather than killing anything.
			const onAbort = () => void child.abort();
			if (signal) {
				if (signal.aborted) onAbort();
				else signal.addEventListener("abort", onAbort, { once: true });
			}

			// The child sees only its system prompt plus this instruction, so the return contract the
			// caller depends on has to travel with the task.
			const instruction = params.expectation
				? `${params.task}\n\nReturn format the caller expects:\n${params.expectation}`
				: params.task;

			try {
				await child.prompt(instruction);
			} finally {
				unsubscribe();
				signal?.removeEventListener("abort", onAbort);
			}

			// The child session is left alive on purpose: nothing is written to disk (in-memory
			// manager), but the run can still be inspected or stopped afterwards.
			const text = child.getLastAssistantText();

			// A failed run has no usable final text, and the reason matters: an aborted child is the
			// user's doing, an errored one is the provider's.
			let stopReason: string | undefined;
			const messages = child.state.messages;
			for (let i = messages.length - 1; i >= 0; i--) {
				const message = messages[i];
				if (message.role !== "assistant") continue;
				stopReason = message.stopReason;
				break;
			}

			if (stopReason === "error") {
				return {
					content: [{ type: "text", text: text ?? partial }],
					details: { depth: childDepth, stopReason, partial: true },
					isError: true,
				};
			}

			return {
				content: [{ type: "text", text: text ?? "" }],
				details: { depth: childDepth, aborted: signal?.aborted === true },
			};
		},
	});
}
