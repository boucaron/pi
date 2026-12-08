/**
 * The `context` tool as an extension. The CLI loads it as a built-in extension; SDK users add
 * `createContextExtension()` to their extension factories.
 *
 * `context` is registered inactive. Activate it with `--tools`, the `defaultTools` setting, or
 * `setActiveTools()`.
 */

import type { ExtensionAPI, ExtensionFactory } from "../../core/extensions/types.ts";
import { SETTINGS_DEFAULTS } from "../../core/settings-defaults.ts";
import { type ContextPruningRule, createContextToolDefinition } from "./tool.ts";

export interface ContextExtensionOptions {
	/** Overrides the `contextPruning` setting. */
	pruning?: Partial<ContextPruningRule>;
}

export function createContextExtension(options: ContextExtensionOptions = {}): ExtensionFactory {
	return (pi) => {
		pi.registerTool({
			...createContextToolDefinition({ api: pi, getPruning: () => resolvePruning(pi, options.pruning) }),
			defaultActive: false,
		});
	};
}

/** Resolve the `contextPruning` setting, with option overrides. Settings values are wire input, so numbers are checked. */
function resolvePruning(pi: ExtensionAPI, override: Partial<ContextPruningRule> | undefined): ContextPruningRule {
	const settings = pi.getSettings().contextPruning ?? {};
	return {
		enabled: override?.enabled ?? settings.enabled ?? SETTINGS_DEFAULTS.contextPruning.enabled,
		fraction: numberOr(override?.fraction ?? settings.fraction) ?? SETTINGS_DEFAULTS.contextPruning.fraction,
		tokens: numberOr(override?.tokens ?? settings.tokens),
	};
}

/** A setting number when it is a usable value, else undefined. */
function numberOr(value: number | undefined): number | undefined {
	return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : undefined;
}

export default createContextExtension();
