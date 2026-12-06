/**
 * The `context` tool as an extension. The CLI loads it as a built-in extension; SDK users add
 * `createContextExtension()` to their extension factories.
 *
 * `context` is registered inactive. Activate it with `--tools`, the `defaultTools` setting, or
 * `setActiveTools()`.
 */

import type { ExtensionFactory } from "../../core/extensions/types.ts";
import { createContextToolDefinition } from "./tool.ts";

export function createContextExtension(): ExtensionFactory {
	return (pi) => {
		pi.registerTool({ ...createContextToolDefinition({ api: pi }), defaultActive: false });
	};
}

export default createContextExtension();
