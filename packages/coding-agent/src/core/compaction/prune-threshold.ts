// Fork-owned: the compaction threshold as a number a prune rule can aim at.
import { type CompactionSettings, compactionThreshold } from "./compaction.ts";

/** The compaction threshold a prune rule aims at, or null when there is no distance to it. */
export function pruneThreshold(contextWindow: number, settings: CompactionSettings): number | null {
	// A threshold of zero or less means compaction fires on any content, so there is no distance to aim at.
	const threshold = compactionThreshold(contextWindow, settings);
	return settings.enabled && threshold > 0 ? threshold : null;
}
