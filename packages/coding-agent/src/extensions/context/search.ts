/** Literal, case-insensitive search over the entry text of the model-visible items of the active branch. */

import { type ContextBranchView, type ContextItem, entryText } from "./items.ts";

/** Most matched items one search returns, so one call cannot flood the context. */
export const MAX_SEARCH_MATCHES = 10;

/** Characters of the entry text shown around a match. The window enters the parent's context. */
const CONTEXT_BEFORE = 120;
const CONTEXT_AFTER = 240;

/** One matched item and a window of its text around the first match. */
export interface SearchHit {
	item: ContextItem;
	/** Collapsed text around the match, with the match marked `>>...<<`. */
	snippet: string;
}

export interface SearchOutcome {
	hits: SearchHit[];
	/** How many items matched, including the ones the cap cut off. */
	matches: number;
}

/** Search the branch items by their own text, so omitted material is reachable. Tool-call arguments are not searched. */
export function searchItems(view: ContextBranchView, query: string): SearchOutcome {
	const lowerQuery = query.toLowerCase();
	const hits: SearchHit[] = [];
	let matches = 0;
	for (const item of view.items) {
		const entry = view.entryById.get(item.id);
		if (entry === undefined) continue;
		const collapsed = collapse(entryText(entry));
		const start = collapsed.toLowerCase().indexOf(lowerQuery);
		if (start === -1) continue;
		matches++;
		if (hits.length < MAX_SEARCH_MATCHES)
			hits.push({ item, snippet: snippetOf(collapsed, start, lowerQuery.length) });
	}
	return { hits, matches };
}

/** Preview text is collapsed to one line; search collapses the same way, so what matched is what shows. */
function collapse(text: string): string {
	return text.replace(/\s+/g, " ").trim();
}

function snippetOf(collapsed: string, start: number, length: number): string {
	const from = Math.max(0, start - CONTEXT_BEFORE);
	const to = Math.min(collapsed.length, start + length + CONTEXT_AFTER);
	const prefix = from > 0 ? "…" : "";
	const suffix = to < collapsed.length ? "…" : "";
	return `${prefix}${collapsed.slice(from, start)}>>${collapsed.slice(start, start + length)}<<${collapsed.slice(start + length, to)}${suffix}`;
}
