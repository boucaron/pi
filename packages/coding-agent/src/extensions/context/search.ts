/** Literal, case-insensitive search over the text of every item of the model-visible branch, editable ones and read-only ones alike. */

import {
	type ContextBranchView,
	type ContextItem,
	type ContextItemKind,
	type ContextItemState,
	searchText,
} from "./items.ts";

/** Most matched items one search returns, so one call cannot flood the context. */
export const MAX_SEARCH_MATCHES = 10;

/** Characters of the entry text shown around a match. The window enters the parent's context. */
const CONTEXT_BEFORE = 120;
const CONTEXT_AFTER = 240;

/** What one search call asks for: a window of hit lines, and which items may match at all. */
export interface SearchRequest {
	/** Most hit lines the call names, before the cap. */
	size: number;
	/** Hits to skip before the window, oldest first. */
	offset: number;
	/** Only items of this kind, every kind when undefined. */
	kind: ContextItemKind | undefined;
	/** Only items in this edit state, every state when undefined. */
	state: ContextItemState | undefined;
}

/** One matched item, how often its text carries the query, and a window of that text around the first match. */
export interface SearchHit {
	item: ContextItem;
	/** Non-overlapping occurrences of the query in this item's text, so a string repeated 20 times is not read as one match. */
	occurrences: number;
	/** Collapsed text around the first match, with the match marked `>>...<<`. */
	snippet: string;
}

export interface SearchOutcome {
	hits: SearchHit[];
	/** How many items matched the query and the filters, including the ones outside the window. */
	matchedItems: number;
}

/** Collapse a query the way item text is collapsed, so a newline or a double space still matches and the reported query reads as one line. */
export function normalizeQuery(query: string): string {
	return collapse(query);
}

/**
 * Search every listed item of the branch by its searchable text, so read-only and omitted material is
 * reachable too. `kind` and `state` narrow the items before any matching, so the reported counts name the
 * filtered set. `query` must already be normalized — `normalizeQuery()` output, collapsed to one line and never
 * empty; the tool checks that on the wire input before calling, so no check repeats here.
 */
export function searchItems(view: ContextBranchView, query: string, request: SearchRequest): SearchOutcome {
	const lowerQuery = query.toLowerCase();
	const limit = Math.min(request.size, MAX_SEARCH_MATCHES);
	const hits: SearchHit[] = [];
	let matchedItems = 0;
	for (const item of view.items) {
		if (!passesFilters(item, request)) continue;
		const entry = view.listEntryById.get(item.id);
		if (entry === undefined) continue;
		const collapsed = collapse(searchText(entry));
		const lowerText = collapsed.toLowerCase();
		const start = lowerText.indexOf(lowerQuery);
		if (start === -1) continue;
		matchedItems++;
		// Only a hit inside the window pays for occurrences and a snippet; the rest are counted, never shown.
		if (matchedItems <= request.offset || hits.length >= limit) continue;
		const span = matchSpan(collapsed, start, lowerQuery.length);
		hits.push({
			item,
			// Counted on the lowered text with the lowered query, so an uppercase query still counts every repeat.
			occurrences: countOccurrences(lowerText, lowerQuery, start + query.length),
			snippet: snippetOf(collapsed, span.start, span.end),
		});
	}
	return { hits, matchedItems };
}

/** Whether the filters keep this item: both decide before matching, so what a search counts is what it can show. */
function passesFilters(item: ContextItem, request: SearchRequest): boolean {
	if (request.kind !== undefined && item.kind !== request.kind) return false;
	return request.state === undefined || item.state === request.state;
}

/**
 * Non-overlapping occurrences of the query in one item's text. Counting starts where the first match ends, on
 * the lowered text already in hand, so a string repeated 20 times is not read as one match and nothing is scanned twice.
 */
function countOccurrences(lowerText: string, query: string, from: number): number {
	let occurrences = 1;
	for (let at = lowerText.indexOf(query, from); at !== -1; at = lowerText.indexOf(query, at + query.length)) {
		occurrences++;
	}
	return occurrences;
}

/** Preview text is collapsed to one line; search collapses the same way, so what matched is what shows. */
function collapse(text: string): string {
	return text.replace(/\s+/g, " ").trim();
}

/** The span a lowered match covers in the original-cased text: lowercasing can turn one character into several code units (`İ` becomes `i` plus a combining dot), so an index on the lowered text drifts from the original. */
function matchSpan(collapsed: string, lowerStart: number, length: number): { start: number; end: number } {
	let lowered = 0;
	let at = 0;
	let start = -1;
	// Every character lowers to at least one code unit and the match exists in the lowered text, so the walk ends within the item.
	while (lowered < lowerStart + length) {
		const step = collapsed[at].toLowerCase().length;
		if (start === -1 && lowered + step > lowerStart) start = at;
		lowered += step;
		at++;
	}
	return { start, end: at };
}

function snippetOf(collapsed: string, start: number, end: number): string {
	const from = Math.max(0, start - CONTEXT_BEFORE);
	const to = Math.min(collapsed.length, end + CONTEXT_AFTER);
	const prefix = from > 0 ? "…" : "";
	const suffix = to < collapsed.length ? "…" : "";
	return `${prefix}${collapsed.slice(from, start)}>>${collapsed.slice(start, end)}<<${collapsed.slice(end, to)}${suffix}`;
}
