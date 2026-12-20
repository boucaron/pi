# Context tool (PSI)

Fork-only documentation: the built-in `context` tool, the `contextPruning` setting, `pi.appendContextEdit()`, and the session-format changes they carry.

Upstream's `cli.md`, `settings.md`, `extensions.md` and `session-format.md` describe upstream. This fork does not add to them, so pulls never conflict on documentation. The only upstream doc lines this fork edits are the ones its API changes make factually wrong, and those are named below.

## Enable

Built-in extensions add three tools, and `context` is the third. It is off by default like the others: enable it with `"defaultTools": ["+context"]` or `--tools`.

| Built-in extension | Purpose |
|---|---|
| `codemode` | Run JavaScript that calls the other tools, for example in parallel with `Promise.allSettled`; only the script's output reaches the model |
| `tool_search` | Search tools that are not declared to the model (`codemode` and `deferred` exposure, such as MCP tools) and declare the matches for the next call |
| `context` | Report or edit the size and items of the context the model sees: list them, omit items it no longer needs, replace one item's content with a shorter version, or restore omitted items |

## Actions

`context` edits the items the model sees: `size` prints only the one line giving the tokens the whole context costs against the model's window, `list` takes a required `size` — the most items it prints, capped at 32 — plus optional `offset` to page past the items already listed and optional `kind` to print only one kind; it lists every context item, including compaction summaries, system messages, bash executions, and branch summaries, with their entry ids and that same line, marks the items no edit may change read-only, and hides omitted items (which cost no context) unless `includeOmitted` is true, `omit` drops items from later requests (at most 128 targets per call), `replace` gives one item shorter content, `restore` brings omitted items back (at most 32 targets per call), and `search` looks for a query (literal, case-insensitive) in the text of every item on the active branch — omitted and read-only ones included. What search reads is wider than what the model was shown: an assistant entry contributes its text, its thinking, and the arguments of every tool call it made, so a path only ever passed to `read` or a decision only written in thinking is findable; the `list` preview still shows content text and tool names only, and nothing else. Search does not look at the request that is running now: the attempt issuing the call is excluded before any matching, so a query echoed in its own thinking or arguments never comes back as a hit. Search takes an optional `size` (most hits it prints, capped at 10) and an optional `offset` (hits to skip), so every match on the branch is reachable however many come before it, and reports where its window sits: from the first hit, `Showing the first 5 of 16 matching items.`; past it, `Showing hits 11-20 of 43 matching items.`, plus how many remain when the window stops short of the end. Optional `kind` and optional `state` (`projected`, `omitted`, `replaced`) narrow which items may match, both applied before any matching, so the counts and occurrences name the filtered set; omitted items stay in by default, since recovering what was dropped is what search is for, and a search whose filters leave nothing says which filter emptied it (`No matches for "x" among items of kind user.`). Each hit is one line with the item's id, how many times its text carries the query without overlap, its edit state or `read-only`, and a short window around the first match with the match itself marked `>>` and `<<` (a query inside `aaa` counts as one occurrence of `aa`, since occurrences never overlap). Whitespace is collapsed in both the item text and the query, so a query spanning a line break still matches. The collapsed query is capped at 2000 characters: whitespace around it does not count toward the bound, and a longer one fails with `Query is 2400 characters; the limit is 2000`. A hit on a read-only item cannot be omitted or replaced. Search matches the entry's own text, so after `replace` it still finds the original content rather than the replacement, as the `list` preview does. Omitting an assistant message also omits its tool results, so a request stays valid; restoring one brings the attempt back. Restoring adds tokens back and cannot recover anything a compaction summarized away. The edits are append-only `context_edit` entries: the session keeps every original entry and the UI timeline is unchanged.

## Prune nudge

When the context grows large, the `list` output gains a prune nudge.

| Setting | Type | Default | Description |
|---|---|---|---|
| `contextPruning.enabled` | boolean | `true` | Append a prune nudge to the `context` tool's `list` output when the context grows large. |
| `contextPruning.fraction` | number | `0.75` | Fraction of the compaction threshold that fires the nudge. No effect when compaction is disabled or the reserved tail leaves no room. |
| `contextPruning.tokens` | number | None | Fixed token budget that fires the nudge instead of the fraction, and also fires when compaction is disabled. |

By default the nudge appears once tokens reach 75% of the compaction threshold.

## pi.appendContextEdit(targetId, edit)

Change what the model sees of one earlier entry on the active branch, append-only. `{ kind: "omit" }` drops the entry from later requests; `{ kind: "replace", content }` replaces only its content; `{ kind: "restore" }` brings an omitted entry back. Raw history, usage, exports, and the UI timeline keep the original entry. Returns the edit's entry id. Throws when the target is unknown, off-branch, or does not contribute editable content.

```typescript
// Drop a failed tool result and the assistant message that asked for it
pi.appendContextEdit(assistantEntryId, { kind: "omit" });
// Keep the entry, but show shorter content
pi.appendContextEdit(resultEntryId, { kind: "replace", content: "failed: not found" });
// Put an omitted entry back when you need its content again
pi.appendContextEdit(resultEntryId, { kind: "restore" });
```

Omit an assistant message together with its tool results, or the next request carries results whose calls are gone. The built-in `context` tool does this for the model itself.

## Session format: version 4

`context_edit` entries carry a `kind` (`omit`, `replace`, `restore`) instead of a `replacement` that is `null` for an omission. Sessions written by earlier versions migrate on load, and `CURRENT_SESSION_VERSION` is `4`.

```json
{"type":"context_edit","id":"g6h7i8j9","parentId":"f6g7h8i9","timestamp":"2024-12-03T14:11:00.000Z","targetId":"c3d4e5f6","kind":"omit"}
```

`kind: "omit"` drops the target from model context. `kind: "replace"` replaces only the target message content and keeps the replacement under `replacement`. `kind: "restore"` puts an omitted target's original content back, so the projection returns that entry's own messages again. If several edits target the same entry, the latest edit on the active branch wins. Edits are branch-relative: navigating to a point before the edit reveals the target's original contribution again.

`buildSessionProjection()` applies the latest `context_edit` per selected target and is what every provider request sends.