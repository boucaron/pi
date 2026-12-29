# PSI changelog

What this fork changes on top of upstream pi. Upstream keeps its own `packages/*/CHANGELOG.md`; those files stay byte-identical to `origin/main`, and nothing in this repo edits them.

Why they are left alone: `packages/coding-agent/CHANGELOG.md` took 482 upstream commits in 90 days, and `packages/chord/CHANGELOG.md` 321. Any entry added to those files conflicts on every pull, for no benefit — a fork tracks what it changed, not upstream's release history.

Every entry names the package it belongs to, and links are written from this file's location, so `packages/coding-agent/docs/cli.md` rather than `docs/cli.md`.

Same subsections as upstream: `### Breaking Changes` (API changes requiring migration), `### Added`, `### Changed`, `### Fixed`, `### Removed`, under `## [Unreleased]`. Record the change on the branch that carries it: this file is not upstream's, so there is no `main` restriction. Released version sections are immutable.

## [Unreleased]

### Breaking Changes

- coding-agent: `ExtensionActions` gains a required `appendContextEdit` member. Implementations of that interface (tests and custom harnesses that build one) must provide it
- coding-agent: `ContextUsage` gains a required `compactionThreshold` member (the token count at which compaction triggers, or `null`). Producers of that object, including tests that fake `getContextUsage()`, must provide it
- coding-agent: `context_edit` entries carry a `kind` (`"omit"`, `"replace"`, `"restore"`) instead of a `replacement` that is `null` for an omission. Sessions written by pi 0.87.0 to 1.8.0 migrate on load (session version 4). Code reading those entries, including exhaustive switches on `SessionEntry`, must handle the three shapes, and `SessionManager.appendContextEdit()` takes a `ContextEditInput`

### Added

- coding-agent: the built-in `context` tool, off by default: the model lists the items of its own context — bounded by a `size` the call names and capped at 32 items, paged with `offset`, narrowed to one kind with `kind`, and listing every context item, including compaction summaries, system messages, bash executions, and branch summaries as read-only, with omitted items hidden unless asked for — alongside one line giving what the whole context costs against the model's window, omits finished attempts and dead ends (at most 128 targets per call, 32 for a restore), replaces the content of large outputs, restores items it omitted, and searches the text of every listed item — read-only and omitted ones included — reading what the tools were asked to do as well as what they printed, so tool-call arguments and thinking are searchable while the `list` preview stays content-only; hits page with `size` (capped at 10) and `offset` with a line saying where the window sits among them, `kind` and `state` narrow which items may match before any matching and are named when they leave nothing, and each hit reports how many times that item's text carries the query without overlap; whitespace is collapsed in the item text and the query alike, so a query spanning a line break matches; the query itself is capped at 2000 characters after collapsing, so whitespace around it neither trips nor dodges the bound (`Query is 2400 characters; the limit is 2000`). Omitting an assistant message also omits its tool results. The edits are append-only `context_edit` entries, so the session, exports, and the UI timeline keep every original entry ([packages/coding-agent/docs/psi-context.md](packages/coding-agent/docs/psi-context.md))
- coding-agent: the `contextPruning` setting: the `context` tool's `list` output gains a prune nudge once the context passes a fraction of the compaction threshold (`0.75` by default) or a fixed token budget, tunable with `contextPruning.enabled`, `contextPruning.fraction`, and `contextPruning.tokens` ([packages/coding-agent/docs/psi-context.md](packages/coding-agent/docs/psi-context.md))

### Changed

- coding-agent: `context` search no longer matches the request that is running now: the attempt issuing the call is excluded from the candidates before any matching, so a query echoed in its own thinking or tool arguments is never reported as a hit ([packages/coding-agent/docs/psi-context.md](packages/coding-agent/docs/psi-context.md))
- coding-agent: `pi.appendContextEdit(targetId, edit)`, which omits (`{ kind: "omit" }`), replaces (`{ kind: "replace", content }`), or restores (`{ kind: "restore" }`) one earlier model-visible entry on the active branch and returns the edit's entry id ([packages/coding-agent/docs/psi-context.md](packages/coding-agent/docs/psi-context.md))
- coding-agent: the delegate example addresses concurrent children individually: each child gets a label (`#1`, `#2`, …) at launch that its footer label, panel and transcript record carry; `/child`, `/child-cancel`, `/child-detail` and `/child-log` take an optional `[#id]` that may be left out with a single live child, `/children` lists every live child with its state, depth and task, and past eight live children the oldest finished one is dropped ([packages/coding-agent/examples/extensions/delegate/README.md](packages/coding-agent/examples/extensions/delegate/README.md))