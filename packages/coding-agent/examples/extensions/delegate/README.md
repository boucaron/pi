# Delegate Example

Hand a task to a child session that runs inside the parent's own process — no fork, no child OS
process — and return the child's final text to the parent transcript.

Work done in the parent stays in the parent's window and is re-sent on every following turn, so a long
task inflates the window and the original goal loses its share of it. Delegating moves that work into a
child whose transcript stays out of the parent's window: the answer comes back to the parent, the tool calls
and intermediate steps do not, and the child gets one focused instruction instead of the parent's
unfinished business.

## What it shows

- **In-process child session**: `SessionManager.create()` + `createAgentSession()` builds a headless
  session with a fresh message history, in the same Node process as the parent. The child's session is a
  file of its own beside the parent's file — its directory is `dirname` of the parent's path, which is
  where a `--session-dir` or default-directory parent keeps sessions and stays correct even when the
  parent was opened from an arbitrary path with `--session` — and its header points back at the parent's
  file, so either side leads to the other. A parent started with `--no-session` keeps no file, so its
  children stay in memory.
- **The delegation is recorded in the parent's transcript**: one custom entry per call names the child —
  its label and session id, the depth it ran at, whether the run was aborted, and the child's stop reason (`stop`/
  `toolUse` completed, `aborted` cancelled, `error` failed); a refusal names no child because none was
  created. The session file is named whenever the child has one: pi writes a session file only once the
  child has a conversation message, so a run aborted or failed before its first message leaves no file
  behind and the entry omits that field instead of naming a path that does not exist. The child's tokens
  also go into the parent's session as a `subagent` usage record (`pi.appendUsage()`), so pi's own totals
  count them; the record carries only what that one run spent — including any nested delegation below it,
  which arrives as the child's own `subagent` record — tokens only, because the example has no prices, and
  it is skipped entirely when the tool context names no model: there would be nothing to name the spend
  with. The record renders itself in the transcript (`pi.registerEntryRenderer()`): one line names the
  child, the first eight characters of its session id, the depth it ran at and how the run ended
  (completed, aborted, failed, or the stop reason as it is), and a second line gives the session file —
  its name collapsed, the full path expanded; a refusal instead names the depth guard that fired and that
  no child was created.
- **Engineered context per child**: the child starts from its system prompt plus the pushed
  instruction, so it does not inherit the parent's accumulated transcript. Only its final answer comes
  back.
- **The caller states the return contract**: `task` is the work and `expectation` (optional) is the
  shape, length, or fields the caller wants back. The child never sees the parent transcript, so both
  travel in the instruction the tool composes.
- **Depth passed at the call**: a module `WeakMap` keyed by session manager records each session's
  depth before `createAgentSession()`. The child reads its own depth in its tool call, so a chain is
  bounded without any model-facing parameter. `MAX_DEPTH = 3`: the fourth generation refuses with an
  `isError` result instead of spawning.
- **Uniform children**: every level uses the same loader shape and gets compaction, so a child behaves
  like the parent rather than like a specially configured last level. Recursion stops at the depth guard.
- **Interaction with the child**: each child gets a label at launch (`#1`, `#2`, …) that its footer
  label, panel and transcript record carry, so concurrent children are addressed individually:
  `/child [#id] <message>` steers a running child or continues a finished one, `/child-cancel [#id]`
  stops one, `/children` lists every live child with its state, depth, session id prefix and task, and
  `/child-detail` / `/child-log` read one. With a single live child the id may be left out; past eight live
  children the oldest finished one is dropped.
- **Live output in the parent**: the child's text deltas are bridged into the tool call via
  `onUpdate`, so progress appears inside the parent's tool card.
- **Live activity in the TUI, not in the transcript**: while the child runs, a widget above the editor
  shows what it is doing, in order — `~ thinking …` for its thinking, `. bash find src …` while a tool
  runs, then its output tail, `v … (1.5s)` on success or `x …` on failure, and `> reply …` for the text
  it is writing. The panel's first line names the child — `#1 · count the files (L1)` — so panels of
  concurrent children tell apart, and a second round adds a `turn 2` line below it. The panel shows at most
  10 lines with the newest at the bottom: the header and the `... N earlier` marker are reserved, so eight
  activity lines fit, and the marker counts what scrolled off once older lines do; activity beyond 200
  entries is dropped, so a long child cannot grow memory without limit. None of this enters the parent
  session — the widget is display state and is cleared when the child finishes.
  With `hasUI: false` (print mode) the widget is skipped entirely.
- **Developing one line**: the panel keeps one line per entry, which is too little to tell a slow step from
  a stuck one. `/child-detail` develops the newest entry over up to 14 lines — the tail is what matters, so
  earlier lines are dropped and counted instead of scrolled past — and draws it as a component rather than a
  string array, which is what lets it outgrow the 10 lines the TUI keeps for a widget. Press it again for the
  compact panel back. It reaches the view while the child runs; once the run ends the panel is cleared and
  there is nothing left to develop.
- **Nested activity, relayed up**: a grandchild has no screen of its own either, so each level reports what
  it sees to the level above through a registry keyed by session manager, and the parent draws it one level
  deeper: `  ↳ ~ thinking …`, `  ↳ v read src/a.ts`, `  ↳ > reply …`. The middle session stays out of the
  parent's context and out of the transcript; only the top level's widget shows it, cleared with the run.
- **Footer label**: a status line under the footer stats reads
  `delegate #N <session id prefix>: <task> (L1)` while the child runs — the first eight characters of the
  child's session id tie the line to its session file — so the depth is visible before the depth guard ever
  fires. The parent draws every level, including nested ones: the child is headless and its own extension
  has no UI to draw with, so the parent watches
  the child's `delegate` call in the event stream it subscribes to and labels it one deeper. It is cleared
  when the run finishes; a failed run keeps it, next to the error.
- **Delegation tally**: a second footer status reads `delegations 2 · ↑2.4k ↓680` and stays there
  after the run, because the footer only clears statuses on an extension reload or a session switch. It
  adds up every delegation at every depth: each child records the parent's tally for its own session, so a
  grandchild's tokens land in the same total. It moves while the child runs, once per assistant message.
  The arrows and the abbreviations read like the footer's own (`↑` prompt tokens, `↓` completion tokens), so
  the tally sits beside the stats line above it without importing anything the footer keeps private: the
  example carries its own eight-line abbreviation and its own reader for the usage a message or entry names,
  so it runs on a stock pi. Plus the cached prompt tokens once a
  provider reports them (`· 12k cache`); no cost. A caching provider serves most of the child's prompt from
  cache and keeps it out of `↑`, so without the cache figure a delegation reads far smaller than it is. The
  tally is display state for one session, never written to the transcript, and it is lost on restart.
  It counts what pi's own footer counts: streamed assistant messages, tool-result messages that carry usage,
  compactions and branch summaries inside the child, and usage an extension in the child recorded with
  `appendUsage()` — except a delegation's own `subagent` record, which repeats spend the child's messages
  already counted. What it does not count is the parent's own tokens. A child kept alive after its run is
  still counted: the subscription outlives the delegation, so a child continued with `/child` adds only what
  that turn spends, and the subscription ends when the parent session ends or eviction drops the child
  past the bound of eight live children.
  A level is only counted if
  that child could delegate at all: the child discovers extensions from the agent dir and the project, not
  from the `-e` paths the CLI was started with, so `pi install` is what gives a child the delegate tool.
- **Cooperative cancel**: the tool's `signal` is wired to `child.abort()`. Nothing is killed — the
  child shares the parent's event loop, so cancel asks it to stop.

## How to run

```bash
pi -e examples/extensions/delegate/index.ts
```

Then ask the parent to delegate something self-contained, for example:

```
Use delegate to list the files in this directory, expecting two sentences with no preamble.
```

The second half becomes the `expectation` parameter, which the tool appends to the child's
instruction under "Return format the caller expects:". Omit it and the child receives the bare task.

### Reaching the child afterwards

```text
/children
/child use rg instead of find
/child-detail
/child-cancel
/child-log
```

Each live child is kept until the parent session ends or eviction drops it past eight. With a single live
child these commands take no id; with several they take one — `/child 2 ...` or `/child-cancel #2` — and
an unknown or missing id lists the live ones instead of guessing.
`/child` while the child runs calls `steer()` — the message joins the run in flight instead of starting
a new turn; once the run is over it calls `prompt()` and the child keeps its own context. Extension
commands run immediately even while the parent streams, so the steering is usable mid-run.

`/child-log` writes the child's transcript (user, assistant, thinking, tool calls and results, one line
each) to a file in the temp directory and reports the path. While a view is live it appends the newest
entry's whole text under "## Newest": the part that does not fit a line, for reading after the run.

### The depth limit

To exercise it, the child must have the tool too, which a `-e` example does not give it: extension
discovery reads `cwd/.pi/extensions` and the agent directory, not the `-e` argument. Install the example
first (`cp -r examples/extensions/delegate .pi/extensions/`) and ask the child to delegate again: each
generation passes the task down until depth 3 answers `Depth limit reached (3)`.

Without that install the guard is never reached by prompting — it is covered only by the tests.

## Notes and limits

- **Compaction is on at every level; built-in extensions are not.** Compaction is core session behaviour
  (gated only by the `compaction.enabled` setting), so it applies to the child too. Built-in extensions
  come from `extensionFactories`, which only the CLI supplies, so a child sees the extensions it discovers
  — installed packages and project extensions — and not the parent's built-ins. The child's tool set
  therefore follows what the running pi discovers, not the parent's loadout. A builtin such as `context`,
  which only some pi builds ship, is absent from the child even when the parent has it.
- **The child gets its own model runtime, with the parent's provider registrations copied in.** A child
  session builds a fresh runtime that only knows the builtin providers, so a model on an
  extension-registered provider (a custom provider, or `llama.cpp`) would fail with "No API key found".
  The tool copies the parent's registered providers into the child's runtime; credentials still come from
  the agent dir's `auth.json`, so the same keys apply.
- **Two delegations can share a turn.** The agent loop runs the tool calls of one assistant message
  concurrently, so two `delegate` calls overlap. Each keeps its own session, its own label, its own panel
  and footer status, and its own usage record; `/child`, `/child-cancel` and friends reach any of them by
  label. Past eight live children the oldest finished one is dropped, so a long session does not keep
  every child alive forever.
- **Same cwd as the parent.** A child in another project would load that project's context files and
  extensions with the parent's privileges, which is why the PoC keeps one directory.
- **The returned text is not capped.** A long answer re-inflates the parent window; pruning it is the
  model's job in the parent session, not something this example does automatically. `expectation`
  steers what comes back, not how much of it: a child asked for two sentences can write ten.
- **Parent token totals are not affected.** What the child spends reaches the parent's own session usage
  and the footer tally, but not the parent's transcript, so the parent's context window is untouched.
- **The child session stays alive.** Its transcript is a file of its own whenever the parent's is, so the
  run can still be inspected or stopped afterwards, and the child can be opened later with
  `pi --session <child file>`.

## Comparison with the `subagent` example

`subagent/` spawns a separate `pi` process and parses its JSONL output: real OS isolation, hard kill
on cancel, and no depth guard. This example drops the fork and the isolation in exchange for visibility
inside the parent, tighter control over the child's session, and a recursion bound.