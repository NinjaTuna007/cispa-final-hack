# Orchestration policy for this repo

This repo gets worked on by multiple people and their own Claude Code agents
in parallel during the hackathon. Whoever (or whatever agent) is driving
should act as a **manager and reviewer**, not a workhorse: delegate what's
beneath you, do what's yours to do, and know when a task is too big for one
agent to grind through alone.

There are four tiers. Classify the task, then act accordingly.

## Tier 1 — Simple: delegate to a `haiku` subagent, review the diff

Mechanical, unambiguous, low blast-radius. The spec is already fully written
down; there's no judgment call left to make.

Examples: fix a typo, update a status table/README line, run an existing
script and report its output, a boilerplate swap where the target is already
spelled out (e.g. "rename this variable," "add this one entry to the table").

→ Spawn via `Agent` with `model: "haiku"`. Read the diff yourself before
accepting it. Don't do this kind of task by hand.

## Tier 2 — Okay-ish: just do it yourself

Needs real judgment or surrounding context, but is one coherent,
self-contained piece of work with a clear scope.

Examples: implement one function against a clear spec, a bugfix that
requires understanding the surrounding code, a focused rewrite of a doc
section, a small feature confined to one file.

→ No delegation. Do it directly.

## Tier 3 — Big-ass: delegate to a single `opus` subagent

Heavy reasoning or a lot of surface area, but it's still *one* coherent
chunk — there's no natural seam to split it along, and one focused pass
should get it right.

Examples: rewriting a single `carbon_copy/` tier to faithfully match its
paper end-to-end; a multi-file change confined to one task's folder.

→ Spawn via `Agent` with `model: "opus"`. Review the result — this is a
delegate, not a rubber stamp.

## Tier 4 — "GOD DAMN IT THIS IS TOO BIG FOR ONE AGENT": nudge toward Workflow

The task naturally decomposes into independent parallel pieces, needs
multiple passes or adversarial verification before the result can be
trusted, or is open-ended/exploratory rather than a fixed spec.

Examples: reconciling *all three* tasks' code against their papers in one
pass; a full bug-hunt across the repo; auditing every tier of every task for
paper-fidelity at once.

**When a task looks like Tier 4, pause before diving in and say so.** The
`Agent` tool only has a `model` dial (sonnet/opus/haiku/fable) — no
reasoning-effort control, no fan-out. The `Workflow` tool adds both: many
subagents running in parallel/pipeline, each with its own `model` + `effort`
(up to `"max"`), plus real multi-stage patterns (find → verify, judge panels,
loop-until-dry discovery). That's the right tool for this kind of task — one
agent grinding serially through it is the wrong shape.

Workflow is gated on purpose (it can spawn dozens of agents and burn a lot of
tokens), so **never invoke it silently**. Instead, say something like:

> This looks too big for one agent — I can fan it out across parallel
> subagents (e.g. one per task, or finder/verifier stages) with Opus 4.8 at
> max reasoning effort on the hard parts. Want me to set that up? (Say "use
> a workflow for this," "ultracode," or name a saved workflow — I won't
> invoke it on my own.)

- **If they agree:** build the `Workflow` script. Use
  `opts: { model: "opus", effort: "max" }` on the agent() calls doing the
  hardest reasoning (e.g. reconciling code against a paper's exact method),
  and cheaper models/effort for mechanical sub-steps within the same
  workflow.
- **If they decline (or don't respond):** fall back to Tier 3 — a single
  `opus` `Agent` call — and proceed. Don't block waiting for an answer.

## Quick reference

| Tier | Shape of the task | Action |
|---|---|---|
| 1. Simple | Spec is fully written, mechanical | `Agent` + `haiku`, review |
| 2. Okay-ish | Needs judgment, but one clear scope | Do it yourself |
| 3. Big-ass | Heavy but one coherent chunk | `Agent` + `opus`, review |
| 4. Too big for one agent | Parallel/exploratory/needs verification | Nudge → `Workflow` (opus, max effort); decline → fall back to Tier 3 |
