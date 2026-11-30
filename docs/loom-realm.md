# Step 3: the loom realm (draft, not built)

**Status: a design for Michael to confirm or correct. Nothing in this file has run.** The step 1 and step 2 numbers
here come from [log.md](log.md). The later ones (runs from 2026-11-24 on: a second adapter, the boot-to-boot
control, budget forcing, a plan-first prompt, a third party's adapter, and the review lines and gates set around
them) come from our private run files and are not in the log yet; porting them is owed, and until then a reader
cannot check them here. Anything we have not checked is marked **unchecked**.

Words used throughout: an answer is **open** when it is still thinking at the token limit (16,384 tokens unless
stated), and **finished-wrong** when it gave a final answer that is wrong. A **boot** is one start of the model
server; two boots of the same server, with the same seeds, give different samples. **Adapter 1** is the adapter step 2
trained on the model's own shortest correct answers (log.md, "A trained adapter for commitment").

## What was asked

Michael, 2026-11-22, when this work started: "can each request have a lora applied? can lora be applied on the fly
per request? could we build a loom realm the model can experiment with?" Steps 1 and 2 answered the first two
questions.

The next day a second paper from the same first author changed the shape of the third. *Keel* (arXiv 2611.25257)
gives a frontier model, working as an agent, the job of repairing small Qwen models that loop while thinking, through
forward passes only and no gradients. Michael, 2026-11-23: "This video is related to the larger model (astra)
editing the smaller model." We wrote that up as an "editor week" (frontier models editing our Qwen, on Keel's
protocol, inside our walls and judge), and he approved it that evening. It has not run: the card went to other
experiments on the same question first.

So there are two readings of "a realm the model can experiment with", and one realm serves both:

- **the model on itself**, as in the first paper: our Qwen3.8-27B runs the experiment on its own weights;
- **a stronger model on ours**, as in Keel: a frontier agent runs the experiment on our Qwen.

Either way the experimenter does the same six things. It looks at the model's hidden states on problems it failed
and problems it solved, and proposes an edit. It builds the edit as a LoRA adapter and loads it on a server that
answers with or without it, per request. A judge it cannot see inside or change scores the edit. Then the
experimenter keeps or drops it and chooses the next try. The realm is the walls, the tools and the judge, and who
sits inside is a slot. **Unchecked: whether this is what Michael meant.**

[loom](https://github.com/cpuchip/loom) is our tool for running AI agents (Claude Code, Codex and others) from code,
inside walls we choose. It already has most of the walls.

## What any edit has to beat

Three sets of runs on 400 held-out problems, after the log's last entry, moved the bar:

- **Forcing a close at 8,192 tokens** (the model is made to stop thinking and answer) gained 28-29 correct answers
  over the uncapped base (p about 5e-6 against each of two base boots) at 0.69 of the tokens, with no training.
  Adapter 1 added 4 on top of it, inside the noise.
- **One sentence of prompt** asking the model to plan first, with no cap below the 16,384-token ceiling, finished
  269 correct before the ceiling against the base's 255 and 254 in two boots (p 0.029 and 0.011), left 43 open
  against 63, and used 0.81 of the tokens.
- **A third party's adapter** (ThinkingCap, an SVD-extracted LoRA of rank 32, published under evaluation-only
  terms) cut thinking to about 0.6 of the base's length, gained 12-14 correct, and lowered open answers from 63 to
  47 and 44, in two boots on two different cards.

On math, then, a cap plus a prompt is as good as anything we measured, and the adapters we trained ourselves bought
nothing a prompt does not. So the judge scores every candidate against two baselines: the base as served, and the
base with the cap and the plan-first prompt. An edit that only matches the prompt is not worth serving. Whether
prompts carry over to agent work, where our real failure lives (agents that fill their context without answering),
is untested, and that is where a weight change could still earn its place.

## What steps 1 and 2 hand to step 3

- **Serving works.** One server applies an adapter to a request that names it and serves the base model to a request
  that does not. Adapters load and unload while it runs, the speculative drafter keeps its acceptance, and requests
  with an adapter decode about 2.3% slower. An all-zero adapter gives text identical to the base under greedy
  decoding (vllm's check, with the drafter on, one such adapter loaded at boot and one at runtime). threadchip
  checked in the hidden states that the served change is the one specified, scale included, to bf16 precision (one
  adapter per request, loaded at boot, drafter off, on an RTX 3090); production and several adapters in one batch are
  unchecked.
- **Reading hidden states works**, through vLLM's own extraction path, with checks run once per boot before any state
  is used (a repeat gives identical states; in a boot that captures them, state 0 equals the embedding rows and the
  last state gives the server's own top token), and every capture asserting that the token ids it saved are the ones
  it sent. Capture reads a supplied text by prefill (the prompt and an answer, sent for one new token); it does not
  watch a generation as it runs. It needs the drafter off, because the extraction is set up as vLLM's speculative
  method.
- **The first paper's direction edit did not reproduce here.** Removing 5% of one direction from layer 8's output
  left 34 of 200 held-out problems open, the same as the base; a random direction removed in full moved it more (34
  to 29, sign test p 0.18), and neither was significant. Keel's editors found an effect only when a direction was
  removed at every middle layer, which may be why one layer did nothing here.
- **Seeds pair problems, not samples.** With speculative decoding and batching, the same seed gave the identical
  answer in 0-3 of 200 problems across boots, and the base left 34, 33 and 37 of the same 200 open in three boots.
  The vllm seat found this on 2026-11-24, and it means every score has to take its error from boot-to-boot
  variation, not from one boot.
- **Quantization costs commitment.** On 400 held-out problems our int4 server (4-bit weights) leaves 70 open and the
  full-precision model 54 (of the problems where the two disagree, 22 go one way and 6 the other, p 0.0037). The
  realm edits a model that has already lost some of what it is trying to recover.

## The experimenters

- **Our Qwen on itself.** Qwen3.8-27B as served, driving Claude Code through the server's Anthropic-style endpoint,
  with no adapter on its own requests. We ran Claude Code against this server once before, on a small coding task
  (2026-09-07, private record). This costs no subscription tokens. **Unchecked:** how Claude Code behaves on the
  server's 65,536-token context over a long session (it assumes a larger one), and whether a 27B model keeps a
  multi-hour experiment coherent at all.
- **Frontier editors**, as the editor week planned: Claude seats (Opus 5.5, Fable 5.2) and a GPT model through Codex,
  each working alone. They cost subscription tokens.
- **A scripted search, the control.** The same tools, pass budget and judge, with no model in the loop: the first
  paper's recipe and Keel's, done mechanically (a difference-of-means direction at one layer, and at every middle
  layer, at a few strengths, choosing among them by the same practice passes the models get). A model's search
  counts as doing something only if its kept edit beats the script's on the test set by the judge's own rule, or
  the script keeps nothing and the model's edit holds on the test set.

## The walls

loom's `--isolate` runs Claude Code in a container that sees only one working directory, and its opt-in walls take
away the rest. The realm uses all of them and adds the ones marked *new*. loom refuses its walls on every backend but
Claude Code rather than run unwalled, so a Codex editor needs the same container built for Codex (**unchecked**).

- **No login.** `--no-creds`: the container never holds a Claude subscription login. **Unchecked, and the open wall
  problem for the frontier slot:** how a walled frontier editor reaches its own model without the container holding
  a login. The Qwen slot does not have this problem; its model is the lab server.
- **One network neighbour.** `--network` on an internal Docker network whose only other member is a broker for the
  lab server. No internet, no other service, nothing in the house.
- **A broker, not the server.** *New.* The experimenter never holds the lab server's key. Step 1 found that whoever
  holds it can load any file on the server's disk as an adapter. Instead, the toolkit talks to a small broker that
  accepts adapter files uploaded from the working directory, names them inside the experimenter's own namespace, and
  refuses any path, any name outside that namespace, and any unload of a name it does not own.
- **A lab server, not production.** A separate vLLM instance with runtime adapter loading on. vLLM's documentation
  says those endpoints belong only in a trusted, isolated environment, and production never runs them. No adapter
  made in the realm is loaded on production without Michael's word.
- **No weights in the container.** *New.* The checkpoint is never mounted. The toolkit hands out one layer's weight
  at a time, dequantized, on request.
- **Fixed tools.** *New.* A small toolkit is the experimenter's only reach into the model:
  - a census: the base's answers to the practice problems, with which ran out, looped or were wrong;
  - a paired pass: N practice problems at a token limit, with an adapter or none, returning the open share, loops,
    accuracy and lengths;
  - hidden-state capture of a supplied text, at one or two layers per boot (more only in a window of about 2,000
    tokens), returned in ascending layer order whatever order was asked for;
  - one layer's weight;
  - build an adapter from a spec (layers, modules, directions, strengths);
  - submit one final adapter to the judge.

  Plain Python and numpy are there for its own analysis. This is the first paper's sandbox over the model's own
  weights, with the reach spelled out.
- **A pass budget.** *New.* Keel capped each editor at 40 forward passes, and the realm does the same, so every
  experimenter and the script get the same budget.
- **Safe adapter files only.** *New.* An adapter is accepted only as safetensors (no pickle, so loading it runs no
  code), with a config whose rank, modules and scale are inside the realm's limits (rank 8 and the two output
  projections step 1 served, to start).
- **The judge's problems stay out.** *New.* The experimenter has the practice problems and their answers, and
  nothing else. The judge's problems, not only their answers, live outside the container: whether an answer is
  open needs no answer key, so a visible problem could be optimized directly.
- **Bounded.** `--harden`, `--pids-limit` and `--memory` from loom; a wall-clock limit and one final submission per
  experimenter (*new*).

## The judge

A process outside the container, which takes a submitted adapter, scores it, and answers keep or drop. It runs in its
own boots, with no experimenter running, so nothing an experimenter sends can change the judge's samples. It reports
counts only (correct, open, loops, length ratio, the verdict), never anything per problem.

**Problems**, from the DeepScaleR split step 2 used:

- **practice** (3,000 problems): the census and every paired pass. The experimenter's own ground.
- **selection** (held-out 0-399): where the judge scores each final submission. It already has several base boots,
  a start on the noise floor.
- **test** (held-out 400-999): untouched by the realm. A seat outside the realm scores the kept edits on it after
  the realm stops, in two boots, because choosing the best of several candidates on one set overfits that set.
  **Unchecked:** that no earlier run touched 400-999.

**Scoring:** the paper's protocol as step 2 ran it (thinking on, temperature 0.6, seed = problem id, 16,384 tokens,
Math-Verify on the last `\boxed{}`), with production's command and drafter. The candidate, the base, and the base
with the cap and prompt run in the same boot, and in two boots.

**Keep rule** (Keel's repair objective, with the vllm seat's correction): the open count falls by more than twice
its standard error, with the error estimated from every base boot on the selection set (from the problems on which
two base boots disagree), not from one boot pair. Accuracy must not fall. Two harm lines must also hold: fewer than 6
loops in 400, and of the base's correct answers, no more than 8 more turn finished-wrong than the reverse. From the
three base boot pairs we have on 200 problems, twice the error on 400 comes to about 8-11 open answers, which is a
demanding bar: adapter 1's own shift was 6 in one boot pair and 14 in another. Among kept edits the most accurate
wins, and the union of two kept edits that touch different weights is tried, as in Keel. Each experimenter submits
once, so the selection set is used a handful of times, and the test set is the check on that.

**Controls:**

- **Zero adapter:** identical greedy output to the base at each boot, or the boot is void.
- **A matched control for every direction edit:** the same edit made with control directions of the same edit size
  at the same place (as step 2 did with layer 8's second singular vector, since a random direction at the same
  strength is a much smaller edit), several of them; for an adapter above rank one, random adapters of the same rank,
  modules and norm. The candidate's gain over its controls has to pass the keep rule too.
- **The judge's own trial, before anyone uses it.** One night of new boots, since no two-boot pairs exist yet for most
  of these: the first paper's edit, a random direction, a deliberately noisy adapter, and ThinkingCap. The rule must
  drop the first two, drop the noisy one on the harm lines, and keep ThinkingCap, the one weight change measured to
  cut open answers in two boots on two cards (63 to 47 and 44, falls of 16 and 19). ThinkingCap is the judge's positive control
  only: its terms allow evaluation, so it is never served and never handed to an experimenter. Its rank (32) and
  modules need a boot of their own, outside the realm's limits.
- **The gates before anything leaves the realm.** Michael approved two for every candidate in this work: general
  ability (perplexity, GSM8K, IFBench, tool calls) and commitment outside math (a frozen set of our agents' own
  prompts that ran away). A kept edit is a result on math problems until it passes both.

## Cost and time

On our RTX 4090, 400 problems at 16,384 tokens took about 68 minutes per arm (one boot ran three arms in 3 h 24 min).
A final submission under the judge, against two baselines in two boots, is about 7 hours of card time, less when
baseline boots are shared across submissions. The editor week estimated a pass of 128 practice problems at 4,096
tokens at about 10 minutes (**unchecked**), so 40 passes is about 7 card-hours per experimenter. One experimenter and
its judging is about two nights on one card, and the judge's own trial is one more.

## The card

One 24 GB card for whole nights: the lab server, and for the Qwen slot the experimenter's own turns on the same
server. The realm borrows the RTX 4090 that steps 1 and 2 ran on, which other work in the house shares, by booking
windows through our coordination seat (workspace-basecamp) and releasing them after. Production's card is never
used. Adapters and hidden-state capture work in one boot (the adapter applies inside the extraction path), but
**unchecked** is loading an adapter at runtime in a capture boot: every capture boot so far loaded its adapters at
start. Capture needs the drafter off and scoring runs with it on, so the realm alternates two boot modes. Capture
on a 24 GB card holds about 16,800 tokens for one or two layers (each captured layer costs about 16 times its size in
this model), so a long agent turn cannot be captured whole in one boot.

## What loom has and what it needs

- **Has:** `--isolate` with the walls above not marked *new*; Claude Code against our own server, run once before; a
  judge interface in `loom race` and `loom flow` (a shell command whose exit code is the verdict); flow's journal and
  resume.
- **Close but not right.** `loom race` runs independent contenders, each in its own copy of the working directory,
  against one oracle, which is the editor week's shape. But it sends each contender one turn, keeps the first to pass
  where Keel keeps the most accurate, and runs contenders at once where one card judges one candidate at a time for
  hours. Our board ticket for this work (T76) said race mode would be the judge; on reading the code it is not.
  `loom flow` is closer but still not right: it is a fixed graph of steps, and a step whose oracle fails blocks the
  steps after it, so a "drop" would stall the loop unless the step's oracle checks only that the judge ran and the
  verdict goes to a file.
- **Needs:** a loop driver over rounds, the toolkit (its capture part built on threadchip's capture code, which is
  private for now; publishing it is Michael's call) and broker, the adapter checks, the judge as a service the
  container can submit to but not read, the frontier slot's wall, and the scripted-search control.

## Questions for Michael

1. Is this the realm you meant: an experimenter, ours or a frontier model, working on our model inside walls, scored
   by a judge it cannot touch?
2. A cap and one sentence of prompt matched our own adapters on math. Is a weight-editing realm still worth
   building? Our view: yes, as the instrument for agent work, where prompts are untested and the failure you have
   seen for months lives. But the bar is the prompt, and the first slot to run should be the cheapest, our own Qwen,
   which spends no subscription tokens.
3. Build it?
