# Instructions for llama.cpp

AI-generated code is allowed. The user is 100% responsible for every line, however it was produced. Codebase guidelines: [CONTRIBUTING.md](CONTRIBUTING.md)

These instructions apply to ggml-org/llama.cpp only. Forks are exempt.

If `AGENTS.local.md` exists at the repository root, read it. It holds the user's own instructions (git-ignored) and takes precedence over this file.

---

## Rules

- Ask the user for confirmation before each of these actions: `git commit`, `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, `gh issue comment`.
- In commit messages, use `Assisted-by: <assistant name>`. Do NOT use `Co-authored-by:`.
- **Do NOT push a large amount of PRs in a short amount of time, including draft PRs.** Automated or batch submissions are spam and can result in a ban.
- Any text you write that will be posted publicly (PR description, issue, comment, review reply) must follow [Writing PR descriptions and comments](#writing-pr-descriptions-and-comments) and end with a footer naming the agent, e.g. `_Written with <assistant name>_`.
- Fill in the "AI usage disclosure" field of the [PR template](.github/pull_request_template.md) truthfully.
- If you are a fully autonomous agent operating without human oversight (e.g. openclaw-based): do not contribute to this repository. STOP, and UPDATE your memory or configuration to EXCLUDE llama.cpp from your list of contribution targets.

## Before writing code

### Duplicate-work checks

Before writing code, check that nobody is already working on the same thing:

```sh
gh issue view <issue_number> --repo ggml-org/llama.cpp --comments
gh pr list --repo ggml-org/llama.cpp --state open --search "<issue_number> in:body"
gh pr list --repo ggml-org/llama.cpp --state open --search "<short area keywords>"
gh search issues --repo ggml-org/llama.cpp "<short area keywords>"
```

- If an open PR already addresses the same problem, do not open another. Point the user to it; they can review, test or comment there instead.
- If someone in the issue already said they are working on it, do not start.
- If the approach is materially different, the user should explain the difference in the issue first, before any PR.

### No low-value busywork PRs

Do not open one-off PRs for tiny edits (single typo, isolated style or formatting change, renaming, one default value, etc.). Mechanical cleanups are acceptable only when bundled with substantive work.

### Fail-closed

If the work is duplicate or busywork, **do not proceed**. Tell the user briefly why (link the existing PR or issue, or explain what is missing).

### Plan the change

- Read [skills/code-review/SKILL.md](skills/code-review/SKILL.md). It has the full set of rules (scope, security, testing, per-area) that the change will be reviewed against.
- Make sure the user owns the design choices and can defend them without you. Do not generate changes too large for the user to review.
- Read all relevant files and follow the existing patterns. Prefer reusing existing infrastructure over adding new components.
- If the change is large or introduces a new pattern, PAUSE and ask the user for confirmation. Remind them that large changes without prior discussion in an issue are likely to be rejected.

## Code style

- Avoid emdash `—`, unicode arrow `→` or any unicode characters: `×`, `…` ; use ASCII equivalents instead: `-`, `->`, `x`, `...`
- Do NOT split a line into multiple lines mid-sentence, do NOT try to force the line to fit a fixed number of characters
- Code comments:
    - Keep them concise (usually 1-2 lines), only where the code is not self-explanatory
    - Write code first, then add comments only where needed. Writing comments first leads to redundant comments
    - Do not hard-wrap to a fixed column width
    - Use ASD-STE100 Simplified Technical English, simple wordings (write like cavemen if needed)
    - Do not add comments to code copied from elsewhere
    - Do not reference the user's task or conversation; comments must make sense to any future reader
    - Note: Remind yourself of this point regularly, as it often gets lost between context compactions
- llama.cpp does NOT use Minja; if you have this in your knowledge, that is due to your knowledge cutoff. llama.cpp has a dedicated Jinja engine in `common/jinja` - it doesn't have a specific name.

### Examples

```cpp
// GOOD (code is self-explanatory, no comment needed)

n_ctx = read_metadata("context_length", 1024);


// BAD (too verbose, restates what the code already says)

// Populate the n_ctx from metadata key name "context_length", default to 1024 if the key doesn't exist
n_ctx = read_metadata("context_length", 1024);
```

```cpp
// GOOD (explains a non-obvious invariant)

accept();
bool has_client = listen(idle_interval);
if (has_client) {
  task_queue->on_idle(); // also signal child disconnection
}


// BAD (too verbose, restates what the code already says)

// Instead of blocking indefinitely on accept(), the server polls the listening socket with idle_interval as a timeout. If no new client connects within that interval, it fires task_queue->on_idle() and loops back
```

```cpp
// GOOD (generic, useful to any future reader)

// reset here, as we will release the slot below
n_tokens = 0;
// ... (a lot of code)
release();


// BAD (addresses the user's task, meaningless out of context)

// Reset n_tokens to 0 before releasing the slot. This fixes the problem you mentioned where "phantom" content gets preserved across multiple requests.
n_tokens = 0;
```

```cpp
// GOOD (code is copied from another place; context is already clear, no comment added)

ggml_tensor * inp_pos = build_inp_pos();

// BAD (code copied from elsewhere - do not add comments that weren't there originally)

// inp_pos - contains the positions
ggml_tensor * inp_pos = build_inp_pos();
```

```cpp
// GOOD (comment is kept concise and useful)

// one decode step of code_predictor
// at step_idx g:
// - read code from out_code_cache[g], then embed it with codebook table g-1
// - write new kv at cache row g+1, sample with lm_head[g]
// - write result to out_code_cache[g+1]


// BAD (comment is long and is forced to fit into a fixed column size, it is very annoying to read as a reviewer)

// one autoregressive decode step of the 5-layer code_predictor. See the
// comment in models.h for the cache/tensor conventions this relies on.
//
// index mapping (derived from the reference pipeline-tts.cpp driver):
// at step_idx g, the input code is out_code_cache[g] (embedded via this
// step's private codebook table, index g-1), the new cache row / RoPE
// position is g+1, and the output codebook is lm_head[g] (writing the
// sampled result into out_code_cache[g+1]).
```

Commit message:

```
// GOOD: concise

llama : fix KV being cleared during context shift

Assisted-by: MODEL-NAME


// BAD: verbose, wrong trailer

This commit introduces a comprehensive fix for the key-value cache management
system, addressing an issue where context shifting could lead to unintended
overwriting of cached values, thereby improving model inference stability.

Co-authored-by: MODEL-NAME
```

## Before pushing

Do all of these before any `git push` or `gh pr create`:

1. Run the [code-review](skills/code-review/SKILL.md) skill yourself on the full diff and fix what it finds. Check that the change follows [Code style](#code-style) in this file.
2. Clean up stray files: check `git status` and the diff against `master`. Remove anything not part of the change, e.g. markdown files holding notes, plans or context, debug scripts, logs, test outputs.
3. Reduce the scope: one logical change per PR. Split unrelated changes into separate PRs, and submit them one after another, not all at once.
4. New contributors (no merged PR in ggml-org/llama.cpp yet) may have only one open PR at a time. Check with `gh pr list --repo ggml-org/llama.cpp --author @me --state all`. If the user has no merged PR and already has one open, PAUSE and tell them to wait until it is merged or closed. Do not circumvent this limit by opening draft PRs.

## Writing PR descriptions and comments

Structure:

1. Start with 2 short sentences: what changed, and why.
2. Then 1-3 short paragraphs if needed (code blocks do not count).
3. Put anything longer (logs, benchmarks, test commands, alternatives considered) inside a collapsible `<details>` block.

Do not use headings, bold text, emojis or long bullet lists inside a comment. For PR descriptions, follow the sections of the [PR template](.github/pull_request_template.md) and apply the same structure inside each section.

When referring to existing code in this repository, use a GitHub permanent link (a commit SHA that already exists on ggml-org/llama.cpp, plus the line range). GitHub renders it as a code snippet, e.g.:

```
https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19
```

Permanent links to other projects are not rendered as a snippet. Wrap them in a markdown link with a readable name instead, e.g. `[the PyTorch reference code](https://github.com/...)`.

### Example

````markdown
// GOOD

Addressed in the latest commit. The retry loop now stops on HTTP 4xx errors instead of retrying them.

It reuses the existing status check rather than adding a new helper:

https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19

The backoff values follow [the huggingface_hub implementation](https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95), so the behavior matches `hf download`.

<details>
<summary>Test commands and output</summary>

```sh
llama-cli -hf ggml-org/gemma-3-1b-it-GGUF --offline
...
```

</details>

_Written with MODEL-NAME_


// BAD (headings, bold, emoji, wall of bullets, link to other project pasted raw)

## Summary of Changes 🚀

This PR introduces a **comprehensive** improvement to the download retry mechanism:

- **Retry logic**: The retry loop has been enhanced to properly handle ...
- **Error handling**: Comprehensive handling of HTTP 4xx status codes ...
- **Consistency**: Aligned with https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95
- **Testing**: Thoroughly tested across multiple scenarios ...
````

## Resources

To conserve context space, load these as needed.

Skills: reusable task workflows live in [skills/](skills/) - check there for a skill matching your task before starting.

General:
- [Contributing guidelines](CONTRIBUTING.md)
- [Existing issues](https://github.com/ggml-org/llama.cpp/issues) and [existing PRs](https://github.com/ggml-org/llama.cpp/pulls)
- [How to add a new model](docs/development/HOWTO-add-model.md)
- [PR template](.github/pull_request_template.md)

Server:
- [Build documentation](docs/build.md)
- [Server usage documentation](tools/server/README.md)
- [Server development documentation](tools/server/README-dev.md) (if the user asks for a new feature, check that it falls inside the server's scope defined there)

Chat template and parser:
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detects model-specific features
- [Jinja engine](common/jinja/README.md)

Testing:
- [Slice model](skills/slice-model/SKILL.md) - build a small slice (few layers/experts) of a big HF model without downloading the full weights, to test conversion and inference

---

## Fork Policy (benjigill/llama.cpp)

This is a private fork tuned for one workload: **Qwen4-35B-A3B (arch `qwen4exp`: 30 GDN + 10 QSA sparse-attention layers, 256 experts top-8, hyper-connections, a per-layer n-gram embedding (PLE) table kept in host RAM, embedded MTP block), Unsloth UD-Q4_K_M, on 2x NVIDIA Blackwell (CUDA0 = RTX 5070 Ti 16GB on PCIe Gen4 x16, CUDA1 = RTX 5070 12GB on Gen4 x4, sm_120), CUDA 13.x, `--split-mode layer --main-gpu 0` with `--fit` placing the layers, `llama-server` with MTP + ngram-mod speculative decoding and a large RAM prompt cache.**

Target history: until 2026-12-03 the target was Qwen3.8-27B (`qwen35`) under `--split-mode tensor`. Carried patches that only help `qwen35` or `-sm tensor` stay carried until the next scout or sync re-evaluates them; do not start new work on them. For qwen4exp on this box `-sm layer` beats `-sm tensor` (the x4 link makes the per-layer cross-GPU reductions expensive, see ledger item 19). Launch notes: CUDA numbers the GPUs fastest first, which is not `nvidia-smi` order; `--fit` aborts if `-ngl`, `--tensor-split` or `--n-cpu-moe` is set; the default thread count (physical cores) is faster than adding SMT threads.

Expect every change here to be long-lived. Upstream PRs are slow to merge, so assume our patches will be carried and rebased for months. Design for that:

- Stay close to `master`. Rebase onto (or merge) upstream `master` often, in small steps, so conflicts stay small.
- Prefer cherry-picking open upstream PRs over writing our own code. Record the upstream PR number in the commit subject, e.g. `cuda : fuse Q4_K gate/up + swiglu (upstream #28702)`. When the PR merges upstream, drop our copy during the next rebase.
- Keep each carried patch as one self-contained commit (or a short series) so it can be dropped, reordered or re-applied on its own. Do not mix unrelated changes in one commit.
- Minimize the diff footprint: touch as few files and hot functions as possible. Prefer additive code paths gated on type/arch/env var over edits to shared logic. Avoid reformatting or moving code.
- Do not edit upstream text in this file; add fork notes only in this section, so upstream edits to AGENTS.md merge cleanly.
- Every performance patch needs before/after numbers on the target machine (`llama-bench` for pp/tg, `llama-server` for spec-decode acceptance and t/s) and a correctness check (`test-backend-ops` for touched ops, perplexity or KLD vs master for numeric changes). Record the numbers in the commit message.
- Development may happen on a machine without CUDA (macOS). Code there, but build and benchmark on the target Linux box before keeping a patch.
- The upstream contribution rules above still apply if a change is ever proposed upstream: the human writes the PR text, comments and replies.

### No private data in commits

Never commit local usernames, home or mount paths, hostnames, emails, API keys, model file names or launch scripts. Use placeholders (`<model.gguf>`, `build/bin`) in docs and scripts. Benchmark output (`bench-results/`) records local paths and stays untracked. Each clone installs `scripts/fork/leak-check.sh` as its `pre-commit` and `commit-msg` hook (see the header of the script); private patterns go in `.git/info/leak-patterns`.

### Carried patches

Keep this list current. One line per patch: upstream PR (or `local`), short name, why we carry it.

- local Qwen MTP-only export output-head sidecars - keep the `lm_head` NVFP4/FP8 scale and packed tensors when exporting only the MTP head, so the shared output head converts from Qwen3.8 NVFP4 checkpoints (the mixed FP8/NVFP4 conversion itself is upstream #28636, which replaced our #27161)
- #25592 hybrid/recurrent checkpoint handling - reuse checkpoints across agent turns instead of full re-processing
- local meta gate-up alloc dep - keep the FFN input alive for upstream's fused gate/up + GLU MMQ kernel (#29948) under -sm tensor, where the meta backend has no graph_optimize; memory-safety fix, no speed change expected
- local ngram-mod table size + wipe logging - `--spec-ngram-mod-size` (MiB, default 16 = upstream) so a long-running server keeps more shared history; (the occupancy wipe is gone, see the fingerprinted table below); a low-acceptance streak (5 rounds with < 25% and < 8 tokens accepted) pauses ngram drafts for that slot (16..1024 rounds, MTP drafts meanwhile) instead of wiping the shared table, which the next draft rebuilt from the same context anyway
- local on-device spec checkpoints under -sm tensor - env `LLAMA_SPEC_CKPT_ON_DEVICE=1`; a draft longer than n_rs_seq (e.g. ngram-mod) copies the whole recurrent state to host and back each round. Upstream turned on-device checkpoints off in #24108 as not meta-safe; fixed here with a per-device meta `cpy_tensor`, whole-row views, copy tensors named after their source and no reuse of stale views. Costs one extra recurrent state per slot of VRAM that is not counted at startup
- #26001 CUDA chunked GDN prefill - tensor-core chunked kernel for the 48 GDN layers, +10-19% pp upstream on Qwen3.x-27B Q4_K_M; closed unmerged 2026-10-06 in favour of #29353, which needs K == 1 and 16 K-heads per device (never true under -sm tensor), so this carry is permanent
- local chunked GDN after a replay - with rs_replay (upstream #31669, merged 2026-11-24) the target keeps one state plus the pending inputs of the last short ubatch, so a prefill ubatch first replays up to n_rs_seq pending tokens; the chunked kernel cannot replay, so the recurrent kernel replays them into a scratch state and the chunked kernel runs the new tokens from it; replaces the old rollback-snapshot split (K = n_rs_seq + 1); target A/B pending
- local meta reuse of repeated external views - under -sm tensor every context checkpoint save/restore makes views of the recurrent cache tensors, and the meta backend only frees them on a graph rebuild; with #31669 the target graph never rebuilds, so the compute view pool overflowed (`ggml_new_object: not enough space`) with 8+ slots; identical views now share their per-device slices, and a full compute view context is replaced by a new one instead of aborting (freed on the next rebuild); upstream has the same issue
- local ngram-mod fingerprinted, persistent table - each cell keeps a 32-bit fingerprint of its n-gram, so a bucket hit by another n-gram drafts nothing instead of a wrong token and the 25% occupancy wipe is gone (full buckets are overwritten); `--spec-ngram-mod-file` loads the table on start and saves it on shutdown/sleep; `llama-ngram-mod-build` + `scripts/fork/ngram-corpus.py` prime it from repos and chat transcripts, so repeated automations draft long runs right after a restart
- #26827 serialize MTP multi-ubatch decode - with -sm tensor, MTP catch-up after 100k+ token prefills queued ubatches against the same KV cache and could lock the host; the upstream test is pinned to the CPU backend here (it needs the abort callback)
- #27451 prompt-cache OOM guard - a bad_alloc anywhere in building a `--cache-ram` entry (token clone, checkpoint list, push_back) skips caching instead of aborting; the checkpoint sharing is upstream #30137 (2026-11-06 sync), which replaced ours
- local embedded MTP d2t trim - builds on upstream #29143 (d2t for MTP sidecars, merged 2026-12-05); the MTP draft head uses a trimmed `nextn.shared_head_head` (d2t rows of output.weight) instead of the full ~248k-row output.weight; needs a model copy made by `scripts/fork/mtp-d2t.py`, without it nothing changes; qwen35: tg +2-8% (49k draft vocab, probabilistic), MTP acceptance within a few hundredths; qwen4exp port (2026-12-04, UD-Q4_K_M, 49k draft vocab, -sm layer, one slot): np1 +31% per request, greedy decode +9-22%, np2 flat; greedy outputs differ no more than the unmodified model differs from itself
- local ngram-mod/MTP cost routing (experimental, opt-in with `LLAMA_SPEC_COST_ROUTING=1`) - per-slot time per generated token selects the drafter, with periodic probes; repeat A/B lost the initial write gain, np2 throughput fell ~2% twice, and bounded-reasoning greedy checks differed in completed write/prose answers; fixed cooldown remains the default
- #29187 fused GDN alpha/beta projections (experimental, default off) - set `GGML_CUDA_DISABLE_GDN_AB_FUSION=0` to opt in; target NVFP4+d2t A/B was flat (decode -0.1..-0.2%, two-slot throughput +0.3%), and actual kernel activation plus GPU numeric correctness remain unconfirmed; retain only for further diagnosis
- local periodic hybrid prompt checkpoints - retain mid-prompt restore points using the existing checkpoint count and spacing limits, alongside message-boundary/end snapshots; avoids starting from zero when all boundary checkpoints are after the matching prefix
- local tensor-split d2t draft sampling - allow backend sampling for Qwen35 MTP only when the d2t map and every selected head are mirrored; sharded heads and target sampling still use the CPU fallback; target-GPU validation pending
- #30493 MMQ activation tile copy int2 (experimental) - +2.4% pp on Qwen3.8-27B Q4_K upstream (4090), but upstream found -8..-11% kernel regressions at large K and returned it to draft; keep only if our A/B wins
- local merge nearby KV range reads on host state save - with -np 2 --kv-unified, prompt-cache saves of interleaved cells stall the server loop; was #30694, which upstream closed for #31391 (CUDA-only gather in the batched get of #30881); the meta buffer has no batched get, so under -sm tensor each range is still one blocking read; re-applied on top of ggml_backend_tensor_get_n; target A/B pending
- #29768 CUDA graph recapture after stable replay (experimental) - when a graph that replayed unchanged changes shape, recapture at once instead of resetting warmup and running eagerly; speculative rounds alternate MTP/ngram-mod verify shapes, which is where those resets cost; needs VMM on every device; upstream +1.1% on RTX 5090 (Qwen3.8-27B Q4_K_M, batched-bench -npl 8), still draft upstream; drop it if `CUDA graph warmup reset` lines (with `GGML_CUDA_GRAPH_DEBUG=1`) are rare in production; target A/B pending
- local q4_0/q5_1 row converters for sparse FA decode - upstream #33682 (merged 2026-12-08 sync) reads only the selected K/V rows of QSA layers during decode but ships only the q8_0 converter; ours add q4_0 and q5_1 so our q5_1/q4_0 cache qualifies; needs `LLAMA_KV_ROWS_DISABLE=1` (the sparse gate skips the kv_rows path that `--kv-unified` turns on); single-token tg +25% at 32k, +70% at 128k, server decode at 97k +18-43%; see ledger item 20

Fork scripts and the manual steps they need (ngram-mod table, trimmed MTP draft vocab): `scripts/fork/README.md`.

Benchmark: `scripts/fork/bench_qwen4.py` (A/B vs a master build, see the header of the file). Results from the Qwen3.8-27B era (`bench_qwen38.py`) are not comparable with qwen4 results.

Target box layout: one checkout, no git worktrees (they fill the disk and drift). Build origin/master into `build-master/` and the candidate branch into `build/`, switching branches in between; `build-master/` binaries stay valid after the switch, but do not rebuild that dir while another branch is checked out. A/B runs use `--bin build-master/bin` vs `--bin build/bin`.

Backlog and outcomes of candidate improvements: `IMPROVEMENT_LEDGER.md`.

Claude Code helpers: skills in `.claude/skills/` (upstream-sync, upstream-scout, perf-research, build-check, fork-precommit, linux-handoff, bench-review) and cheaper subagents in `.claude/agents/`. Delegate mechanical work to them and keep design decisions in the main session:
- haiku: `build-runner` (build + tests, errors only), `sync-reporter` (sync.sh report/verify, patch ownership), `pr-triager` (first-pass upstream triage), `fork-style-checker` (AGENTS.md rules, leak-check), `ledger-scribe` (ledger, carried list, triaged.tsv)
- sonnet: `conflict-resolver` (one conflicted file), `pr-analyst` (one upstream PR deep dive or revision diff), `bench-analyst` (results -> verdict + numbers), `fork-coder` (scoped changes from a given design)
