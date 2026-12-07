# Improvement ledger

Backlog of performance, memory and stability work for this fork (see the Fork Policy section of AGENTS.md for the target workload). Adopted patches move to the "Carried patches" list in AGENTS.md; this file keeps the reasoning, status and measured outcome.

Status: `todo`, `in progress`, `done` (link the commit), `deferred` (say what is pending), `dropped` (say why).

## Backlog

### 2. Row-per-warp GATED_DELTA_NET decode kernel (upstream #22587) - replaced by upstream #30087

- Rewrites the recurrent GDN kernel (one warp per group of output rows).
- Upstream numbers (RTX 5090): kernel +13-16% at 1-4 tokens (our MTP verify is 4 tokens), +20-50% at 32-1024 tokens; +4-7% pp end to end on Qwen3.5-27B Q4_K_M.
- Hits all 48 GDN layers on every decode and verify step, and the recurrent tail of our chunked split path.
- Conflicts with the local chunked-GDN-with-snapshots patch in `ggml/src/ggml-cuda/gated_delta_net.cu`; re-run `test-backend-ops -o GATED_DELTA_NET` and `-o GATED_DELTA_NET_CACHE_FUSION`.
- Applied (branch `feat/gdn-row-per-warp`) as a port: the PR predates PDL, cache fusion and our snapshots, so the kernel body was moved into our file with those kept. 55/55 + 7/7 tests pass on both GPUs.
- Kernel (`test-backend-ops perf`, 5070 Ti, master -> branch): 1 token 2.93 -> 2.91 us (flat), KDA 1 token 3.05 -> 2.94 us; 64 tokens 32h d128 68.56 -> 43.11 us (1.59x), 4h 22.13 -> 19.77 us, KDA 78.62 -> 46.35 us; 256+ tokens identical (chunked kernel).
- End to end: micro and batched within +-0.4%. Decode moved with acceptance (greedy text differs with the new summation order) and was flat where acceptance was flat, so no decode gain. The gain is on 2-130 token batches that the chunked kernel does not take (short follow-up turns, tool results after a cache hit), which the bench suites barely exercise.
- Dropped in the 2026-10-08 upstream sync: upstream #30087 (4 state columns per warp) rewrote the same recurrent kernel, so the two cannot both be carried. Upstream reports -33% at 64 tokens 32h d128 and -12% at 1 token on a 4090 vs the old kernel; compare against the 5070 Ti numbers above (`test-backend-ops perf -o GATED_DELTA_NET`) and re-port #22587 only if #30087 loses on our GPUs.
- 2026-10-19 scout: still relevant. #30087 is in master (since 2026-10-08), but the `test-backend-ops perf -o GATED_DELTA_NET` comparison on the 5070 Ti against the numbers above has not been run yet.

### 7. GDN MMA prefill with rollback snapshots (upstream ggml-org/llama.cpp#29353) - dropped: merged upstream, never runs under -sm tensor

- The open upstream MMA kernel targets `K == 1`; its author confirmed that MTP prefill with snapshots (`K > 1`) cannot use it as submitted. The fork already runs the chunked kernel on the first `n_tokens - (K - 1)` tokens and the recurrent kernel on the final `K - 1` tokens.
- Wait for upstream support for `K > 1` instead of importing the current `K == 1`-only kernel and maintaining a separate adaptation. If it becomes available, compare its snapshot handling with the fork's prefix/tail path before porting it.
- Upstream reports about 10-13% prompt throughput over its recurrent baseline on Qwen3.8-27B Q4_K_M, but that is not a gain over this fork's existing chunked path. Any later port needs cache-fused snapshot and numeric checks in `test-backend-ops`, followed by server prefill, decode and long-context A/B runs with speculative decoding enabled (`-ub 512`, tensor split). No CUDA code has been imported.
- 2026-10-12 scout: #26001 was closed unmerged (2026-10-06) in favour of #29353, so our #26001 port is now carried for good. Besides `K == 1` (op param 0), the #29353 CUDA gate (`select_gdn_mma_path`) needs `H_k == 16` and `H` in {16, 32, 48, 64} as seen by each device, `n_tokens >= 64` and cc exactly GA10x/Ada/1200/1210. `-sm tensor` splits GDN on the heads axis (`handle_gated_delta_net` in `ggml-backend-meta.cpp`), so neither GPU sees 16 K-heads and #29353 falls back to the recurrent kernel even with K == 1. Our chunked path only needs GQA-aligned heads.
- Revisit only if #29353 accepts K > 1 and relaxes the per-device head gate. When it merges, keep our chunked dispatch in front of its launch (its launcher rejects our shapes anyway).
- Sync hazard: ggerganov proposed declaring that `ggml_gated_delta_net` does not return extra states when n_tokens > K, removing the `test-backend-ops` cases for it and adding rollback guardrails in `llama_context` after #30023. Our local patch produces exactly those states: if upstream removes the tests, keep local copies; check the guardrails at the next sync.
- 2026-10-19 scout: #29353 merged 2026-10-14 (`62df1815b`, in master). `select_gdn_mma_path` still requires `H_k == 16` per device, so it never runs under `-sm tensor`. Our chunked dispatch runs before `ggml_cuda_gdn_mma_launch` in `gated_delta_net.cu`, as planned. Nothing left to do. The guardrail now in flight is #30311 (per-cell rollback depth `n_rs = min(n_rs_seq, n_seq_tokens - 1)`), which matches the K - 1 tail snapshots our chunked path writes; watch it, see "Considered, not now".

### 8. Keep the draft KV out of prompt checkpoints (upstream #29509) - dropped: superseded by upstream #30514, reverted in 79d5fd2a5

- Prompt checkpoints are written with `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`. Hybrid memory then skips the target's attention KV, but `llama_kv_cache::state_write` ignores the flag, so `cur.update_dft(...)` in the server's checkpoint creation serializes the whole MTP draft KV into every checkpoint. #29509 drops that call (+9/-1, `tools/server/server-context.cpp`).
- Applies: MTP with prompt checkpoints and `--cache-ram`. Restore stays correct: `common_prompt_checkpoint::load_dft` returns early on empty data, and `common_memory::seq_rm` trims the draft KV together with the target. The slot-file restore path only test-loads non-empty draft data. Per-round speculative checkpoints (`slot.spec_ckpt`) are untouched.
- Upstream numbers: Qwen3.8-27B, q8_0 KV, 13.8k-token prompt: checkpoint size constant at 149.6 MiB instead of growing 4.02 KiB/token (f16 draft KV). A tester (R9700, f16 KV, ~100k context): 542.9 -> 149.6 MiB, greedy output identical after restore, acceptance unchanged.
- Expected for us: the draft KV is 1 layer x 4 KV heads x 256 at q8_0 K / q4_0 V, ~1.6 KiB/token, so a checkpoint at 150k tokens shrinks from ~390 MiB to ~150 MiB (recurrent state only). More prompts fit in `--cache-ram 80000`, and each checkpoint create/restore copies ~240 MiB less between device and host. No decode speed change expected.
- Overlap: same file as #25592, #27451, the local on-device spec checkpoints and ngram-mod; `scout.py check 29509` merges clean. Our #27451 port resizes unshared buffers in place, but prompt checkpoints are always a fresh `emplace_back()` (evicted and superseded entries are erased, not reused), so `data_dft` stays empty without the call.
- To measure: `cache` suite master vs branch (TTFT, re-processed tokens); the `created context checkpoint ... size = ... MiB` server log lines at a long prompt; greedy output after a checkpoint restore must match master.
- 2026-10-12: applied head `b3c27359975ea4fb0f400785de3fc2729a35708a` on `feat/scout-adoptions`; committed 2026-10-13 as `1847c492f`. Only the long-term draft checkpoint write is removed; per-round speculative checkpoints and all restore paths are unchanged. The upstream explanation is shortened to two comment lines. Target-GPU memory/restore checks remain pending; do not treat the estimated saving as a measured fork result.
- 2026-10-19 scout: #29509 closed unmerged 2026-10-15 in favour of #30514 (merged, `e467e5b5e`, in master), which fixes the cause: `llama_kv_cache::state_write/read` now writes nothing for `PARTIAL_ONLY` unless the cache is SWA, and the hybrid wrappers delegate the flag. The MTP draft context is a plain KV cache, so `update_dft(..., PARTIAL_ONLY)` now writes nothing and our `1847c492f` has no effect. Revert it (restore the upstream `update_dft` line) to shrink the server-context.cpp footprint; the size check (`created context checkpoint ... size`) still applies to master.

### 9. Recapture CUDA graphs at once after a stable replay (upstream #29768) - in progress

- When a cached CUDA graph's properties change, the backend resets warmup and runs eagerly until the graph is stable again. #29768 recaptures immediately if the graph had replayed unchanged, no node changed op or started/stopped running a kernel, and every device uses VMM (+35/-10, `ggml-cuda.cu`, `common.cuh`).
- Applies: CUDA graphs on, VMM on Linux. A speculative round alternates graph shapes (MTP verify up to 4 tokens per slot, ngram-mod verify up to 65, the MTP context's draft steps), which is where repeated warmup resets would cost eager launches.
- Upstream numbers: RTX 5090, Qwen3.8-27B Q4_K_M, `llama-batched-bench -npl 8`: +1.14% (95% CI +0.44 to +1.84%); no significant change on GB10/N1X.
- Expected for us: unknown, needs A/B; likely 0-2% decode. First count `CUDA graph warmup reset` debug lines in a production-like run; if they are rare, drop it. Also confirm the startup device lines report VMM in the production environment (the bench sets `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` in one mode); without VMM on every device the new path never fires.
- Overlap: none with carried patches (CUDA graph bookkeeping only).
- To measure: `micro,decode,parallel` suites, master vs branch. No kernel or numeric change, so no `test-backend-ops` or KLD.
- 2026-10-12: applied head `f69225ed3e9221f014997365b652cbddc76cba4f` on `feat/scout-adoptions`; committed 2026-10-13 as `7ffbd6a71`. Initial warmup, topology-change reset and non-VMM fallback are preserved. CUDA compilation, reset frequency, VMM confirmation and target-GPU A/B remain pending. The three PR changes are separate commits for isolated measurements; the branch-tip A/B alone cannot attribute gains to an individual patch. Permanent retention still requires target-GPU results.
- 2026-10-19 scout: still open; the head is now `d29d23401af6` (one commit, 2026-10-13). Its net diff matches our copy except that upstream master now logs `CUDA graph warmup reset` only with `GGML_CUDA_GRAPH_DEBUG=1`, so set it when counting resets. Production sets `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`; confirm the devices still report VMM with it.

### 10. Reproduce long-context recall and parallel MTP acceptance risks (upstream #27756 / #27572) - in progress

- Both are open bug reports, not fixes to cherry-pick. User approved reproducible checks while the three selected PR changes are prepared; no speculative engine fix is applied.
- `scripts/fork/server-risk-checks.py recall` uses exact token-array prompt depths (96000, 96519, 100000, 120000, 140000), repeats a short corpus rather than silently sending shorter prompts, and checks needle recall and silent EOS. The scattered depths are necessary because upstream's reported failures are not monotonic. Use a slot large enough for the deepest prompt plus generation; run original GGUF first and repeat without speculation.
- `parallel` pins two concurrent multi-ubatch requests to slots 0 and 1 for three rounds, with greedy raw completions and no prompt reuse. It reports accepted/draft counts for each slot; zero acceptance is flagged only with at least eight generated and eight drafted tokens. Use MTP alone, `-np 2`, `-ub 512`, `--slots` and an idle server. Request/worker errors and insufficient drafting fail explicitly rather than looking like a pass.
- The probes only detect signatures, not root causes; a missing needle can also reflect the output limit, and a short passing run cannot exclude a race. Upstream #27572 links scheduler fix #27311, which remains outside this adoption scope.
- Usage and target-GPU A/B commands are in `scripts/fork/README.md`. JSON summaries omit response text. Target reproduction results are pending.
- Probes, focused tests and validation instructions committed 2026-10-13 as `a87c8768c`.
- Local validation: Mac Release build succeeded; `ctest --test-dir build-check -L main --output-on-failure -j 4` passed 54/55, including server components, state save/load and MTP ubatch sync. The unrelated vocabulary-repo test fails with macOS Bash's unsupported `globstar` and GGUF files containing Git LFS pointers. Four focused Python probe tests and the project Python type checker pass. This does not compile or validate CUDA.
- 2026-10-19 scout: both issues still open, no linked fix. Still relevant; target results still pending.

### 13. Smaller draft-context ubatch for VRAM (upstream #30459, merged option) - todo

- `--spec-draft-n-ubatch N` (env `LLAMA_ARG_SPEC_DRAFT_N_UBATCH`, in master since 2026-10-14) sets the draft context's physical batch size; the default 0 follows `-ub 512`. Only `common_base_params_to_speculative` changes, so it is a launch flag, not a code carry.
- Why it applies: draft decode feeds the MTP context at most 4 tokens per slot, but its compute buffer is reserved for 512 tokens, including draft logits (49k rows with the d2t copy, 248k without). The 12 GB card under `-ts 15,13` is our ceiling, so whatever this frees can go to a larger `-c` / `--kv-unified-per-slot`.
- Cost: MTP prompt catch-up is split into more ubatches (`llama_decode` chunks by the draft `n_ubatch`), and each one is serialized by carried #26827. That costs prefill time, not decode.
- Expected gain: unknown until measured. Read the draft context's `compute buffer size` lines at startup for 512 vs 64 / 32. The target KV is about 26 KiB per token (16 layers x 4 KV heads x 256, q8_0 K + q4_0 V), so every 100 MiB freed is about 3.9k more pool tokens.
- To measure: startup buffer lines and `nvidia-smi` per GPU; `long-context,cache` suites (TTFT at 128k/155k) and `decode,parallel` with `--server-extra="--spec-draft-n-ubatch 64"` vs default. Check MTP acceptance as well (it should be unchanged). No numeric change, so no KLD.

### 14. FA vec shared-memory WAR race fix (upstream #30573) - in progress (ba5a7d20d, CUDA build and A/B pending)

- `flash_attn_ext_vec` reuses the shared KQ buffer across KV iterations with no barrier before the next write; +3 lines add `ggml_cuda_syncwarp()` at the end of the loop. Compute-sanitizer reports 8M WAR hazards at hsk=256 before the fix and none after (RTX 3090). No wrong output has been observed.
- Applies: the vec kernel is our decode/verify FA path (D = 256, q8_0 K / q4_0 V), and it matters more as context grows. `fattn-vec.cuh` has no fork changes; the patch applies cleanly.
- Expected gain: correctness only; a warp barrier per KV tile should cost under 1%.
- To measure: `test-backend-ops -o FLASH_ATTN_EXT` on both GPUs, `test-backend-ops perf -o FLASH_ATTN_EXT`, then `decode,long-context` A/B. No numeric change expected, so no KLD.

### 15. Vectorized MMQ activation tile copy (upstream #30493) - in progress (e473cc6b5, CUDA build and A/B pending)

- Copies MMQ activation tiles global -> shared 16 bytes at a time instead of 4 (+24/-8, `mmq.cuh` only); outputs are byte-identical.
- Upstream (RTX 4090, Ada, a 99 KB shared-memory class like sm_120): Qwen3.8-27B UD-Q4_K_XL pp512 2984.8 -> 3057.3 (+2.4%), pp4096 +2.6%; tg unchanged.
- Applies: Q4_K/Q6_K MMQ prefill (`-ub 512`), and ngram-mod verify batches above the MMVQ limit. Applies cleanly. Check that the fused #28702 gate/up kernel goes through the same tile loader; if it does, it also benefits.
- Expected gain: about +1-2% pp end to end (MMQ is most of prefill).
- To measure: `test-backend-ops -o MUL_MAT,MUL_MAT_VEC_FUSION` on both GPUs; `micro,batched,long-context` A/B.
- 2026-10-19: the fused #28702 kernel goes through the same `mul_mat_q_process_tile` loop (the only y-tile copy in `mmq.cuh`), so it is covered. Upstream turned the PR back into a draft on 2026-10-18: on a 4090 the author found kernel regressions of -8% (Q5_K 28672/8192/128) and -10% (Q4_K 36864/4608/1024), and JohannesGaessler said the copy width has to become part of the kernel configuration. Our `ffn_down` (K = 17408, N = 512) is in that range: also compare `test-backend-ops perf -o MUL_MAT` master vs branch, and drop the commit unless pp wins end to end.

### 16. Merge small KV range reads on prompt-cache save (upstream #30694) - in progress (7b0bcc943, CPU test-llama-context passes; CUDA A/B pending)

- With a unified KV cache, slots that decoded together have interleaved cells, so `llama_io_write_host` issues one blocking `ggml_backend_tensor_get` per cell, per layer, for K and V. It now merges nearby small ranges (< 64 KiB, at most 8x overread + 1 MiB) into one read (+31/-3, `llama-context.cpp`, applies cleanly). Fixes #30252.
- Upstream (RTX 3090, `-np 8 -kvu`): interleaved save 194-258 -> 50-71 ms; contiguous 8.6k-token save unchanged.
- Applies: `-np 2 --kv-unified` with `--cache-ram` and idle-slot saves. Saves block the server loop, so both slots stall. Under `-sm tensor` the KV tensors are meta tensors (not host buffers), so the merged path is taken; confirm meta `get_tensor` handles a range spanning many cells.
- Expected gain: a shorter stall when a slot is saved after the two slots decoded together. Little effect on long prefills, whose cells are contiguous per ubatch.
- To measure: `cache,parallel` suites; the server log's prompt-cache save timing after a two-slot decode; greedy output after restore must match master. `test-llama-context` `frag`/`cp_h_s`/`cp_d_s` cases on CUDA.

### Result of items 14-16 together (branch `feat/scout-adoptions-10-19`, 2026-10-21)

- Target A/B, fork master vs branch, production mode, one run each. `test-backend-ops perf -o MUL_MAT` was run master vs branch with no failures (the timings were not recorded here).
  | suite | master | branch | delta |
  | --- | --- | --- | --- |
  | micro pp4096 d0 / d32768 (ub512) | 1627.0 / 1313.4 | 1653.7 / 1323.6 | +1.6% / +0.8% |
  | micro tg128 d0 / d32768 (ub512) | 53.73 / 47.47 | 54.54 / 48.07 | +1.5% / +1.3% |
  | batched npl1 / npl2 / npl4 tg | 53.31 / 98.49 / 161.31 | 54.17 / 100.22 / 164.19 | +1.6..1.8% |
  | cache multiturn0 / multiturn1 TTFT s | 0.54 / 0.53 | 0.39 / 0.39 | -28% / -27% (prompt_n identical) |
  | decode greedy edit / write / prose tg | 73.92 / 69.76 / 66.55 | 82.47 / 75.78 / 67.80 | +11.6 / +8.6 / +1.9% |
  | decode greedy accept edit / write / prose | 0.40 / 0.34 / 0.31 | 0.47 / 0.39 / 0.31 | |
  | decode probabilistic edit / write / prose tg | 88.96 / 84.91 / 81.06 | 92.91 / 88.42 / 83.30 | +4.4 / +4.1 / +2.8% |
  | parallel np1 / np3 aggregate | 64.26 / 114.15 | 66.93 / 118.65 | +4.2 / +3.9% |
- Reading: `tg128` in micro moved +1.5% although no patch touches MMVQ decode at d0, so about 1.5% is likely a run-to-run offset; the pp gain attributable to #30493 is within that. Repeat micro in reverse order before keeping #30493 permanently. The multi-turn TTFT drop with identical re-processed tokens fits #30694 (idle-slot saves no longer stall the next request). Greedy acceptance changed (edit 0.40 -> 0.47), so greedy outputs differ between the builds; the greedy tg gains follow acceptance, not kernel speed. Of the four changes, only the FA vec race fix (#30573) can change results (#30493 is byte-identical upstream, #30694 and the revert do not touch numerics), which suggests the race did affect attention output on sm_120. Check with a same-build greedy repeat, and KLD vs master.

### 17. FA verify batches convert the whole quantized KV cache to f16 (upstream issue #29935, PR #30202) - in progress (experiment `9cc4e371a`, branch `feat/fa-vec-verify`)

- `ggml_cuda_get_best_fattn_kernel` (sm_120, quantized K/V) takes the vec kernel only for `Q->ne[1] <= 2`. Our MTP verify is 4 tokens per slot, and with `-np 2 --kv-unified` both slots share one stream, so verify runs `Q->ne[1]` up to 8 and goes to the MMA kernel. `launch_fattn` then converts all of K and V (`ggml_nelements`) to f16 on every FA call. Per layer and step that reads q8_0 + q4_0, writes f16 and reads it back: about 6x the KV bytes the vec kernel reads.
- At long context this is likely the main source of the decode slope (a rough estimate: at ~150k cells, about 12 GB of extra traffic per step per GPU across the 16 attention layers). It is the cost that a longer context adds. #29935 measured q8_0 decaying faster than f16 KV on 2x 3080 `-sm tensor` with MTP3 for this reason.
- Fix path: #30202 (am17an PoC) dequantizes q8_0/q4_0 on the fly in the MMA kernel for 1-8 token batches; +5-12% at 32k depth on an RTX PRO 6000 (sm_120), more expected at depth. It is gated on `K->type == V->type`, so our q8_0/q4_0 falls back. Two options: (a) port #30202 and extend it to mixed K/V types (local CUDA work, long carry), or (b) A/B `-ctk q4_0 -ctv q4_0` (same type, so #30202 applies, and KV shrinks about 1/3, to about 18 KiB/token) with KLD, since K quality is the risk (rotation is already on).
- Memory side (2026-10-21): the f16 copy lives in the FA node's own allocation. `ggml_cuda_flash_attn_ext_get_alloc_size` adds `ggml_nelements(K) + ggml_nelements(V)` halves whenever the chosen kernel is MMA/TILE. At reserve time the graph uses the full cache (`n_kv` = 262144) and a 512-token ubatch (MMA), so each compute buffer that holds an FA node carries about 1 GiB of scratch (4 KV heads x 256 x 262144 x 2 B, for K and V). Under `-sm tensor` every GPU reserves it at the full head count (#30317), and the MTP draft context reserves its own copy, because its FA also sees a 262144-cell cache. The scratch is sized by `n_kv`, not the ubatch, so `--spec-draft-n-ubatch` does not shrink it unless the draft ubatch is <= 2 (the vec kernel needs no scratch). It grows linearly with `-c`: after the KV itself, it is the largest memory cost of a longer context. An on-the-fly dequantizing MMA path for all batch sizes would remove it entirely; #30317-style per-device sizing halves it per GPU.
- Measure first, no code: `llama-bench -sm tensor -ts 15/13 -mg 1 -ngl 999 -fa 1 -ctk q8_0 -ctv q4_0 -p 8 -ub 8 -n 0 -d 0,32768,131072` vs `-p 2 -ub 2`, both per token. If the 8-token step grows with depth much faster than the 2-token step, the conversion is confirmed.
- 2026-10-21 experiment, before any #30202 port: the vec kernel already reads the quantized cache for any batch size (column blocks of 2, guarded), so `GGML_CUDA_FA_VEC_MAX_COLS=N` (default 2, i.e. unchanged) sends quantized batches of up to N tokens to it on Ada and newer. `get_alloc_size` follows the same selection. Trade-off: no whole-cache conversion, but the vec kernel has no GQA grouping, so each KV head is read once per Q head (6 with GQA 6) and per pair of columns (4 passes at 8 tokens); at long context that can still be less traffic than convert + MMA, but not certainly. Measure with `llama-bench -p 8 -ub 8 -n 0 -d 0,32768,131072` and `-p 4 -ub 4` with the variable unset vs `=8`, then `decode,long-context,parallel`. Correctness: `GGML_CUDA_FA_VEC_MAX_COLS=8 test-backend-ops -o FLASH_ATTN_EXT` on both GPUs. If vec wins only at depth, a depth-dependent threshold is the next step; if it loses, go to #30202 with mixed K/V types.

### 18. Per-device FA K/V scratch under -sm tensor (upstream issue #30317, local) - in progress (`b8eceb1e4`, branch `feat/meta-fa-scratch-per-device`)

- `ggml_backend_meta_buffer_type_get_alloc_size` sized every compute tensor at its full multi-device shape, so the FA f16 K/V copies (item 17, about 1 GiB per FA compute buffer at 262144 cells) were reserved for all 4 KV heads on each GPU. The reporter of #30317 (4x 5060 Ti, Qwen3.8-27B, 262k, MTP) cut the main compute buffer from 1736 to 874 MiB per device with a general fix, but there is no PR. TheBlueMatt's commit 39ddae04c (no PR) scales every tensor's full size by the largest device share; that can drop backend padding (CUDA pads the last row of quantized tensors), and its pointer-keyed memo is cleared only in `alloc_buffer`, so a later reserve pass with recycled tensor pointers can read stale states.
- Local version: only FLASH_ATTN_EXT. The split state of K and V (a permute of a view of the allocated cache) is probed through the existing per-op switch, also before gallocr has initialized the views: no cache entry, only meta or unallocated sources, depth limited to 8, anything else keeps the full size. Each device's K/V slice uses the `init_tensor` formula and is sized by that device's buffer type; Q and the output keep their full shape (they can only overestimate). FA nodes without K/V copies (vec decode) return before probing. `GGML_META_FA_SCRATCH_FULL=1` restores the full size on the same build.
- Expected: with the 4 KV heads split 2/2, about 0.5 GiB less per GPU in the target compute buffer and again in the MTP draft compute buffer at 262144 cells, i.e. roughly 1 GiB per GPU, or about 70k more pool tokens at about 14 KiB per token per GPU (target + draft KV). Exact numbers depend on the head split and on whether the FA node sets each buffer's peak.
- Local checks: `test-meta-fa-alloc` (new, CPU devices wrapped with a buffer type that reserves the CUDA copies): per-device size with an uneven 1/3 head split, q8_0 K and q4_0 V, unchanged after allocation, opt-out, mirrored K/V, FA output identical to one device. `test-backend-sampler-tensor`, `test-alloc`, `test-llama-context` pass. Probe cost 2.7 us per FA node and call on CPU.
- To measure: startup `compute buffer size` lines per CUDA device for target and draft, with and without `GGML_META_FA_SCRATCH_FULL=1`; then `micro,decode,parallel,long-context` to confirm no speed change; run once under `compute-sanitizer --tool memcheck` on a short prompt (an under-sized reservation shows up as an out-of-bounds write). Then spend the freed memory on `-c` / `--kv-unified-per-slot`.

### 19. -sm layer vs -sm tensor for qwen4exp (local) - done, numbers to be recorded

- Referenced from AGENTS.md (Fork Policy): on this box -sm layer beats -sm tensor for qwen4exp because the Gen4 x4 link makes per-layer cross-GPU reductions expensive. The A/B numbers were not recorded here; add them on the next rerun.

### 20. QSA sparse FA decode for quantized KV (upstream #33682, issue #33776) - done (branch `feat/qsa-sparse-fa`)

- Upstream #33682 (head f61908cefa2d) enables sparse FA decode for the QSA layers when both K and V have a row converter; it adds q8_0 only. Local follow-ups add q4_0 and q5_1 row converters (generic per-element dequantize over the listed rows; q4_0 blocks are 18 B so the int-load q8_0 kernel does not apply) and sparse-hint FLASH_ATTN_EXT cases for q8_0/q8_0, q8_0/q4_0 and q5_1/q4_0.
- Production KV stays q5_1 K / q4_0 V. A q8_0 K was tried first: KLD vs an f16 cache (512 ctx, 32 chunks) was the same, 0.0274 +- 0.0011 for q8_0/q4_0 vs 0.0270 +- 0.0009 for q5_1/q4_0, and the dense verify path was 8-10% slower in the server suites (more K bytes to convert), so the q5_1 converter replaced that plan.
- Production needs `LLAMA_KV_ROWS_DISABLE=1`: with `--kv-unified` the server uses upstream's kv_rows FA path (#29510), and the sparse gate requires no kv_rows (`dst->src[5] == nullptr`). On master alone, kv_rows off at -np 1 was a gain: decode +1.8..3.0%, np1 +5.6% aggregate / +6.2% per request, np2 +4.9..6.7% (one run each, all metrics the same direction).
- Sparse gate: context >= max(4096, 2 x min(Q, 8) x n_kv_max), so single-token decode goes sparse from ~16k, MTP verify (4 tokens) later, ngram verify (up to 65 tokens) only at very long context; the short-prompt decode/parallel suites never reach it (hence `--decode-ctx`).
- Target A/B (2x sm_120, -sm layer --fit, UD-Q4_K_M d2t copy, q5_1/q4_0):
  | llama-bench tg128 | d0 | d16384 | d32768 | d65536 | d131072 |
  | --- | --- | --- | --- | --- | --- |
  | master | 118.68 | 105.17 | 93.80 | 77.16 | 57.70 |
  | branch | 120.62 | 117.14 | 117.20 | 109.98 | 98.06 |
  | delta | +1.6% | +11.4% | +24.9% | +42.5% | +69.9% |
- Server decode at 97k context (`--production --decode-ctx 100000`, kv_rows off both sides): greedy edit / write / prose 72.75 / 60.67 / 50.02 -> 88.40 / 82.17 / 71.64 t/s (+21.5 / +35.4 / +43.2%); probabilistic 55.12 / 53.97 / 52.28 -> 71.79 / 67.89 / 61.67 (+30.2 / +25.8 / +18.0%); MTP acceptance unchanged within noise.
- Correctness: test-backend-ops FLASH_ATTN_EXT all OK on CUDA0 and CUDA1, including the new quantized sparse cases. Greedy outputs at 97k differ from dense in all 9 responses (reasoning in all, content in prose): summation order changes and long greedy runs diverge; acceptance held. A long-context KLD (dense vs sparse, -c 32768 -ub 1) was not run; the user accepted the change without it. Run it if long-context quality looks off.
- Builds need `q5_1-q4_0` in `GGML_CUDA_FA_QUANTS` (as before). The kv_rows path also uses the new row converters, but production turns kv_rows off.

### 21. Fused GDN conv state and prologue chains (upstream #33868) - todo

- Open upstream PR #33868 (+1043/-16, CHANGES_REQUESTED for a HIP compile error only). It fuses the GDN conv state and prologue chains. It matches by op pattern, so it fires on qwen4exp: conv chain (CONCAT + state store + SSM_CONV + SILU, d_conv 4, up to 32 tokens) and the prologue (q/k RMS_NORM + SCALE, softplus gate, beta sigmoid) folded into the gated_delta_net kernel (S_v 128). Confirm ssm_d_state == 128 and ssm_d_conv == 4 in the startup log.
- Our shapes: decode and MTP verify get both fusions; ngram verify of 33-65 tokens gets the prologue only; chunked prefill (n_tokens >= 128) untouched. Under rs_replay qwen4exp has K == 1, so the prologue's K > 1 rejection does not apply.
- Upstream (RTX PRO 6000 Blackwell, Qwen Q4_K_M): tg128 204.5 -> 211.4 (+3.3%), MTP ~+4%, 210 fewer kernels per token. Our estimate +2-5% (0.4-0.6 ms per step), unproven.
- Carry cost medium: conflicts in `gated_delta_net.cu/.cuh` with #26001, local snapshots/replay, #22587 and #29187; the prologue branch must sit after our chunked and replay-scratch dispatch. `fusion.cu`, `ssm-conv.cu` and test-backend-ops merge clean. With #29187 enabled (default off) the prologue will not match.
- Checks: test-backend-ops SSM_CONV_STATE, GDN_PROLOGUE, GATED_DELTA_NET, GATED_DELTA_NET_CACHE_FUSION, SSM_CONV on CUDA0 and CUDA1; KLD vs master under -sm layer (our replay and chunked-after-replay paths are not in upstream's matrix); suites micro,decode,parallel plus --greedy-check.

### 22. MTP draft context without pipeline parallelism (upstream #33767) - dropped (no effect in our config)

- Result (2026-12-06): pipeline parallelism needs `!model.has_tensor_overrides()`, and `--fit` places experts on the CPU by writing tensor buffer overrides (`llama-model.cpp:1576` counts those too). At our context sizes fit spills, so PP is already off for both contexts and the patch changes nothing. The A/B at -c 150000 (decode at 97k, parallel, cache) was within noise for that reason (np1 +3.3%, np2 +2.7%, decode -0.5..+0.2%). Production also builds with `GGML_SCHED_MAX_COPIES=2`, which halves any PP saving. Branch `feat/mtp-draft-no-pp` deleted. Revisit only if a config runs fully on GPU with PP on.

- 2-line gate in `llama-context.cpp` (adds ctx_type != MTP to the PP condition at :562-568). Our target and the MTP ctx both pass the PP gate today (2 GPUs, -sm layer, offload all, no tensor overrides) unless --fit adds overrides. Upstream (2x RTX 5060 Ti, -sm layer): MTP compute buffer 467 -> 295 MiB (-170 MiB) on the MTP device; their pp +38% at 24K is from noisy baselines, do not assume.
- Pairs with #33816 (watch): its fit change counts the MTP hidden-state device buffer (+61/-14, `common/fit.cpp`). Carry it together with #33767 if our fit margin is under ~300 MiB. Revisit #33816 at first-prompt OOM or when it merges.
- Merge-tree clean; shares `llama-context.cpp` with #26827, d2t and mirrored-d2t patches; no review yet.
- A/B: confirm "pipeline parallelism enabled" only for the target ctx and n_copies drop in sched_reserve log; nvidia-smi after a 100k prompt (expect ~-170 MiB); suites decode,parallel 5 repeats alternating; temp-0 draft accepted counts identical; test-llama-context.

### 23. force_tiling for NVIDIA MoE MMQ (upstream #33351) - todo

- Low priority. 1-line change: force_tiling for NVIDIA MUL_MAT_ID MMQ (mmq.cuh:1563, merge clean, different hunk from #30493).
- At ub 512 our ntiles_dst ~1000 >> 2*nsm so the gate always fires, but stock stream-k already skips fixup at >= 90% tile efficiency, so expect 0-1.5% pp.
- Upstream: Thor (20 SMs) pp512 +1.5% on a Q4_K_M 35B-A3B.
- A/B: test-backend-ops MUL_MAT_ID + perf; suites micro,batched, 3+ repeats alternating; ignore < 2%.

## Considered, not now

- #29208 clamp the draft context to n_ctx_train with --kv-unified - dropped: no effect with our `-c 262144` (n_ctx_seq == n_ctx_train already), and it shrinks the draft KV below the target's in two cases: non-unified `-np N` (draft gets n_ctx/N split N ways) and unified pools above n_ctx_train (slots together can outgrow the clamped draft pool).
- #29948 interleaved gate/up + GLU MMQ - the design am17an asked for as an alternative to carried #28702. Q4_K_M on GB10 +7.1% vs +9.7% for #28702 (-2.5%), RTX 5090 +2.8%: no gain for us, but the likely replacement. When it merges the sync conflicts with our #28702 copy in 4 files: drop #28702, keep the meta-backend part of the local alloc-dep commit (CUDA `graph_optimize` never sees the meta graph under -sm tensor; #29948 already matches both node orders), re-run `test-backend-ops -o MUL_MAT_VEC_FUSION` and a pp A/B. Our #28702 copy stays at its 09-22 Q4_K-only form: the later upstream commits are the stock-MMQ rewrite, an op-offload weight-lifetime fix and SWIGLU_OAI handling, none of which apply to us.
- #30141 / #28333 MTP hidden state across restores - our MTP drafter has no `get_state`/`set_state`, so `pending_h` is stale after a checkpoint restore (nearly every automation request) and at sequence start. Costs one draft-KV row per request, no output change, but greedy output can depend on the previous request, which muddies greedy hash A/Bs (#6). Revisit when either gets review, or adopt #30141 if A/B hashes get noisy.
- #27173 MTP chain drafting + meta/scheduler host-overhead bundle (+1081/-124) - measured on Qwen3.8-27B, 2x RTX 5090, -sm tensor (+12.8% mixed at n-max 5 vs 3, temp 0); am17an asked for one PR per change, not split yet; a V100 report saw a 3.4x regression from the chain path. Perf-research seeds: per-batch-size scheduler plan pool (`LLAMA_SCHED_POOL`), memoized meta split state, allreduce per-chunk sync removal; the output-head mirror costs VRAM the 12 GB card does not have.
- #30202 FA MMA with on-the-fly q4_0/q8_0 K/V (am17an PoC, 1-8 token batches) - gated on `K->type == V->type`; our q8_0 K / q4_0 V falls back. Revisit if it accepts mixed K/V types.
- #30137 ref-counted checkpoints - alternative to carried #27451; swap if it merges instead, keeping our in-place resize of unshared buffers.
- #24891 checkpoint invalidation after tool turns - automated review flagged unsafe abort-to-warning downgrades and position vs token-count comparisons; upstream has reworked the erase logic since. Revisit after maintainer review; first check our logs for `erased invalidated context checkpoint` on multi-turn tool requests.

- #29510 `flash_attn_ext_rows` for unified KV (am17an): each sequence attends only to its own cells instead of the whole unified pool under a mask. Qwen3.8-27B Q8_0, 4 x 100k, RTX Pro 6000: pp 1106 -> 2778 t/s, tg 90 -> 102. This is the fix for our `-np 2 --kv-unified` long-context cost: today a short slot's FA pays for the other slot's cells, so growing the shared pool slows both. Blocked: CUDA sends `kv_rows` only to the MMA f16 kernel (`ggml_cuda_get_best_fattn_kernel`), and `launch_fattn` converts all of K/V (`ggml_nelements(K)`) to f16 for quantized caches, so our q8_0/q4_0 decode would dequantize the full extent on every FA call. The meta backend's `handle_flash_attn_ext` ignores `src[5]` (it would likely be mirrored; untested). Revisit when the vec kernel or a quantized-K/V MMA path (#30202) reads `kv_rows`; perf-research seed meanwhile.
- #30311 recurrent rollback guard (per-cell valid depth) - consistent with our chunked-GDN snapshots; likely to merge as the guardrail from item 7. Check at the sync that `n_rs` is set for chunked-prefix ubatches too (our K - 1 tail snapshots).
- #30745 checkpoint at the end of the last user message, superseding earlier ones - conflicts with #25592 and the local periodic checkpoints in `create_checkpoint`; for us it saves at most about n_ubatch tokens of replay per turn. Revisit after review.
- #30196 `llama_get_outputs` (one sync for verify outputs) - +8.7% measured only with DFlash; applies cleanly. Revisit after review, or if a profile shows per-slot verify syncs.
- #27148 / #27624 RAM prompt cache restoring an unrelated conversation into a slot - reproduced with `-np 2`, `--kv-unified`, MTP and Qwen3.8-27B, i.e. our config. Fix candidate #27624 (clear LRU-selected slots, distinguish no-match from restore) is stale and does not apply over carried #28992. Mitigation upstream: `--no-cache-idle-slots --cache-ram 0` (costly for us). Add a contamination check (two unrelated sequential prompts, unique markers) to `scripts/fork/server-risk-checks.py` before deciding.
- #30276 decode collapses 5-10x at large `-c` / `-np` (sm_120, 16 GB) - the diagnosis is buffers silently spilling to system memory. Production sets `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`, which turns an OOM into that spill, so when raising `-c` check per-GPU `nvidia-smi` headroom and run once without the variable to get a hard failure.
- #28877 `misaligned address` in unary sigmoid on sm_120 with PDL, concurrent long prompts, `-np 2 --kv-unified` - load-dependent, no fix; workaround `GGML_CUDA_PDL=0`. If we ever see it, that is the first knob.
- #30511 re-run target warmup after MTP enables nextn extraction - only moves a one-time re-reserve off the first request after start; low value for a long-running server.
- #27248 q5 K cache - dropped: keep q8_0 K. Closed upstream 2026-10-06.
- #27210 adaptive MTP draft depth - wants `--spec-draft-n-max 12`, i.e. 13 recurrent snapshots per slot in VRAM; at temp 1.0 deep drafts rarely pay off and ngram-mod covers long bursts.
- #24785 recurrent shrink/expand for the prompt cache - overlaps with #25592, which we carry.
- #30592 qwen4exp nextn/MTP kpool fixes (draft since Oct) - our MTP runs; revisit on a kpool set_input crash or merge.
- #30815 QSA prefill chunking prototype - numeric change, large ub only; revisit if merged with KLD.
- #33885 PLE history across M-RoPE ubatches - only image prompts split by -ub; revisit if image requests misbehave.
- #33913 F8_E4M3 lightning indexer K - only if our indexer cache becomes F8; revisit then.
- #31037 / #31031 MTP trimmed head / static draft vocab - overlap our carried d2t trim; revisit when one merges (then drop or rebase our trim).
- #31643 / #31278 / #33816 --fit and the MTP draft context - revisit if --fit placement or first-prompt OOM looks off.
- #33352 ngram-suffix drafter - compare with our ngram-mod table before testing; revisit when we test it.
- #33586 verify drafts on the backend with backend sampling - touches our mirrored d2t sampling; revisit when it merges.
- #33011 top-k MoE fusion op list reuse (draft, stacked on #32943) - revisit when it merges.
- #31802 fused q8_0/q4_0/f8 KV dequant in MMA FA (draft) - our K q5_1 is not covered; revisit when it accepts q5_1 or merges.
- #30797 FP16 MMA for the Q4_K/Q5_K J128 min correction - dense matmuls only (our MoE tiles are narrow), not bit-exact (needs KLD), overlaps #30493 files, 4090 numbers only; revisit on maintainer approval, sm_120 numbers, or a profile with dense Q4_K MMQ > ~15% of the step.
- #33749 skip GDN MMA prefill when keep_rs - not reachable for us (qwen4exp uses rs_replay with K == 1; our chunked kernel dispatches first); revisit when it merges (arrives with the sync) or n_rs_seq > 0 on an arch outside the rs_replay list.
- #33819 CUDA TOP_K fast paths - hits the QSA select only at short context (small n_pool) and on 1-row steps; est. ~0.5-1.5% at short context, ~0 at our usual depths; revisit when it merges (arrives with the sync) or a profile shows TOP_K is a visible share.
- #33873 QSA lightning indexer bypass at short context (draft) - headline +26% is CPU (no fused TOP_K_MASK); our contexts are well past top_k, so gain ~0; revisit when undrafted and a short-context share appears in our workload.
- #33776 QSA decode with q4_0 KV (issue, exactly our case) - watch; revisit when a PR adds q4_0/q5_1 row converters or vec-over-rows on CUDA.
- #32159 / #31333 MMVQ one-column MUL_MAT_ID store past the expert rows - unreachable on sm_120 (1 row per block, our expert rows are even); prefer #32159 when it merges (arrives with a sync); revisit if we add Turing/Orin/GB10 devices or an odd-row model.
- #33007 TOP_K_ROWS op - dropped: new op on a draft stacked on #32520, +6.7% at 131k on another model; maintainer says the gain is too small for a new op.
- #28699 k-pool change - dropped: superseded by the incremental k-pool cache in master (#29751, #32519).
- Risk: #33673 illegal memory access with draft-mtp depth >= 2 on qwen4exp (one report 7/29 crashes at -np 1 depth 3; depth 1 clean); no fix yet; if it shows up in production logs, drop to --spec-draft-n-max 1 meanwhile; revisit when a fix PR lands or it appears in our logs.
- Risk: #33871 illegal memory access around 18-20k prefill with -fa on; no fix yet; revisit when a fix PR lands or it appears in our logs.
- Risk: #33751 greedy output depends on the prompt batch/checkpoint split; no fix yet; revisit when a fix PR lands.
- Seed: #33229 multi-bucket CUDA graphs (b=1..8) for MTP verify; revisit when a perf-research pass runs.
- Seed: #33910 separate -md MTP GGUF drafting ~30% faster than the built-in head (Pascal, --cpu-moe); revisit when a perf-research pass runs.
- Seed: #33832 MTP depth 1 beat depth 3 on Metal - A/B `--spec-draft-n-max 1` vs 3 here; revisit when that A/B runs.
- Option: GGML_CUDA_GRAPH_CHUNK_SIZE (#30804, default 512 nodes per CUDA graph chunk, 0 = whole graph): already on; optional A/B of 0/256/512 with suites micro,decode; revisit when a perf-research pass runs.

## Implemented

### 1. Cheaper MTP draft head via a trimmed draft vocabulary (upstream #29143 + local) - done (opt-in: needs the d2t model copy)

- Each MTP draft token runs the full-vocab LM head (`src/models/qwen35.cpp`, `graph_mtp`), about 248k rows, around 3 times per round. The head is likely the largest part of a draft step (one transformer layer + head).
- #29143 (+90/-8, qwen35 only) adds `d2t` (draft-to-target) support: a head of `n_draft_vocab` rows whose logits are scattered onto a `-inf` full-vocab tensor.
- Local part: build the `d2t` map and the trimmed head from token frequencies (e.g. top 32k) out of the existing head, no training.
- Output is unchanged: the target verifies every token (also with #27694 rejection sampling, the draft probability of a trimmed token is 0). Cost: slightly lower acceptance on rare tokens.
- Expected: roughly 5-10% decode on MTP rounds if the head is 60%+ of a draft step. Profile one draft step first.
- Applied (branch `feat/mtp-ubatch-dvocab-cache`): #29143 only covers MTP sidecars (`mtp_only`), and Qwen3.x GGUFs have no `nextn.shared_head_head` (the draft uses `output.weight`), so a local commit loads `d2t` + a trimmed `nextn.shared_head_head` next to the trunk. `scripts/fork/mtp-d2t.py` writes the model copy (rows copied byte for byte from `output.weight`). Checked on a random fixture: kept logits match the full head exactly.
- Estimate: at n_embd 5120, a Q6_K head of 248k rows is ~1 GB read per draft token vs ~0.3 GB for the MTP block, so the head is ~75% of a draft step; 32k rows cut it to ~0.13 GB. Confirm with the A/B below.
- To measure: build the copy (`--n-draft 32768`, `--table` from the ngram-mod file), then A/B the same build on the original vs the d2t GGUF (decode + parallel suites); watch MTP acceptance, it should barely move.
- Result (same build, original vs d2t copy, `--n-draft 32768`, decode suite): tg +1.8 to +2.6% greedy, +1.9 to +5.2% probabilistic, i.e. about +2-5%. MTP acceptance -1 to -5% relative (e.g. greedy edit 0.44 -> 0.42), within a few hundredths and partly noise.
  | | tg base | tg d2t | accept base | accept d2t |
  | --- | --- | --- | --- | --- |
  | greedy edit / write / prose | 73.45 / 68.68 / 62.32 | 75.08 / 69.91 / 63.92 | 0.44 / 0.38 / 0.31 | 0.42 / 0.36 / 0.30 |
  | probabilistic edit / write / prose | 84.82 / 76.04 / 75.71 | 86.46 / 80.01 / 78.50 | 0.56 / 0.45 / 0.46 | 0.54 / 0.46 / 0.45 |
- Smaller than the 5-10% estimate: the draft steps are a small part of a round next to the 27B verify step, and the slightly lower acceptance gives some of it back.
- 2026-10-12 adoption update (committed 2026-10-13 as `91462c21d`): ported the remaining changes at upstream #29143 head `65487104bcd9209dfdf19c2eb443b9aa3db6b32b`: `ml.load_mtp` gates sidecar d2t loading in qwen35/qwen35moe; dflash's Markov scatter checks d2t type and size. The Qwen head-size checks were already carried. The local embedded trim is unchanged: it must still read the trimmed head size and call `create_tensor` with `mtp_flags` when MTP is disabled, because the loader checks tensor dimensions before honoring `TENSOR_SKIP`. Original/trimmed model checks on the target machine remain pending.
- `--n-draft 49152` (now the script default), same base run:
  | | tg base | tg d2t | accept base | accept d2t |
  | --- | --- | --- | --- | --- |
  | greedy edit / write / prose | 73.45 / 68.68 / 62.32 | 74.76 / 69.97 / 63.39 | 0.44 / 0.38 / 0.31 | 0.43 / 0.37 / 0.31 |
  | probabilistic edit / write / prose | 84.82 / 76.04 / 75.71 | 87.05 / 82.53 / 79.33 | 0.56 / 0.45 / 0.46 | 0.55 / 0.49 / 0.47 |
- 49152 vs 32768: greedy speed the same (within 0.5 t/s), greedy acceptance about halfway back to base (-2% vs -4% relative); probabilistic +2.6 / +8.5 / +4.8% vs +1.9 / +5.2 / +3.7%. Greedy is the clean signal (a trimmed draft can only lose accepted tokens there); the probabilistic acceptance above base (write 0.45 -> 0.49) cannot come from the trim and is sampling noise at temp 1.0, so read the probabilistic gains as roughly +3-5%.
- 2026-12-06 sync: upstream #29143 merged 2026-12-05 (04b24aa53), so our copy of it was dropped in this sync. The local embedded trim stays.

### 3. Serialize MTP multi-ubatch decode (upstream #26827) - done

- Stability. With MTP and tensor split on two GPUs, prefills of 100k+ tokens locked the whole host: MTP draft catch-up queued two graphs against the same KV cache without waiting.
- We run 150k tokens per slot, so this is reachable.
- Cost: possibly a small pp loss during MTP catch-up; measure with the `cache` suite.
- Applied (branch `feat/mtp-ubatch-dvocab-cache`). The upstream test uses the abort callback to see the ubatch boundary, which only the CPU backend calls per graph (Metal: capture mode only, CUDA: never); pinned the test model to CPU. Fails without the fix, passes with it.

### 4. ngram-mod: fingerprinted, persistent, corpus-primed table (local) - done, numbers pending

- The table has no keys (`common/ngram-mod.cpp`): a lookup that lands on another context's bucket returns a wrong draft, so the table is wiped at 25% occupancy.
- Store a 32-bit fingerprint of the context next to each entry. Collisions return nothing instead of a bad draft, the occupancy wipe can go, and full tables become usable (overwrite on collision instead of wipe). The table stays shared across all slots and chats; identical content from other chats still matches.
- Save the table on shutdown/sleep and load it on start, so what automations and chats have produced survives restarts.
- Prime it from a corpus (repos, automation transcripts rendered with the chat template), tokenized with the model's vocab.
- Target: repeated automations (same MCP calls, same ledger/report edits) draft long accepted runs from the first request after a restart.

### 5. Share checkpoint buffers in the prompt cache (upstream #27451) - done

- Saving a prompt to the RAM cache deep-copies every context checkpoint, so memory briefly doubles. With 150k-token slots and hybrid checkpoints this can hit `--cache-ram`, and a failed allocation silently cuts the limit to 40%.
- Shares the checkpoint buffers (refcounted) and handles `bad_alloc` for the whole entry. +56/-18.
- Applied (branch `feat/mtp-ubatch-dvocab-cache`), with a local fix: upstream allocates a fresh zeroed buffer for every checkpoint update, including the per-round speculative checkpoint (ngram drafts longer than n_rs_seq); an unshared buffer is now resized in place as before.
- Result (with #26827, `cache` suite, branch vs master build): prompt tokens re-processed identical (warm 18/16/17, multi-turn 26/22); cold TTFT 19.72 -> 19.89 s (+0.9%), multi-turn TTFT 0.52 -> 0.54 / 0.52 -> 0.52 s, single samples, noise. No regression. The suite does not reach the cases these fix (100k+ MTP prefills under -sm tensor; `--cache-ram` near its limit), so there is no gain to show either. Branch side ran on the d2t copy, which only changes draft steps.
- Later: #28092 `--cache-disk` (persistent prompt cache across restarts, +1706 lines); wait for it to settle upstream.

### 6. Cost-based ngram-mod / MTP routing (local) - done, experimental and shelved

- The fixed low-acceptance cooldown chooses based only on ngram acceptance, not the latency of a verification round and its checkpoint replay. With both speculators, ngram-mod is always tried before MTP.
- For the ngram-mod + MTP pair, estimate per-slot time per produced token from complete rounds (draft, verify and replay), using a 1/8-weight moving estimate and a 5% margin before choosing MTP; probe the other source every 32 rounds. A table miss still falls back to MTP. Other speculative configurations keep the old policy.
- Opt-in for the pair with `LLAMA_SPEC_COST_ROUTING=1`; unset or `0` uses the unchanged fixed ngram-first/cooldown policy. The per-request cost estimates and round counts are logged with slot timings when routing is enabled.
- Production baseline supplied before this change: probabilistic edit/write/prose 84.4/77.5/75.3 t/s with aggregate acceptance 0.54/0.46/0.45; `-np 1` 73.2 aggregate t/s, `-np 2` 109.0 aggregate t/s.
- First same-build A/B on the target GPUs (`spec-fixed` vs `spec-cost`): probabilistic edit 84.56 -> 85.27 t/s (+0.8%, acceptance 0.54 -> 0.55); write 77.73 -> 84.87 t/s (+9.2%, acceptance 0.46 -> 0.54); prose 75.57 -> 77.42 t/s (+2.4%, acceptance 0.45 -> 0.47). Parallel `-np 1` aggregate 73.33 -> 75.23 t/s (+2.6%); `-np 2` aggregate 109.09 -> 107.08 t/s (-1.8%) and per-request 59.48 -> 58.95 t/s (-0.9%). Repeat runs and check source-selection logs before treating small differences as reliable; output correctness and distribution still need validation.
- Repeat A/B: edit 85.62 -> 87.08 t/s (+1.7%); write 80.83 -> 80.50 t/s (-0.4%); prose 75.74 -> 77.41 t/s (+2.2%). Parallel `-np 1` 73.23 -> 75.43 t/s (+3.0%), `-np 2` 108.98 -> 106.72 t/s (-2.1%). The first write gain did not reproduce; the two-slot loss did.
- Greedy fixed-vs-cost output hashes matched only 1/3 edit, 1/3 write, 2/3 prose responses; greedy edit/write were ~9% slower under cost routing. A hash difference is not proof of incorrect tokens (the benchmark hashes the entire response, including reasoning), but this is not a passing correctness control. Cost-routing logs show only 0-2 successful ngram rounds versus ~277-325 MTP rounds per request; they do not distinguish skipped ngram attempts from table misses. The policy is opt-in pending diagnosis of output differences and source selection.
- Greedy repeat on the target GPUs: both fixed-vs-fixed and cost-vs-cost matched 3/3 per task (9/9 each), with throughput within 0.4%. Fixed-vs-cost again matched 1/3 edit, 1/3 write and 2/3 prose; only `reasoning_content` hashes differed. All 18 responses had empty visible content at the 768-token limit, so 3/3 matching content hashes do not validate answers. Add a bounded per-request reasoning budget and require a visible completed response before treating a greedy comparison as an answer check. The ~9% greedy edit/write slowdown remains repeatable.
- Greedy with a 128-token reasoning budget and 2048-token response limit: edit 180.63 -> 145.32 t/s (-19.5%), write 138.53 -> 120.77 (-12.8%), prose 86.74 -> 89.03 (+2.6%). Completed visible write answers matched 0/3 and prose answers 2/3 across policies; edit answers matched 1/3 but all six edit responses hit the output limit, so none is a complete answer comparison. The same-policy 9/9 control was on the earlier unbounded-reasoning run, not this bounded run; do not attribute these answer differences solely to routing without a same-policy repeat. Higher draft acceptance with cost routing did not offset the greedy edit/write slowdown. Keep routing opt-in; the result does not support enabling it for the two-slot production workload.
- Shelved: the implementation remains available behind `LLAMA_SPEC_COST_ROUTING=1` for diagnosis, but no further tuning is planned until a credible performance and completed-answer correctness case emerges.

### 11. Fused GDN alpha/beta projections (upstream ggml-org/llama.cpp#29187) - done (experimental, default off)

- Ported upstream head `e75c82b7750ce2163acacf3b41232f385c758135` as [4a8436e7f](https://github.com/benjigill/llama.cpp/commit/4a8436e7f) on branch `feat/gdn-alpha-beta-fusion`. Fuses the two projection matmuls, alpha bias/softplus/scale and beta sigmoid into one CUDA launch, without changing the GDN recurrent kernel, chunked prefix/tail path or snapshot/cache-copy fusion.
- Revisited for the current NVFP4 + embedded MTP d2t workload. Eligibility depends on the actual `ssm_alpha.weight` and `ssm_beta.weight` types, not the model's overall quantization: both must have the same BF16/F16/F32/Q8_0 type, share a contiguous F32 input, and produce at most 8 columns in total (tokens per sequence x sequences). Upstream's NVFP4 checkpoints use BF16 projections; confirm our GGUF does too. The d2t head is independent and stays unchanged.
- Correction to the old watch entry: the initial 8-16% estimate is obsolete. After ggml-org/llama.cpp#29633 (already in this fork as `9d3aba6b5`), upstream's 2026-10-05 RTX PRO 6000 Blackwell sweep shows about 1-4% on NVFP4 at microbatches 1-8; the measurements are `pp256` with tiny ubatches, not speculative-server decode. Our target A/B below shows no meaningful gain. Upstream is holding the PR in favor of generic auto-fusion, so assume a long-lived carry.
- CUDA-graph-only, NVIDIA Turing or newer, stream 0, with safe fallback for unsupported shapes/types, aliasing and concurrent regions. `--split-mode tensor` already splits both projection weights and the per-head bias/scale consistently; the matcher runs on each device's graph and requires no full-head-count assumption. Four-token MTP verification fits at `-np 2` (8 columns); long ngram verification uses the existing path. No additional persistent state or checkpoint buffers.
- Added upstream producer-fusion fixtures, including graph warmup, plus fork cases for rollback snapshots (`K=4`), multiple sequences, uneven local head counts, a 5120-wide projection and long-ngram fallback. Local CPU/reference checks cover fixture semantics only, not CUDA execution. On 2026-10-14, `cmake --build build-linux --target test-backend-ops llama-server llama-bench llama-perplexity -j 4` passed, and `build-linux/bin/test-backend-ops -b CPU -o GATED_DELTA_NET_AB_FUSION,GATED_DELTA_NET,GATED_DELTA_NET_CACHE_FUSION -j 4` passed 78/78 cases (16 producer-fusion fixtures). The target CUDA build ran the benchmarks below; neither the GPU op correctness results nor KLD results have been supplied, and actual fused-kernel activation is unconfirmed.
- Target NVFP4+d2t results supplied on 2026-10-14 (same build, fusion disabled -> enabled): small-ubatch `pp256` changed by -0.03/+0.02/-0.12/-0.26/+0.01% at ubatches 1/2/4/8/9; the micro suite changed by about -0.2..+0.1%. Probabilistic edit/write/prose decode was 84.87/81.75/77.60 -> 84.67/81.68/77.43 t/s (-0.2/-0.1/-0.2%), with acceptance unchanged at displayed precision (0.49/0.48/0.44). One-slot aggregate throughput was 72.75 -> 72.63 t/s (-0.2%); two-slot aggregate throughput was 103.78 -> 104.07 t/s (+0.3%). No demonstrated performance benefit or meaningful regression; enabling matching does not prove the kernel executed.
- Retained at the user's request as an experimental, default-off carry. With `GGML_CUDA_DISABLE_GDN_AB_FUSION` unset, the original unfused path runs. Only the exact value `0` opts in; `1`, empty or other values keep it off. No benchmark or production defaults enable it. Confirm activation and GPU numeric correctness before considering default-on behavior.
- On the target machine, stop any other GPU server first. Use the same NVFP4+d2t GGUF, mmproj and ngram table in both runs. `GGML_CUDA_DISABLE_GDN_AB_FUSION=1` disables only this fusion; `0` enables matching, so no separate baseline build is needed. The op checks below opt in explicitly. Other production settings remain unchanged.

```sh
cmake -S . -B build-gdn-ab -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA_FA_QUANTS=q8_0-q4_0 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON
cmake --build build-gdn-ab -j

GGML_CUDA_DISABLE_GDN_AB_FUSION=0 build-gdn-ab/bin/test-backend-ops -b CUDA0 -j 8 -o GATED_DELTA_NET_AB_FUSION,GATED_DELTA_NET,GATED_DELTA_NET_CACHE_FUSION
GGML_CUDA_DISABLE_GDN_AB_FUSION=0 build-gdn-ab/bin/test-backend-ops -b CUDA1 -j 8 -o GATED_DELTA_NET_AB_FUSION,GATED_DELTA_NET,GATED_DELTA_NET_CACHE_FUSION

GGML_CUDA_DISABLE_GDN_AB_FUSION=1 build-gdn-ab/bin/llama-bench -m '<model.gguf>' -sm tensor -ts 15/13 -mg 1 -ngl 999 -fa 1 -ctk q8_0 -ctv q4_0 -p 256 -n 0 -b 256 -ub 1,2,4,8,9 -r 5
GGML_CUDA_DISABLE_GDN_AB_FUSION=0 build-gdn-ab/bin/llama-bench -m '<model.gguf>' -sm tensor -ts 15/13 -mg 1 -ngl 999 -fa 1 -ctk q8_0 -ctv q4_0 -p 256 -n 0 -b 256 -ub 1,2,4,8,9 -r 5

GGML_CUDA_DISABLE_GDN_AB_FUSION=1 python3 scripts/fork/bench_qwen38.py run --bin build-gdn-ab/bin --label gdn-ab-off --model '<model.gguf>' --mmproj '<mmproj.gguf>' --production --ngram-table '<table.bin>' --suite micro,decode,parallel
GGML_CUDA_DISABLE_GDN_AB_FUSION=0 python3 scripts/fork/bench_qwen38.py run --bin build-gdn-ab/bin --label gdn-ab-on --model '<model.gguf>' --mmproj '<mmproj.gguf>' --production --ngram-table '<table.bin>' --suite micro,decode,parallel
python3 scripts/fork/bench_qwen38.py compare bench-results/gdn-ab-off bench-results/gdn-ab-on

# Numeric check against the same build with producer fusion disabled.
mkdir -p bench-results
GGML_CUDA_DISABLE_GDN_AB_FUSION=1 build-gdn-ab/bin/llama-perplexity -m '<model.gguf>' -f wikitext-2-raw/wiki.test.raw --chunks 32 -b 8 -ub 8 --kl-divergence-base bench-results/kld-gdn-ab-off.bin -sm tensor -ts 15,13 -mg 1 -ngl 999 -fa on -ctk q8_0 -ctv q4_0
GGML_CUDA_DISABLE_GDN_AB_FUSION=0 build-gdn-ab/bin/llama-perplexity -m '<model.gguf>' -f wikitext-2-raw/wiki.test.raw --chunks 32 -b 8 -ub 8 --kl-divergence-base bench-results/kld-gdn-ab-off.bin --kl-divergence -sm tensor -ts 15,13 -mg 1 -ngl 999 -fa on -ctk q8_0 -ctv q4_0
```

- Repeat the server A/B in reverse order, watching MTP acceptance as well as t/s. For a completed-answer control, repeat the decode runs with distinct labels and `--greedy-check --greedy-reasoning-budget 128 --max-tokens 2048`; compare same-policy repeats before attributing output differences to fusion. The perplexity commands intentionally use `-b 8 -ub 8` to make the producer fusion eligible; default large prefills would not test the changed numeric path. The WikiText fixture can be fetched with `scripts/get-wikitext-2.sh`. CUDA graphs must remain enabled; for a positive activation check, a `GGML_CUDA_DEBUG` build logs `fused gated_delta_net alpha/beta projections` during capture. `test-backend-ops perf -o GATED_DELTA_NET` measures the recurrent kernel alone, not this producer fusion.

### 12. Periodic hybrid prompt checkpoints and mirrored d2t draft sampling (local) - done, benchmarks pending

- A high token-prefix similarity does not guarantee a usable recurrent state. If every checkpoint is beyond the divergence point, the state cannot be rewound safely and the server must reprocess the prompt. Message-only/end checkpoints leave this gap on long prompts and template-normalized history.
- Restore periodic checkpoint creation for exact hybrid/recurrent states, using the existing `--checkpoint-min-step` (default 8192) and `--ctx-checkpoints` (default 32). Keep user-boundary/end checkpoints, bounded eviction, and exact-state invalidation; SWA-only policy is unchanged. Zero spacing permits one checkpoint per eligible batch. Extra snapshots cost RAM and host/device copy time; this reduces avoidable reprocessing, not every miss.
- Full-reset logs now include the matched token count, resume position and available checkpoint count. No prompt content is logged. The `LLAMA_SPEC_CKPT_ON_DEVICE` startup message is informational, not a failure.
- Upstream ggml-org/llama.cpp#23287 deliberately rejects backend sampling under tensor split because a sharded vocabulary cannot use a per-device top-k as a global result. The embedded Qwen35 d2t graph is different: its trimmed `nextn.shared_head_head` and d2t scatter are mirrored. Allow only MTP contexts with this verified layout, checking every MTP head against the actual model split policy. Sharded `output.weight` sidecars, target contexts, untrimmed models and other architectures retain the CPU fallback.
- No new weights, CUDA kernels or cross-GPU gather buffers. GPU top-k returns ten candidate IDs/logits instead of copying and sorting the whole vocabulary on CPU; remaining draft selection and target verification are unchanged. `--spec-draft-backend-sampling` already defaults on; no adaptive-MTP or sampling-distribution changes are needed.
- Local validation: server and regression targets build; server component tests and a model-free two-device meta-backend test pass on CPU. The latter covers d2t scatter, two slot-row views, repeated graphs with changed logits, candidate IDs/logits and rejection of sharded heads. This is not a CUDA correctness or speed result. Related upstream reports: ggml-org/llama.cpp#24055 and ggml-org/llama.cpp#30357; an actual request that diverges before all retained snapshots still requires full processing.
- First-prompt regression: MTP catch-up requests zero logits, but backend sampling padded the empty logits tensor into a nonempty row and hit the meta split-state assertion. Skip sampling graphs with empty logits; leave the catch-up model graph intact. The model-free regression now uses the real sampling graph builder for both zero-output catch-up and two-slot candidate checks. The exact assertion reproduces before the fix and passes afterward on the CPU meta backend.
- Target smoke testing after the fix: the user reports working prompts and noticeably snappier behavior. Implementation is complete; controlled GPU correctness, acceptance, memory and throughput comparisons remain follow-up work, not measured speedup claims. Full replay is still expected when the reusable prefix ends before the earliest retained checkpoint, as observed when switching conversations with one slot.
- Target checks: run `build/bin/test-backend-sampler --test test_tensor_mtp_d2t --device gpu` on both GPUs together, then exercise the production d2t server with MTP+ngram and two slots. Compare `decode,parallel,cache` with `--server-extra="--no-spec-draft-backend-sampling"` versus `--server-extra="--spec-draft-backend-sampling"`. Keep the same model, ngram table, seeds and other settings; check acceptance and completed greedy answers as well as t/s.
- Cache reproduction follow-up: send a long raw completion, then a second prompt whose first divergence is before the first user/end checkpoint (including a changed text suffix or normalized earlier assistant message). Confirm a periodic checkpoint restores and cached-token count stays positive; compare deterministic answers to an uncached replay. Check RAM growth and checkpoint evictions under `--cache-ram`, including slot save/restore. These controlled cache checks remain pending.

### Upstream sync 2026-12-06 (ggml-org 845648f8a, fork PR #35) - done

- Pulls in the qwen4exp MTP fixes from upstream: #33702 (eh_proj as one matmul over all hc streams and tokens) and #33778 (MTP hnorm over the full hc*n_embd width, as in the reference MTP; no GGUF re-conversion). Also #33786 (control vectors in qwen4exp) and #33463 (CUDA batched concat slices).
- Target: Qwen4-35B-A3B UD-Q4_K_M with the d2t-trimmed copy, 2x sm_120, `-sm layer --fit`, `bench_qwen4.py --probabilistic`. A/B of master (caf0f3609) vs the sync, same model and settings. Model file: `<model.gguf>`.
  | decode tg (t/s) | master | sync | delta | accept master | accept sync |
  | --- | --- | --- | --- | --- | --- |
  | probabilistic edit / write / prose | 98.30 / 91.56 / 86.05 | 112.27 / 107.99 / 97.09 | +14.2 / +17.9 / +12.8% | 0.46 / 0.36 / 0.33 | 0.50 / 0.42 / 0.37 |
  | greedy edit / write / prose | 99.33 / 94.60 / 89.38 | 114.19 / 102.43 / 91.48 | +15.0 / +8.3 / +2.3% | 0.46 / 0.37 / 0.31 | 0.51 / 0.39 / 0.32 |
- Micro (no speculation): tg128 d0 +1.6..+6.0%; tg128 d32768 +14.5% (ub512, 70.80 -> 81.10 t/s), +20.0% (ub1024, 61.94 -> 74.34), +18.0% (ub2048, 59.88 -> 70.66); pp4096 -0.2..+2.7% (flat).
- Batched tg: npl4 249.20 -> 282.32 t/s (+13.3%), npl1 +5.4%, npl2 +3.4%.
- Parallel: np3 aggregate 123.40 -> 138.19 t/s (+12.0%), np1 +3.3%.
- Cache: cold TTFT 9.75 -> 7.94 s (-18.5%); re-processed prompt tokens (`prompt_n`) unchanged.
- Checks: `test-backend-ops` on CUDA0 all OK. Server smoke test: drafts accepted 239/478 and 232/556, 113-121 t/s.
- The +14-20% tg at 32k depth without speculation is not explained by the MTP fixes. Likely another upstream change in the range; unattributed.
- Upstream #33707 (qwen4exp SIGMOID -> SCALE -> DSV4_HC_POST CUDA fusion) merged right after this sync; it arrives with the next one.

### Fitting context with --fit on 2x sm_120 (2026-12-06) - notes

- `-ot per_layer_token_embd=CPU` is not needed: the PLE table is an input-layer tensor (`llama-arch.cpp`, LLM_TENSOR_LAYER_INPUT), always placed on the CPU and read by GET_ROWS, which CUDA never offloads; this also holds for an external `--ple` file. Any user `-ot` makes `--fit` abort ("tensor_buft_overrides already set by user"), which left everything on the GPUs.
- `--fit` only picks the context when `-c` is unset, and then it shrinks the context (to ~15k here) to keep all weights on the GPUs. With an explicit `-c`, fit keeps it and moves MoE experts to the CPU instead.
- Context is expensive: `--production` decode at -c 32768 vs 150000 (bench `ctx32k` vs `ctx150k`) edit / write / prose 131.5 / 126.7 / 124.5 -> 80.1 / 79.8 / 72.2 t/s (-37..-42%), np1 per request 129.3 -> 79.4. Prompt processing collapses (3.9k -> ~0.9-1.8k t/s) once the spill reaches enough expert layers: each ubatch re-uploads the CPU-resident experts over PCIe.
- `--no-mmproj-offload` is the cheapest VRAM: with --fit the server adds the mmproj worst-case memory (F16 weights plus a 2116-token image compute buffer) to the fit margin of its GPU. Moving it to the CPU took the usable context from ~60k to 110k at ~4k pp and >100 t/s decode (`-ub 512 -b 4096 -fitt 768`); 128k+ still hits the cliff.
- Production as of 2026-12-06: `-c 110000 --fit on --fit-target 768 -ub 512 -b 4096 -np 1 --no-mmproj-offload`, q5_1/q4_0 KV, `LLAMA_KV_ROWS_DISABLE=1`, no `-ot`, no `--kv-unified` (same as unified at -np 1).
- Next VRAM levers if more context is needed: the f16 copies FA makes of the quantized cache for prefill/verify (upstream drafts #30202, #31802), the QSA indexer cache, `--fit-target 512`.

