# ComfyUI Anima AFM

**2026-10-16 correctness update:** CPU validation: 167 tests and 43 subtests passed. GPU/ComfyUI inference remains unverified for this revision. See [CPU verification](docs/cpu-validation-2026-10-16.md) and [hardware validation plan](docs/hardware-validation-plan-ja.md).

Experimental ComfyUI custom node for Attention Frequency Modulation (AFM) on Anima/Cosmos DiT cross-attention.

This node is Anima-only. It does not implement a Stable Diffusion 1.5 U-Net path.

## Node

`Anima AFM Model Patch`

Connect it after the Anima model loader and before sampling.

The `entropy_preset` list sets entropy gating and its two coefficients. New nodes default to `off`.

| Selection | Entropy gate | Beta | Gamma |
| --- | --- | ---: | ---: |
| `off` | Off | — | — |
| `2B` | On | 0.10 | 4 |
| `2.9B` | On | 2 | 0 |

Existing API prompts can still use the original `AnimaAFMModelPatch` class with manual coefficients. The editor upgrades ordinary saved nodes with matching settings to the list. Nodes using other active coefficients or connected parameter sockets retain their legacy controls.

### Chaining AFM nodes

Connect `MODEL → Anima AFM Model Patch → Anima AFM Model Patch → KSampler` to use different AFM settings during a single sampling run. Both nodes use the progress of the full run. If their time windows overlap, the downstream node supplies the settings for that step, including at a shared boundary. Steps that fall outside every window use the model's original attention.

The [Delta Mix 2.9B three-way comparison](examples/anima_afm_delta_mix_2.9b_compare_3way_chained.json) starts with an unpatched baseline and compares two chains. Both apply strength 0.15 through progress 0.40, then use strength 0.60 from 0.40 to 1.00. The center image uses entropy `off` throughout. The right image uses the `2.9B` preset in the downstream node.

## Model-specific workflows

Open either JSON in ComfyUI to load the model, prompt, sampler, and AFM settings used in the onsen illustration study.

| Workflow | Strength | Cutoff | Start | End |
| --- | ---: | ---: | ---: | ---: |
| [paleVeil Anima 2B](examples/anima_afm_paleveil_2b.json) | 0.60 | 0.50 | 0.00 | 1.00 |
| [Anima Delta Mix 2.9B V8](examples/anima_afm_delta_mix_2.9b.json) | 0.60 | 0.25 | 0.45 | 1.00 |

Both use `curve`, `branch_mode=both`, `scope_mode=all`, and the matching entropy preset. Select `off` to reproduce the original gate-off comparison. The 2.9B workflow starts later to preserve the original pose and shading.

The workflows use a fixed seed, 24 steps, CFG 4, and `er_sde` with the `simple` scheduler. If you change the 768 × 1024 latent size, update the AFM node's explicit image width and height to match.

## Initial Validation

For the post-fix hardware protocol, controls, failure gates, and blinded multi-seed quality evaluation, see [the Japanese hardware validation plan](docs/hardware-validation-plan-ja.md). This is a plan, not a claim of completed GPU/ComfyUI validation. Historical logs and image examples do not validate the current revision.

Use a fixed seed, fixed prompt, fixed sampler, and fixed latent.

Recommended protocol:

```text
1. True baseline: no AFM node.
2. Observe baseline: AFM node mode=observe, strength=0.0, debug_level=summary, debug_format=both.
   Expected: image should match true baseline; log should show eligible shapes but edited=0.
3. Manual no-op diagnostic: mode=edit, strength=0.0, zero_strength_mode=manual only for testing.
   Expected: may differ slightly from true baseline due to manual attention backend; do not use as image baseline.
4. Edit sweep: mode=edit, entropy_preset=off, strength=0.05, 0.1, 0.2.
5. Branch sweep after branch preservation fix: branch_mode=both, positive_only, negative_only.
6. Spectral debug: spectral_diag=sampled, diagnostic_branch=both_separate, diagnostic_call_indices=0,7,14,21,27 for one short run only.
```

Expected final-step snapshot for a 24-step square Anima text-to-image run with `strength=0.2`, `schedule=curve`, and `entropy_gate=false`:

```text
[AnimaAFM] step_snapshot step_index=23 num_steps=24 last_index=23 u=1.0000 ...
q=(2, 16, 4096, 128) k=(2, 16, 512, 128) ... spatial=(64, 64)
alpha_lf=1.0000 alpha_hf=1.2000
```

`step_snapshot` is emitted at eligible calls. `step_final_summary` is emitted when a later step is first observed, and the final denoising step is finalized automatically once it reaches the inferred per-step call count. Calling the override's `finalize()` method also emits `run_final_summary`. Summary logs include per-step fallback reason histograms, CFG branch layout (`cond_or_uncond`), selected indices, selected count, eligible call index, eligible call-index histograms, discovered transformer block metadata, target-scope skip counts, the estimated temporary logits size, and a conservative peak memory estimate. Final summaries keep scalar `rho_before`, `rho_after`, and `delta_rho` null; use `spectral_diag_count`, `spectral_delta_rho_*`, and `spectral_by_call_branch` for step-level spectral aggregates. Use `mode=observe` to confirm eligible Anima/Cosmos cross-attention shapes and branch-separated spectral baselines without replacing the original attention backend.

Set `target_call_indices=all`, a comma list such as `0,7,14`, or a range such as `7-13` to scope editing by stable per-step eligible call index. Calls outside the target scope return the original attention output and are counted as `target_skipped`, not fallbacks.

`mode=discover` records all eligible cross-attention calls so scope maps can be built without hiding candidates. `mode=observe` respects `target_call_indices` and block/stage scope filters, so it can be used as a candidate-scope baseline before `mode=edit`.

The node defaults are tuned for the current Anima validation path: `mode=edit`, `strength=0.20`, `scope_mode=block_scope`, and `stage_scope=early`. This edits the 10 discovered early cross-attention blocks by default; switch `scope_mode=all` explicitly for all-call paper-like stress tests.

Set `debug_format=jsonl` or `both` for machine-readable records. Set `jsonl_path` to also append those records to a JSONL file while preserving logger output. JSONL records now use `schema_version=2`. Spectral diagnostics include separate `negative` and `positive` records when `cond_or_uncond=[1, 0]` and `diagnostic_branch=both_separate`. Use `diagnostic_call_indices=all`, comma lists, or ranges plus `diagnostic_every_n_steps` to limit spectral work while preserving stable `eligible_call_index` identities. `target_call_indices` and `diagnostic_call_indices` are independent: the former controls edited calls, the latter controls diagnostic work. In `positive_only` or `negative_only`, set `diagnostic_include_unselected=true` to emit passthrough spectral diagnostics for the unedited CFG branch without changing the output.

Schema v2 separates fields that were ambiguous in earlier logs:

- `call_mode` is the whole attention call behavior: `edit`, `observe`, `passthrough`, or `off`. Legacy `mode` remains as a compatibility alias.
- `diagnostic_mode` is the measured branch behavior: `edited`, `observe`, `passthrough`, or `target_skipped`.
- `edit_selected_indices` is the batch slice eligible for editing. Legacy `selected_indices` remains as its alias.
- `diagnostic_batch_indices` is the batch slice measured by that spectral row. Legacy `batch_indices` remains as its alias.
- `edit_applied=false` on an unselected branch means the branch was measured, not edited.
- Current `rho` is the high-frequency energy ratio of a spatially mean-centered post-softmax top-K concentration map. Metric definition/centering and undefined-energy status are recorded explicitly. It is not a direct image-frequency measurement; do not mix it with historical logs whose metric definition is unspecified.
- `delta_rho_local = rho_after - rho_before` within one run. `delta_rho_vs_observe = rho_edit_after - rho_observe` is produced by compare against an observe baseline.

Use `scripts/parse_anima_afm_log.py` to extract spectral diagnostic rows from JSONL, and `scripts/compare_afm_runs.py` to compare observe-vs-edit rho trajectories by `step_index`, `eligible_call_index`, and branch. Both scripts keep legacy v1 JSONL/CSV compatibility.

The examples below support historical exploratory analysis. New validation datasets should use manifest-backed `--strict-validation`, model-evaluation and block identity, and matching metric definitions; see the [hardware plan's analysis commands](docs/hardware-validation-plan-ja.md#6-診断解析と-fail-closed-な証拠). Legacy logs without provenance remain unverified.

```bash
python scripts/parse_anima_afm_log.py logs/observe.jsonl --format csv > out/observe.csv
python scripts/parse_anima_afm_log.py logs/edit.jsonl --format csv > out/edit.csv
python scripts/compare_afm_runs.py logs/observe.jsonl logs/edit.jsonl --format csv > out/compare.csv
python scripts/compare_afm_runs.py out/observe.csv out/edit.csv --input-format csv --summary --late-start-step 16 --format json
```

For multi-run analysis, compare each edit run against the same observe baseline, then aggregate:

```bash
python scripts/compare_afm_runs.py out/A_observe.parsed.csv out/B_call0.parsed.csv \
  --input-format csv --format csv > out/compare_B_call0_vs_A.csv
python scripts/compare_afm_runs.py out/A_observe.parsed.csv out/C_call7-13.parsed.csv \
  --input-format csv --format csv > out/compare_C_call7-13_vs_A.csv
python scripts/compare_afm_runs.py out/A_observe.parsed.csv out/D_positive-only-preservation.parsed.csv \
  --input-format csv --format csv > out/compare_D_positive-only-preservation_vs_A.csv

python scripts/summarize_afm_experiments.py \
  --compare B_call0_vs_A=out/compare_B_call0_vs_A.csv \
  --compare C_call7-13_vs_A=out/compare_C_call7-13_vs_A.csv \
  --compare D_positive-only-preservation_vs_A=out/compare_D_positive-only-preservation_vs_A.csv \
  --late-start-step 16 \
  --preservation-run D_positive-only-preservation_vs_A \
  --require-branch-preservation \
  --report-md \
  --out-dir out/summary
```

`compare_afm_runs.py` reports `duplicate_observe_pairs`, `duplicate_edit_pairs`, and `unmatched_observe_pairs` in summary mode. Use `--fail-on-duplicate-pairs` and `--fail-on-unmatched-observe` when validating a research dataset before aggregation.

In branch-scoped runs, unselected branch diagnostics may have nonzero `delta_rho_vs_observe` because the generation trajectory changed. That does not mean AFM was directly applied to that branch. Use `edit_applied`, `diagnostic_mode`, and tensor-level branch preservation tests to distinguish direct editing from trajectory effects.

## Next Logs

Collect these with the same seed, prompt, sampler, and latent:

```text
A. observe baseline
mode=observe
strength=0.0
branch_mode=both
spectral_diag=sampled
diagnostic_branch=both_separate
diagnostic_call_indices=0,7,14,21,27
debug_format=both

B. call0 edit
mode=edit
strength=0.1
branch_mode=both
target_call_indices=0
spectral_diag=sampled
diagnostic_branch=both_separate
diagnostic_call_indices=0,7,14,21,27
debug_format=both

C. call7-13 edit
mode=edit
strength=0.1
branch_mode=both
target_call_indices=7-13
spectral_diag=sampled
diagnostic_branch=both_separate
diagnostic_call_indices=0,7,14,21,27
debug_format=both

D. positive-only preservation diagnostic
mode=edit
strength=0.1
branch_mode=positive_only
target_call_indices=all
diagnostic_include_unselected=true
spectral_diag=sampled
diagnostic_branch=both_separate
diagnostic_call_indices=0,7,14,21,27
debug_format=both
```

## Limits

- `auto` requires trusted runtime H/W metadata, even when the query-token count is a perfect square. Missing, invalid, or ambiguous shape information falls back to the original attention. A rectangular `36 x 64` grid also has a square token count (2304); token count alone does not identify topology.
- `square_only` explicitly opts into legacy square inference. Use it only when the caller independently guarantees a square query grid.
- Static non-square images are supported when the shape is explicit: set `spatial_shape_mode=explicit_pixels` with matching `image_width` / `image_height`, or `spatial_shape_mode=explicit_latent` with matching `latent_width` / `latent_height`.
- Without explicit dimensions or trusted runtime metadata, non-square layouts fall back to the original attention instead of guessing. Conflicting runtime shape candidates are rejected with `spatial_shape_ambiguous`.
- On compatible ComfyUI versions, the `post_input` hook records the actual Anima/Cosmos query grid for `auto`. Historical runs without this hook lacked reliable non-square metadata; the current hook still requires hardware validation. Use correct explicit dimensions when trusted runtime metadata is unavailable.
- The AFM spatial hook must run after hooks that change the image grid. Shape-changing hooks that run later are unsupported.
- Video or time-folded query layouts are not supported yet.
- Parallel multi-GPU evaluation is unsupported. Sampling requires the compatible ComfyUI `OUTER_SAMPLE` / `APPLY_MODEL` / `post_input` contracts; see `AFM_COMFYUI_SOURCE_ROOT` in the hardware plan for optional source-contract tests.
- If another node already installs `optimized_attention_override`, this node raises a clear error.
- Full pre-softmax logits are materialized for edited calls. `max_logits_mib` and `max_peak_mib` guard attention and diagnostic allocations using tensor-lifetime estimates. These are lower-bound-oriented estimates, not a hard total-VRAM ceiling; model weights, allocator behavior, and FFT/backend workspaces still require hardware validation and VRAM headroom.

