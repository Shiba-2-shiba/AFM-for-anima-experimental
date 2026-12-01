# AFM diagnostics and log analysis

## Collect paired runs

Use the same model, prompt, seed, resolution, and sampler settings. Run a sampler connected directly to the model loader for the image baseline. Use the AFM node in `mode=observe` to capture an attention baseline with the original attention backend.

For both observe and edit runs, set `debug_level=summary`, `debug_format=jsonl`, and a different `jsonl_path`. Choose new paths for each pair because the node appends records. Enable `spectral_diag=sampled` only for spectral comparisons. Start with a small `diagnostic_call_indices` list, such as `0,7,14`.

- `target_call_indices` limits edited calls. `diagnostic_call_indices` controls sampled diagnostic calls independently.
- `scope_mode` selects which transformer blocks can be edited. Use `mode=discover` to record eligible calls for `scripts/build_afm_scope_map.py`.
- `step_final_summary` and `run_final_summary` report edits, scope skips, and fallback reasons. A chained workflow writes diagnostics separately for each configured patch.
- `diagnostic_branch=both_separate` records positive and negative CFG branches where they are available. Use `edit_applied` to check whether a branch was directly edited.
- The spectral metric `rho` describes the attention concentration map. It is calculated from a spatially centered map, with undefined values recorded separately.

## Analyze the pair

Create `logs/` and `out/` locally. Record the baseline in `logs/observe.jsonl` and the edited run in `logs/edit.jsonl`. Run the commands from the repository root.

```sh
mkdir -p logs out
python scripts/parse_anima_afm_log.py logs/observe.jsonl --format csv > out/observe.csv
python scripts/parse_anima_afm_log.py logs/edit.jsonl --format csv > out/edit.csv
python scripts/compare_afm_runs.py out/observe.csv out/edit.csv --input-format csv --format csv > out/compare.csv
python scripts/summarize_afm_experiments.py --compare edit=out/compare.csv --out-dir out/summary --report-md
```

For a validation dataset, use manifest-backed `--strict-validation` to check run provenance, the metric definition, block and evaluation identities, and missing or duplicate pairs. The hardware validation plan includes a worked protocol. [Manifest and analysis commands](../../docs/hardware-validation-plan-ja.md#6-診断解析と-fail-closed-な証拠)

The small output samples in this directory illustrate the historical V7 summary format. [Summary overview](expected_summary_overview.csv) · [Branch preservation counts](expected_branch_preservation_counts.csv)
