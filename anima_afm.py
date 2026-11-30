from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn


LOGGER = logging.getLogger(__name__)
LOG_PREFIX = "[AnimaAFM]"
_AFM_CROSS_ATTENTION = object()

SCHEDULES = ["curve", "lf_only", "hf_only", "constant"]
BRANCH_MODES = ["both", "positive_only", "negative_only"]
DEBUG_LEVELS = ["off", "summary", "verbose"]
DEBUG_FORMATS = ["text", "jsonl", "both"]
FAIL_MODES = ["fallback", "raise"]
AFM_MODES = ["edit", "observe", "discover", "off"]
ZERO_STRENGTH_MODES = ["original", "observe", "manual"]
SPECTRAL_DIAG_MODES = ["off", "sampled", "full"]
DIAGNOSTIC_BRANCHES = ["selected_mean", "positive", "negative", "both_separate"]
SCOPE_MODES = ["all", "target_call_indices", "block_scope", "encoder_equivalent"]
SPATIAL_SHAPE_MODES = ["auto", "square_only", "explicit_pixels", "explicit_latent"]
SUMMARY_ONLY_FALLBACK_REASONS = ("not_cross_attention",)
TRANSFORMER_METADATA_KEYS = (
    "block",
    "block_id",
    "block_index",
    "transformer_index",
    "module_path",
    "block_path",
    "module_class",
    "stage",
    "stage_tag",
    "afm_scope",
    "afm_spatial_shape",
    "afm_spatial_shape_candidates",
    "patches_replace",
)


@dataclass(frozen=True)
class AFMConfig:
    mode: str = "edit"
    strength: float = 0.2
    cutoff: float = 0.25
    start_percent: float = 0.0
    end_percent: float = 1.0
    schedule: str = "curve"
    branch_mode: str = "both"
    zero_strength_mode: str = "observe"
    entropy_gate: bool = False
    beta: float = 20.0
    gamma: float = 4.0
    preserve_dc: bool = True
    soft_mask: bool = True
    mask_width: float = 0.05
    debug_level: str = "off"
    debug_format: str = "text"
    jsonl_path: str | None = None
    fail_mode: str = "fallback"
    max_logits_mib: float = 1024.0
    max_peak_mib: float = 4096.0
    target_call_indices: str = "all"
    scope_mode: str = "all"
    scope_map_path: str | None = None
    block_scope: str = ""
    stage_scope: str = ""
    spectral_diag: str = "off"
    diagnostic_call_indices: str = "0"
    diagnostic_include_unselected: bool = False
    diagnostic_every_n_steps: int = 1
    diagnostic_branch: str = "both_separate"
    diagnostic_top_k: int = 8
    diagnostic_max_batches: int = 1
    diagnostic_max_heads: int = 4
    spatial_shape_mode: str = "auto"
    image_width: int = 0
    image_height: int = 0
    latent_width: int = 0
    latent_height: int = 0
    latent_downscale: int = 16
    aspect_tolerance: float = 0.001
    max_verbose_fallbacks_per_step_per_reason: int = 3
    fallback_summary_only_reasons: tuple[str, ...] = SUMMARY_ONLY_FALLBACK_REASONS

    def validate(self) -> None:
        for name in ("strength", "cutoff", "start_percent", "end_percent", "beta", "gamma", "mask_width", "max_logits_mib", "max_peak_mib", "aspect_tolerance"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if self.mode not in AFM_MODES:
            raise ValueError(f"Unsupported AFM mode: {self.mode!r}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"Unsupported AFM schedule: {self.schedule!r}")
        if self.branch_mode not in BRANCH_MODES:
            raise ValueError(f"Unsupported AFM branch_mode: {self.branch_mode!r}")
        if self.zero_strength_mode not in ZERO_STRENGTH_MODES:
            raise ValueError(f"Unsupported AFM zero_strength_mode: {self.zero_strength_mode!r}")
        if self.debug_level not in DEBUG_LEVELS:
            raise ValueError(f"Unsupported AFM debug_level: {self.debug_level!r}")
        if self.debug_format not in DEBUG_FORMATS:
            raise ValueError(f"Unsupported AFM debug_format: {self.debug_format!r}")
        if self.fail_mode not in FAIL_MODES:
            raise ValueError(f"Unsupported AFM fail_mode: {self.fail_mode!r}")
        if self.spectral_diag not in SPECTRAL_DIAG_MODES:
            raise ValueError(f"Unsupported AFM spectral_diag: {self.spectral_diag!r}")
        if self.diagnostic_branch not in DIAGNOSTIC_BRANCHES:
            raise ValueError(f"Unsupported AFM diagnostic_branch: {self.diagnostic_branch!r}")
        if self.scope_mode not in SCOPE_MODES:
            raise ValueError(f"Unsupported AFM scope_mode: {self.scope_mode!r}")
        if self.spatial_shape_mode not in SPATIAL_SHAPE_MODES:
            raise ValueError(f"Unsupported AFM spatial_shape_mode: {self.spatial_shape_mode!r}")
        parse_call_index_scope(self.diagnostic_call_indices)
        parse_call_index_scope(self.target_call_indices)
        if not 0.0 <= self.start_percent <= 1.0:
            raise ValueError("start_percent must be in [0, 1]")
        if not 0.0 <= self.end_percent <= 1.0:
            raise ValueError("end_percent must be in [0, 1]")
        if self.end_percent < self.start_percent:
            raise ValueError("end_percent must be greater than or equal to start_percent")
        if not 0.0 < self.cutoff < 1.0:
            raise ValueError("cutoff must be in (0, 1)")
        if self.mask_width < 0.0:
            raise ValueError("mask_width must be non-negative")
        if self.max_logits_mib <= 0.0:
            raise ValueError("max_logits_mib must be positive")
        if self.max_peak_mib <= 0.0:
            raise ValueError("max_peak_mib must be positive")
        if self.diagnostic_top_k <= 0:
            raise ValueError("diagnostic_top_k must be positive")
        if self.diagnostic_max_batches <= 0:
            raise ValueError("diagnostic_max_batches must be positive")
        if self.diagnostic_max_heads <= 0:
            raise ValueError("diagnostic_max_heads must be positive")
        if self.diagnostic_every_n_steps <= 0:
            raise ValueError("diagnostic_every_n_steps must be positive")
        if self.image_width < 0 or self.image_height < 0:
            raise ValueError("image_width and image_height must be non-negative")
        if self.latent_width < 0 or self.latent_height < 0:
            raise ValueError("latent_width and latent_height must be non-negative")
        if self.latent_downscale <= 0:
            raise ValueError("latent_downscale must be positive")
        if self.aspect_tolerance < 0.0:
            raise ValueError("aspect_tolerance must be non-negative")
        if self.max_verbose_fallbacks_per_step_per_reason < 0:
            raise ValueError("max_verbose_fallbacks_per_step_per_reason must be non-negative")


@dataclass(frozen=True)
class SpectralDiagnostic:
    branch: str
    batch_indices: list[int]
    rho_before: float
    rho_after: float
    delta_rho: float
    attn_delta_mean: float
    attn_delta_max: float
    edit_applied: bool = True
    metric_defined: bool = True
    metric_undefined_reason: str | None = None


@dataclass
class StepStats:
    index: int
    num_steps: int
    last_index: int
    progress: float
    sigma: float
    total_calls: int = 0
    eligible_calls: int = 0
    edited_calls: int = 0
    observed_calls: int = 0
    target_skipped_calls: int = 0
    scope_skipped_calls: int = 0
    fallback_calls: int = 0
    fallback_reasons: Counter[str] = field(default_factory=Counter)
    shape_counts: Counter[str] = field(default_factory=Counter)
    eligible_call_indices: Counter[int] = field(default_factory=Counter)
    selected_counts: Counter[str] = field(default_factory=Counter)
    max_logit_delta: float = 0.0
    max_attn_delta: float | None = None
    rho_before: float | None = None
    rho_after: float | None = None
    delta_rho: float | None = None
    max_estimated_logits_mib: float = 0.0
    max_estimated_peak_mib: float = 0.0
    max_memory_estimate: dict[str, Any] | None = None
    eligible_call_metadata: dict[int, dict[str, Any]] = field(default_factory=dict)
    spectral_diagnostics: dict[str, SpectralDiagnostic] = field(default_factory=dict)
    spectral_diagnostic_records: list[tuple[int, SpectralDiagnostic]] = field(default_factory=list)
    fallback_suppressed_reasons: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True)
class GQAInfo:
    enabled: bool
    repeats: int
    q_heads: int
    kv_heads_before: int
    kv_heads_after: int


@dataclass
class AFMRuntimeStats:
    edited_calls: int = 0
    observed_calls: int = 0
    target_skipped_calls: int = 0
    scope_skipped_calls: int = 0
    fallback_calls: int = 0
    fallback_reasons: dict[str, int] = field(default_factory=dict)
    steps: dict[int, StepStats] = field(default_factory=dict)
    summaries_by_step: set[int] = field(default_factory=set)
    verbose_counts_by_step: dict[int, int] = field(default_factory=dict)
    finalized_steps: set[int] = field(default_factory=set)
    active_step_index: int | None = None
    expected_total_calls_per_step: int | None = None
    run_final_summary_emitted: bool = False
    metadata_discovery_emitted: bool = False
    verbose_fallback_counts_by_step_reason: dict[tuple[int, str], int] = field(default_factory=dict)

    def step_for(self, progress: "ProgressInfo") -> StepStats:
        stats = self.steps.get(progress.index)
        if stats is None:
            stats = StepStats(
                index=progress.index,
                num_steps=progress.num_steps,
                last_index=progress.last_index,
                progress=progress.progress,
                sigma=progress.sigma,
            )
            self.steps[progress.index] = stats
        return stats

    def record_fallback(self, reason: str, progress: "ProgressInfo | None" = None) -> None:
        self.fallback_calls += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        if progress is not None:
            step = self.step_for(progress)
            step.fallback_calls += 1
            step.fallback_reasons[reason] += 1


@dataclass(frozen=True)
class ProgressInfo:
    index: int
    num_steps: int
    last_index: int
    progress: float
    sigma: float

    @property
    def total(self) -> int:
        return self.num_steps


@dataclass(frozen=True)
class AttentionCallContext:
    original_func: Callable
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    heads: int
    scale: float
    transformer_options: dict[str, Any]
    progress: ProgressInfo
    step: StepStats
    batch: int
    query_len: int
    text_len: int
    spatial_shape: tuple[int, int]
    spatial_shape_source: str
    spatial_shape_reason: str
    spatial_shape_aspect_error: float | None
    cond_or_uncond: list[int] | None
    selected: torch.Tensor
    selected_indices: list[int]
    eligible_call_index: int
    block_id: str
    metadata: dict[str, Any]
    scope_identity: "ScopeIdentity"
    target_call_selected: bool
    diagnostic_call_selected: bool
    scope_selected: bool
    scope_id: str | None
    scope_reject_reason: str | None
    active_mode: str


@dataclass(frozen=True)
class ScopeIdentity:
    block_id: str
    block_path: str | None
    module_class: str | None
    block_index: int | None
    stage_tag: str
    metadata_source: str
    fallback_reason: str | None = None


@dataclass(frozen=True)
class ScopeSelection:
    selected: bool
    scope_id: str | None
    reject_reason: str | None


@dataclass(frozen=True)
class LogitsBundle:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    logits: torch.Tensor
    gqa_info: GQAInfo
    estimated_logits_mib: float
    estimated_peak_mib: float
    memory_estimate: dict[str, Any]


@dataclass(frozen=True)
class MemoryEstimate:
    selected_batch: int
    heads: int
    query_len: int
    text_len: int
    bytes_per: int
    logits_mib: float
    fft_complex_mib: float
    edited_spectrum_mib: float
    restored_logits_mib: float
    softmax_probs_mib: float
    peak_multiplier: float
    estimated_peak_mib: float
    method: str = "live_tensor_lifetime_estimate_workspace_excluded"

    def to_record(self) -> dict[str, Any]:
        return {
            "selected_batch": self.selected_batch,
            "heads": self.heads,
            "query_len": self.query_len,
            "text_len": self.text_len,
            "bytes_per": self.bytes_per,
            "logits_mib": self.logits_mib,
            "fft_complex_mib": self.fft_complex_mib,
            "edited_spectrum_mib": self.edited_spectrum_mib,
            "restored_logits_mib": self.restored_logits_mib,
            "softmax_probs_mib": self.softmax_probs_mib,
            "peak_multiplier": self.peak_multiplier,
            "estimated_peak_mib": self.estimated_peak_mib,
            "method": self.method,
        }


@dataclass(frozen=True)
class SpatialShapeInfo:
    shape: tuple[int, int] | None
    source: str
    reason: str
    aspect_error: float | None = None


def infer_square_spatial_shape(query_len: int) -> tuple[int, int] | None:
    side = math.isqrt(int(query_len))
    if side * side != query_len:
        return None
    return side, side


def _shape_info(
    shape: tuple[int, int] | None,
    source: str,
    reason: str = "ok",
    aspect_error: float | None = None,
) -> SpatialShapeInfo:
    return SpatialShapeInfo(shape=shape, source=source, reason=reason, aspect_error=aspect_error)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float) and value.is_integer():
        int_value = int(value)
        return int_value if int_value > 0 else None
    if isinstance(value, str):
        try:
            int_value = int(value.strip())
        except ValueError:
            return None
        return int_value if int_value > 0 else None
    return None


def _shape_from_pair(height: Any, width: Any) -> tuple[int, int] | None:
    parsed_height = _positive_int(height)
    parsed_width = _positive_int(width)
    if parsed_height is None or parsed_width is None:
        return None
    return parsed_height, parsed_width


def _runtime_shape_candidates_from_mapping(
    query_len: int,
    mapping: dict[str, Any] | None,
) -> tuple[list[tuple[int, int]], bool]:
    if not isinstance(mapping, dict):
        return [], False

    query_len = int(query_len)
    candidates: list[tuple[int, int]] = []
    invalid_strict_metadata = False
    key_pairs = (
        ("afm_latent_height", "afm_latent_width", True),
        ("afm_spatial_height", "afm_spatial_width", True),
        ("latent_height", "latent_width", True),
        ("spatial_height", "spatial_width", True),
        ("height", "width", False),
    )
    for height_key, width_key, strict in key_pairs:
        shape = _shape_from_pair(mapping.get(height_key), mapping.get(width_key))
        if shape is None:
            if strict and (height_key in mapping or width_key in mapping):
                invalid_strict_metadata = True
            continue
        if shape[0] * shape[1] == query_len:
            candidates.append(shape)
        elif strict:
            invalid_strict_metadata = True

    for key in ("afm_spatial_shape", "spatial_shape", "latent_shape"):
        value = mapping.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            shape = _shape_from_pair(value[0], value[1])
            if shape is None:
                invalid_strict_metadata = True
                continue
            if shape[0] * shape[1] == query_len:
                candidates.append(shape)
            else:
                invalid_strict_metadata = True
        elif isinstance(value, dict):
            nested_candidates, nested_invalid = _runtime_shape_candidates_from_mapping(query_len, value)
            candidates.extend(nested_candidates)
            invalid_strict_metadata = invalid_strict_metadata or nested_invalid or not nested_candidates
        elif key in mapping:
            invalid_strict_metadata = True

    candidate_values = mapping.get("afm_spatial_shape_candidates")
    if isinstance(candidate_values, list):
        for value in candidate_values:
            if isinstance(value, dict):
                nested_candidates, nested_invalid = _runtime_shape_candidates_from_mapping(query_len, value)
                candidates.extend(nested_candidates)
                invalid_strict_metadata = invalid_strict_metadata or nested_invalid or not nested_candidates
            elif isinstance(value, (list, tuple)) and len(value) == 2:
                shape = _shape_from_pair(value[0], value[1])
                if shape is not None and shape[0] * shape[1] == query_len:
                    candidates.append(shape)
                else:
                    invalid_strict_metadata = True

            else:
                invalid_strict_metadata = True
    elif "afm_spatial_shape_candidates" in mapping:
        invalid_strict_metadata = True

    return candidates, invalid_strict_metadata


def _runtime_shape_from_mapping(query_len: int, mapping: dict[str, Any] | None) -> SpatialShapeInfo | None:
    candidates, invalid_strict_metadata = _runtime_shape_candidates_from_mapping(query_len, mapping)
    unique_shapes = list(dict.fromkeys(candidates))
    if invalid_strict_metadata:
        return _shape_info(None, "runtime_metadata", "spatial_shape_metadata_invalid")
    if len(unique_shapes) == 1:
        return _shape_info(unique_shapes[0], "runtime_metadata")
    if len(unique_shapes) > 1:
        return _shape_info(None, "runtime_metadata", "spatial_shape_ambiguous")
    if invalid_strict_metadata:
        return _shape_info(None, "runtime_metadata", "spatial_shape_metadata_invalid")
    return None


def _closest_aspect_factor_shape(query_len: int, target_aspect: float) -> tuple[tuple[int, int], float]:
    query_len = int(query_len)
    best_shape = (1, query_len)
    best_error = float("inf")
    for height in range(1, math.isqrt(query_len) + 1):
        if query_len % height != 0:
            continue
        width = query_len // height
        for candidate_height, candidate_width in ((height, width), (width, height)):
            aspect = candidate_width / candidate_height
            error = abs(aspect - target_aspect) / max(target_aspect, 1e-8)
            if error < best_error:
                best_shape = (candidate_height, candidate_width)
                best_error = error
    return best_shape, best_error


def _explicit_latent_spatial_shape(query_len: int, config: AFMConfig) -> SpatialShapeInfo:
    if config.latent_width <= 0 or config.latent_height <= 0:
        return _shape_info(None, "none", "spatial_shape_missing")
    shape = (int(config.latent_height), int(config.latent_width))
    if shape[0] * shape[1] != int(query_len):
        return _shape_info(None, "none", "spatial_shape_mismatch")
    return _shape_info(shape, "explicit_latent")


def _explicit_pixels_spatial_shape(query_len: int, config: AFMConfig) -> SpatialShapeInfo:
    if config.image_width <= 0 or config.image_height <= 0:
        return _shape_info(None, "none", "spatial_shape_missing")

    width = int(config.image_width)
    height = int(config.image_height)
    downscale = int(config.latent_downscale)
    if width % downscale == 0 and height % downscale == 0:
        latent_width = width // downscale
        latent_height = height // downscale
        if latent_width * latent_height == int(query_len):
            return _shape_info((latent_height, latent_width), "explicit_pixels_downscale")

    target_aspect = width / height
    shape, aspect_error = _closest_aspect_factor_shape(int(query_len), target_aspect)
    if aspect_error <= float(config.aspect_tolerance):
        return _shape_info(shape, "explicit_pixels_aspect", aspect_error=aspect_error)
    return _shape_info(None, "none", "spatial_shape_mismatch", aspect_error=aspect_error)


def infer_spatial_shape(
    query_len: int,
    config: AFMConfig,
    transformer_options: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> SpatialShapeInfo:
    if any(isinstance(m, dict) and m.get("afm_spatial_shape_invalid") for m in (metadata, transformer_options)):
        return _shape_info(None, "runtime_metadata", "unsupported_spatial_layout")
    mode = config.spatial_shape_mode
    if mode in ("explicit_latent", "explicit_pixels"):
        explicit = _explicit_latent_spatial_shape(query_len, config) if mode == "explicit_latent" else _explicit_pixels_spatial_shape(query_len, config)
        if explicit.shape is None:
            return explicit
        for mapping in (metadata, transformer_options):
            runtime = _runtime_shape_from_mapping(query_len, mapping)
            if runtime is not None:
                if runtime.shape is None:
                    return runtime
                if runtime.shape != explicit.shape:
                    return _shape_info(None, "runtime_metadata", "spatial_shape_ambiguous")
        return explicit
    if mode == "square_only":
        square = infer_square_spatial_shape(query_len)
        if square is None:
            return _shape_info(None, "none", "spatial_shape_missing")
        for mapping in (metadata, transformer_options):
            runtime = _runtime_shape_from_mapping(query_len, mapping)
            if runtime is not None:
                if runtime.shape is None:
                    return runtime
                if runtime.shape != square:
                    return _shape_info(None, "runtime_metadata", "spatial_shape_ambiguous")
        return _shape_info(square, "square_legacy")

    found = []
    for mapping in (metadata, transformer_options):
        runtime_shape = _runtime_shape_from_mapping(query_len, mapping)
        if runtime_shape is not None:
            if runtime_shape.shape is None:
                return runtime_shape
            found.append(runtime_shape)
    if len({item.shape for item in found}) > 1:
        return _shape_info(None, "runtime_metadata", "spatial_shape_ambiguous")
    if found:
        return found[0]
    return _shape_info(None, "none", "spatial_shape_missing")


def progress_from_sigmas(transformer_options: dict[str, Any]) -> ProgressInfo | None:
    sigmas = transformer_options.get("sigmas")
    sample_sigmas = transformer_options.get("sample_sigmas")
    if sigmas is None or sample_sigmas is None:
        return None
    if not torch.is_tensor(sigmas) or not torch.is_tensor(sample_sigmas):
        return None
    if sigmas.numel() == 0 or sample_sigmas.numel() < 2:
        return None

    sigma = sigmas.detach().float().flatten()[0].to(device=sample_sigmas.device)
    candidates = sample_sigmas.detach().float().flatten()
    matches = torch.where(torch.isclose(candidates, sigma, rtol=1e-4, atol=1e-5))[0]
    if matches.numel() > 0:
        index = int(matches[0].item())
    else:
        index = int(torch.argmin((candidates - sigma).abs()).item())
        if torch.abs(candidates[index] - sigma) > max(1e-5, float(torch.abs(sigma).item()) * 1e-4):
            return None

    num_steps = max(int(candidates.numel()) - 1, 1)
    last_index = max(num_steps - 1, 1)
    index = min(index, num_steps - 1)
    progress = min(max(index / last_index, 0.0), 1.0)
    return ProgressInfo(
        index=index,
        num_steps=num_steps,
        last_index=last_index,
        progress=progress,
        sigma=float(sigma.item()),
    )


def schedule_alphas(config: AFMConfig, progress: float, entropy_value: float | None = None) -> tuple[float, float]:
    strength = float(config.strength)
    if config.schedule == "curve":
        lf_gain = 1.0 - progress
        hf_gain = progress
    elif config.schedule == "lf_only":
        lf_gain = 1.0
        hf_gain = 0.0
    elif config.schedule == "hf_only":
        lf_gain = 0.0
        hf_gain = 1.0
    elif config.schedule == "constant":
        lf_gain = 1.0
        hf_gain = 1.0
    else:
        raise ValueError(f"Unsupported AFM schedule: {config.schedule!r}")

    if config.entropy_gate and entropy_value is not None:
        entropy_value = min(max(float(entropy_value), 0.0), 1.0)
        return (
            1.0 + strength * lf_gain * (1.0 + config.beta * entropy_value),
            1.0 + strength * hf_gain * (1.0 + config.gamma * (1.0 - entropy_value)),
        )
    return 1.0 + strength * lf_gain, 1.0 + strength * hf_gain


def selected_branch_indices(batch: int, cond_or_uncond: list[int] | None, branch_mode: str, device: torch.device) -> torch.Tensor:
    if branch_mode == "both":
        return torch.arange(batch, device=device)
    if not cond_or_uncond:
        return torch.arange(0, 0, device=device)
    chunks = len(cond_or_uncond)
    if chunks <= 0 or batch % chunks != 0:
        return torch.arange(0, 0, device=device)
    per_chunk = batch // chunks
    selected: list[int] = []
    for chunk_index, branch in enumerate(cond_or_uncond):
        if branch_mode == "positive_only" and branch != 0:
            continue
        if branch_mode == "negative_only" and branch != 1:
            continue
        selected.extend(range(chunk_index * per_chunk, (chunk_index + 1) * per_chunk))
    return torch.tensor(selected, dtype=torch.long, device=device)


def _branch_indices(batch: int, cond_or_uncond: list[int] | None, branch_name: str) -> list[int]:
    if not cond_or_uncond:
        return []
    branch_value = 0 if branch_name == "positive" else 1
    chunks = len(cond_or_uncond)
    if chunks <= 0 or batch % chunks != 0:
        return []
    per_chunk = batch // chunks
    indices: list[int] = []
    for chunk_index, branch in enumerate(cond_or_uncond):
        if branch != branch_value:
            continue
        indices.extend(range(chunk_index * per_chunk, (chunk_index + 1) * per_chunk))
    return indices


def diagnostic_batch_positions(
    selected: torch.Tensor,
    batch: int,
    cond_or_uncond: list[int] | None,
    diagnostic_branch: str,
) -> list[tuple[str, list[int], list[int]]]:
    selected_indices = [int(i) for i in selected.detach().cpu().tolist()]
    selected_position_by_batch = {batch_index: pos for pos, batch_index in enumerate(selected_indices)}
    if diagnostic_branch == "selected_mean":
        return [("selected_mean", list(range(len(selected_indices))), selected_indices)]

    requested = ["negative", "positive"] if diagnostic_branch == "both_separate" else [diagnostic_branch]
    positions: list[tuple[str, list[int], list[int]]] = []
    for branch in requested:
        batch_indices = _branch_indices(batch, cond_or_uncond, branch)
        selected_batch_indices = [idx for idx in batch_indices if idx in selected_position_by_batch]
        if selected_batch_indices:
            positions.append((branch, [selected_position_by_batch[idx] for idx in selected_batch_indices], selected_batch_indices))
    if not positions and diagnostic_branch == "both_separate":
        return [("selected_mean", list(range(len(selected_indices))), selected_indices)]
    return positions


def _safe_metadata_value(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if torch.is_tensor(value):
        return {"tensor_shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, tuple | list):
        if all(item is None or isinstance(item, str | int | float | bool) for item in value):
            return list(value)
        return {"type": type(value).__name__, "len": len(value)}
    if isinstance(value, dict):
        return {"type": "dict", "count": len(value), "keys": [str(key) for key in list(value.keys())[:16]]}
    return str(value)


def discover_transformer_metadata(transformer_options: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    metadata = {
        key: _safe_metadata_value(transformer_options[key])
        for key in TRANSFORMER_METADATA_KEYS
        if key in transformer_options
    }
    block = metadata.get("block")
    if isinstance(block, list) and block:
        block_id = ":".join(str(part) for part in block)
    elif "block_id" in metadata:
        block_id = str(metadata["block_id"])
    elif "block_path" in metadata:
        block_id = str(metadata["block_path"])
    elif "module_path" in metadata:
        block_id = str(metadata["module_path"])
    elif "block_index" in metadata:
        block_id = str(metadata["block_index"])
    elif "transformer_index" in metadata:
        block_id = str(metadata["transformer_index"])
    else:
        block_id = "unknown"
    return block_id, metadata


def _metadata_text(metadata: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = metadata.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            text = value.strip()
            if text:
                return text
        elif isinstance(value, int):
            return str(value)
    return None


def _metadata_int(metadata: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                continue
    return None


def scope_identity_from_metadata(block_id: str, metadata: dict[str, Any]) -> ScopeIdentity:
    block_path = _metadata_text(metadata, "block_path", "module_path")
    module_class = _metadata_text(metadata, "module_class")
    block_index = _metadata_int(metadata, "block_index", "transformer_index")
    stage_tag = _metadata_text(metadata, "stage_tag", "stage")
    if stage_tag is None:
        stage_tag = "unclassified"
    metadata_source = "transformer_options" if metadata else "fallback"
    fallback_reason = None if metadata else "missing_transformer_metadata"
    return ScopeIdentity(
        block_id=block_id,
        block_path=block_path,
        module_class=module_class,
        block_index=block_index,
        stage_tag=stage_tag,
        metadata_source=metadata_source,
        fallback_reason=fallback_reason,
    )


def parse_scope_tokens(spec: str | None) -> set[str]:
    if spec is None:
        return set()
    normalized = str(spec).strip()
    if not normalized or normalized.lower() == "all":
        return set()
    tokens = {part.strip() for part in normalized.split(",") if part.strip()}
    return tokens


def _scope_entry_is_encoder_candidate(entry: dict[str, Any]) -> bool:
    if entry.get("encoder_equivalent") is True or entry.get("candidate") is True:
        return True
    stage = str(entry.get("stage_tag", "")).strip().lower()
    if stage in {"encoder_candidate", "encoder_equivalent"}:
        return True
    labels = entry.get("labels")
    if isinstance(labels, list) and any(str(label).strip().lower() in {"encoder_candidate", "encoder_equivalent"} for label in labels):
        return True
    return False


def _scope_entry_values(entry: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    for key in ("scope_id", "block_id", "block_path", "module_path", "stage_tag"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            values.add(value.strip())
    return values


def load_scope_map_entries(path: str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        entries = data.get("entries", [])
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError(f"Unsupported AFM scope map format: {type(data).__name__}")
    if not isinstance(entries, list):
        raise ValueError("AFM scope map 'entries' must be a list")
    return [entry for entry in entries if isinstance(entry, dict)]


class ScopeMatcher:
    def __init__(self, config: AFMConfig):
        self.config = config
        self.block_tokens = parse_scope_tokens(config.block_scope)
        self.stage_tokens = parse_scope_tokens(config.stage_scope)
        self.load_error: str | None = None
        try:
            self.map_entries = load_scope_map_entries(config.scope_map_path) if config.scope_mode == "encoder_equivalent" else []
        except Exception as exc:
            if config.fail_mode == "raise":
                raise
            self.map_entries = []
            self.load_error = f"{type(exc).__name__}: {exc}"
        self.encoder_candidate_tokens: set[str] = set()
        self.map_tokens: set[str] = set()
        for entry in self.map_entries:
            values = _scope_entry_values(entry)
            self.map_tokens.update(values)
            if _scope_entry_is_encoder_candidate(entry):
                self.encoder_candidate_tokens.update(values)

    def select(self, identity: ScopeIdentity) -> ScopeSelection:
        if self.config.scope_mode in ("all", "target_call_indices"):
            return ScopeSelection(True, identity.block_id, None)
        if self.config.scope_mode == "block_scope":
            return self._select_block_scope(identity)
        if self.config.scope_mode == "encoder_equivalent":
            return self._select_encoder_equivalent(identity)
        return ScopeSelection(False, identity.block_id, "unsupported_scope_mode")

    def _identity_tokens(self, identity: ScopeIdentity) -> set[str]:
        tokens = {identity.block_id, identity.stage_tag}
        if identity.block_path:
            tokens.add(identity.block_path)
        if identity.module_class:
            tokens.add(identity.module_class)
        if identity.block_index is not None:
            tokens.add(str(identity.block_index))
        return {token for token in tokens if token}

    def _select_block_scope(self, identity: ScopeIdentity) -> ScopeSelection:
        identity_tokens = self._identity_tokens(identity)
        if self.block_tokens and identity_tokens.intersection(self.block_tokens):
            return ScopeSelection(True, identity.block_id, None)
        if self.stage_tokens and identity.stage_tag in self.stage_tokens:
            return ScopeSelection(True, identity.block_id, None)
        if not self.block_tokens and not self.stage_tokens:
            return ScopeSelection(False, identity.block_id, "empty_block_scope")
        return ScopeSelection(False, identity.block_id, "block_scope_not_selected")

    def _select_encoder_equivalent(self, identity: ScopeIdentity) -> ScopeSelection:
        identity_tokens = self._identity_tokens(identity)
        if self.load_error is not None:
            return ScopeSelection(False, identity.block_id, "scope_map_load_failed")
        candidates = [entry for entry in self.map_entries if _scope_entry_is_encoder_candidate(entry)]
        if not candidates:
            return ScopeSelection(False, identity.block_id, "no_encoder_equivalent_candidates")
        # A candidate is a structured identity, never a bag of shared stage/class tokens.
        for entry in candidates:
            if entry.get("match_type") == "stage" and entry.get("stage_tag") == identity.stage_tag:
                return ScopeSelection(True, identity.block_id, None)
            constraints = []
            for key, actual in (("block_id", identity.block_id), ("block_path", identity.block_path),
                                ("module_path", identity.block_path), ("block_index", identity.block_index)):
                if entry.get(key) is not None:
                    constraints.append(str(entry[key]) == str(actual))
            if constraints and all(constraints):
                return ScopeSelection(True, identity.block_id, None)
        return ScopeSelection(False, identity.block_id, "encoder_equivalent_not_selected")


def stage_tag_for_block(block_index: int, block_count: int) -> str:
    if block_count <= 0:
        return "unclassified"
    third = max(block_count / 3.0, 1.0)
    if block_index < third:
        return "early"
    if block_index < third * 2.0:
        return "middle"
    return "late"


def _candidate_record(source: str, shape: tuple[int, int]) -> dict[str, Any]:
    return {
        "source": source,
        "afm_spatial_shape": [int(shape[0]), int(shape[1])],
    }


def _append_unique_shape_candidate(
    candidates: list[dict[str, Any]],
    seen_shapes: set[tuple[int, int]],
    source: str,
    height: Any,
    width: Any,
) -> None:
    shape = _shape_from_pair(height, width)
    if shape is None or shape in seen_shapes:
        return
    seen_shapes.add(shape)
    candidates.append(_candidate_record(source, shape))


def _spatial_shape_candidates_from_call(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen_shapes: set[tuple[int, int]] = set()
    rope_emb = kwargs.get("rope_emb")
    if isinstance(rope_emb, dict):
        for key in ("afm_spatial_shape", "spatial_shape", "latent_shape"):
            value = rope_emb.get(key)
            if isinstance(value, (list, tuple)) and len(value) == 2:
                _append_unique_shape_candidate(candidates, seen_shapes, f"rope_emb:{key}", value[0], value[1])
        _append_unique_shape_candidate(
            candidates,
            seen_shapes,
            "rope_emb:latent_hw",
            rope_emb.get("latent_height"),
            rope_emb.get("latent_width"),
        )
        _append_unique_shape_candidate(
            candidates,
            seen_shapes,
            "rope_emb:spatial_hw",
            rope_emb.get("spatial_height"),
            rope_emb.get("spatial_width"),
        )
    return candidates


class AnimaAFMBlockMetadataWrapper(nn.Module):
    def __init__(self, original: nn.Module, block_index: int, block_count: int, block_path: str, original_forward=None):
        super().__init__()
        self.module_class = type(original).__name__
        self.original_forward = original_forward if original_forward is not None else original.forward
        self.block_index = int(block_index)
        self.block_count = int(block_count)
        self.block_path = block_path
        self.stage_tag = stage_tag_for_block(self.block_index, self.block_count)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        transformer_options = kwargs.get("transformer_options")
        created_options = False
        if transformer_options is None:
            transformer_options = {}
            kwargs["transformer_options"] = transformer_options
            created_options = True
        if not isinstance(transformer_options, dict):
            return self.original_forward(*args, **kwargs)

        patch_values = {
            "_anima_afm_cross_attention": _AFM_CROSS_ATTENTION,
            "block": ("blocks", self.block_index, "cross_attn"),
            "block_id": f"blocks.{self.block_index}.cross_attn",
            "block_index": self.block_index,
            "module_path": self.block_path,
            "block_path": self.block_path,
            "module_class": self.module_class,
            "stage_tag": self.stage_tag,
            "afm_scope": self.stage_tag,
        }
        shape_candidates = _spatial_shape_candidates_from_call(args, kwargs)
        if shape_candidates:
            existing_candidates = transformer_options.get("afm_spatial_shape_candidates")
            if isinstance(existing_candidates, list):
                patch_values["afm_spatial_shape_candidates"] = [*existing_candidates, *shape_candidates]
            else:
                patch_values["afm_spatial_shape_candidates"] = shape_candidates
        previous = {key: transformer_options.get(key, None) for key in patch_values}
        missing = {key for key in patch_values if key not in transformer_options}
        transformer_options.update(patch_values)
        try:
            return self.original_forward(*args, **kwargs)
        finally:
            for key, value in previous.items():
                if key in missing:
                    transformer_options.pop(key, None)
                else:
                    transformer_options[key] = value


def install_anima_block_metadata_wrappers(model_patcher: Any) -> int:
    try:
        diffusion_model = model_patcher.get_model_object("diffusion_model")
    except Exception:
        diffusion_model = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    if diffusion_model is None or not hasattr(diffusion_model, "blocks"):
        return 0
    blocks = getattr(diffusion_model, "blocks")
    try:
        block_count = len(blocks)
    except TypeError:
        return 0
    if not hasattr(model_patcher, "add_object_patch"):
        return 0

    installed = 0
    for index in range(block_count):
        block = blocks[index]
        if not hasattr(block, "cross_attn"):
            continue
        original = block.cross_attn
        block_path = f"diffusion_model.blocks.{index}.cross_attn"
        path = f"{block_path}.forward"
        previous = getattr(model_patcher, "object_patches", {}).get(path, original.forward)
        owner = getattr(previous, "__self__", None)
        if isinstance(owner, AnimaAFMBlockMetadataWrapper):
            previous = owner.original_forward
        wrapper = AnimaAFMBlockMetadataWrapper(
            original=original,
            block_index=index,
            block_count=block_count,
            block_path=block_path,
            original_forward=previous,
        )
        # Keep weight paths stable for ComfyUI's dynamic VRAM loader.
        model_patcher.add_object_patch(path, wrapper.forward)
        installed += 1
    return installed


def _counter_dict(counter: Counter[str]) -> dict[str, int]:
    return {key: int(value) for key, value in counter.items()}


def _counter_key_dict(counter: Counter[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: item[0])}


def parse_call_index_scope(spec: str) -> set[int] | None:
    normalized = str(spec).strip().lower()
    if normalized == "all":
        return None
    if not normalized:
        raise ValueError("call index scope must be 'all' or a comma-separated list of non-negative integers/ranges")

    indices: set[int] = set()
    for raw_part in normalized.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Invalid call index scope entry in {spec!r}")
        if "-" in part:
            start_text, sep, end_text = part.partition("-")
            if not sep or not start_text or not end_text:
                raise ValueError(f"Invalid call index range: {part!r}")
            try:
                start = int(start_text)
                end = int(end_text)
            except ValueError as exc:
                raise ValueError(f"Invalid call index range: {part!r}") from exc
            if start < 0 or end < 0:
                raise ValueError("call index scope entries must be non-negative")
            if end < start:
                raise ValueError(f"Invalid descending call index range: {part!r}")
            indices.update(range(start, end + 1))
        else:
            try:
                index = int(part)
            except ValueError as exc:
                raise ValueError(f"Invalid call index scope entry: {part!r}") from exc
            if index < 0:
                raise ValueError("call index scope entries must be non-negative")
            indices.add(index)
    return indices


def estimate_logits_mib(batch: int, heads: int, query_len: int, text_len: int, bytes_per: int = 4) -> float:
    return batch * heads * query_len * text_len * bytes_per / (1024**2)


def estimate_peak_mib(logits_mib: float, peak_multiplier: float = 8.0) -> float:
    return float(logits_mib) * peak_multiplier


def estimate_attention_memory(
    selected_batch: int,
    heads: int,
    query_len: int,
    text_len: int,
    bytes_per: int = 4,
    peak_multiplier: float = 8.0,
) -> MemoryEstimate:
    logits_mib = estimate_logits_mib(selected_batch, heads, query_len, text_len, bytes_per)
    complex_bytes = bytes_per * 2
    fft_complex_mib = estimate_logits_mib(selected_batch, heads, query_len, text_len, complex_bytes)
    peak_multiplier = max(8.0, float(peak_multiplier))
    estimated_peak_mib = estimate_peak_mib(logits_mib, peak_multiplier)
    return MemoryEstimate(
        selected_batch=int(selected_batch),
        heads=int(heads),
        query_len=int(query_len),
        text_len=int(text_len),
        bytes_per=int(bytes_per),
        logits_mib=logits_mib,
        fft_complex_mib=fft_complex_mib,
        edited_spectrum_mib=fft_complex_mib,
        restored_logits_mib=logits_mib,
        softmax_probs_mib=logits_mib,
        peak_multiplier=peak_multiplier,
        estimated_peak_mib=estimated_peak_mib,
    )


def memory_estimate_record(logits_mib: float | None, peak_mib: float | None, peak_multiplier: float = 8.0) -> dict[str, Any] | None:
    if logits_mib is None or peak_mib is None:
        return None
    return {
        "logits_mib": logits_mib,
        "peak_multiplier": peak_multiplier,
        "estimated_peak_mib": peak_mib,
        "method": "live_tensor_lifetime_estimate_workspace_excluded",
        "notes": (
            "Includes logits, edited/restored logits, softmax probabilities, and FFT spectrum "
            "as an estimate excluding backend FFT/GEMM workspace and allocator overhead."
        ),
    }


class AFMFallback(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def maybe_repeat_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kwargs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, GQAInfo]:
    q_heads = int(q.shape[1])
    k_heads = int(k.shape[1])
    v_heads = int(v.shape[1])
    if q_heads == k_heads == v_heads:
        return q, k, v, GQAInfo(False, 1, q_heads, k_heads, k_heads)

    if not bool(kwargs.get("enable_gqa", False)):
        raise AFMFallback("head_mismatch")
    if k_heads != v_heads or k_heads <= 0 or q_heads % k_heads != 0:
        raise AFMFallback("gqa_head_mismatch")

    repeats = q_heads // k_heads
    return (
        q,
        k.repeat_interleave(repeats, dim=1),
        v.repeat_interleave(repeats, dim=1),
        GQAInfo(True, repeats, q_heads, k_heads, q_heads),
    )


def shape_key(q: torch.Tensor, k: torch.Tensor) -> str:
    return f"q{int(q.shape[-2])},k{int(k.shape[-2])},h{int(q.shape[1])},d{int(q.shape[-1])}"


def radial_low_high_masks(
    height: int,
    width: int,
    cutoff: float,
    soft_mask: bool,
    mask_width: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    fy = torch.fft.fftfreq(height, device=device)
    fx = torch.fft.fftfreq(width, device=device)
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    radius = torch.sqrt(xx.square() + yy.square())
    radius = radius / math.sqrt(0.5)
    if soft_mask and mask_width > 0.0:
        half_width = mask_width * 0.5
        lower = cutoff - half_width
        upper = cutoff + half_width
        low = torch.empty_like(radius)
        low[radius <= lower] = 1.0
        low[radius >= upper] = 0.0
        transition = (radius > lower) & (radius < upper)
        if transition.any():
            t = (radius[transition] - lower) / max(upper - lower, 1e-6)
            low[transition] = 0.5 * (1.0 + torch.cos(math.pi * t))
    else:
        low = (radius <= cutoff).to(dtype=torch.float32)
    low = low.to(dtype=dtype)
    high = (1.0 - low).to(dtype=dtype)
    return low, high


def normalized_token_entropy(logits: torch.Tensor) -> float:
    text_len = logits.shape[-1]
    if text_len <= 1:
        return 0.0
    probs = torch.softmax(logits.float(), dim=-1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
    return float((entropy / math.log(text_len)).mean().detach().cpu().item())


def edit_logits_fft(
    logits: torch.Tensor,
    spatial_shape: tuple[int, int],
    alpha_lf: float,
    alpha_hf: float,
    config: AFMConfig,
) -> torch.Tensor:
    batch, heads, query_len, text_len = logits.shape
    height, width = spatial_shape
    if height * width != query_len:
        raise ValueError(f"spatial_shape {spatial_shape} does not match query_len {query_len}")

    compute = logits.float()
    maps = compute.reshape(batch, heads, height, width, text_len).permute(0, 1, 4, 2, 3)
    spectrum = torch.fft.fft2(maps, dim=(-2, -1))
    low, high = radial_low_high_masks(
        height,
        width,
        config.cutoff,
        config.soft_mask,
        config.mask_width,
        device=logits.device,
        dtype=compute.dtype,
    )
    scale = alpha_lf * low + alpha_hf * high
    edited = spectrum * scale
    if config.preserve_dc:
        edited[..., 0, 0] = spectrum[..., 0, 0]
    restored = torch.fft.ifft2(edited, dim=(-2, -1)).real
    return restored.permute(0, 1, 3, 4, 2).reshape(batch, heads, query_len, text_len).to(dtype=logits.dtype)


def attention_from_edited_logits(
    logits: torch.Tensor,
    value: torch.Tensor,
    heads: int,
    skip_output_reshape: bool,
) -> torch.Tensor:
    with torch.autocast(device_type=logits.device.type, enabled=False):
        attn = torch.softmax(logits.float(), dim=-1).to(value.dtype)
        out = torch.matmul(attn, value)
    if skip_output_reshape:
        return out
    batch, _, query_len, head_dim = out.shape
    return out.transpose(1, 2).reshape(batch, query_len, heads * head_dim)


def topk_concentration_map_from_logits(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    probs = torch.softmax(logits.float(), dim=-1)
    k = min(int(top_k), int(probs.shape[-1]))
    return torch.topk(probs, k=k, dim=-1).values.mean(dim=-1)


def hf_ratio_from_concentration(concentration: torch.Tensor, spatial_shape: tuple[int, int], cutoff: float) -> float:
    height, width = spatial_shape
    maps = concentration.float().reshape(concentration.shape[0], concentration.shape[1], height, width)
    maps = maps - maps.mean(dim=(-2, -1), keepdim=True)
    spectrum = torch.fft.fft2(maps, dim=(-2, -1))
    power = spectrum.abs().square()
    power = power / power.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    _, high = radial_low_high_masks(height, width, cutoff, False, 0.0, concentration.device, power.dtype)
    return float((power * high).sum(dim=(-2, -1)).mean().detach().cpu().item())


def sampled_spectral_diagnostics(
    before: torch.Tensor,
    after: torch.Tensor,
    spatial_shape: tuple[int, int],
    config: AFMConfig,
    selected: torch.Tensor,
    full_batch: int,
    cond_or_uncond: list[int] | None,
    edit_applied: bool = True,
) -> list[SpectralDiagnostic]:
    diagnostics: list[SpectralDiagnostic] = []
    for branch, positions, batch_indices in diagnostic_batch_positions(
        selected,
        full_batch,
        cond_or_uncond,
        config.diagnostic_branch,
    ):
        if not positions:
            continue
        if config.spectral_diag == "sampled":
            positions = positions[: config.diagnostic_max_batches]
            batch_indices = batch_indices[: config.diagnostic_max_batches]
        index = torch.tensor(positions, dtype=torch.long, device=before.device)
        before_branch = before.index_select(0, index)
        after_branch = after.index_select(0, index)
        if config.spectral_diag == "sampled":
            heads = min(int(before_branch.shape[1]), config.diagnostic_max_heads)
            before_branch = before_branch[:, :heads]
            after_branch = after_branch[:, :heads]
        with torch.no_grad():
            conc_before = topk_concentration_map_from_logits(before_branch, config.diagnostic_top_k)
            conc_after = topk_concentration_map_from_logits(after_branch, config.diagnostic_top_k)
            metric_defined = True
            for concentration in (conc_before, conc_after):
                centered = concentration - concentration.mean(dim=-1, keepdim=True)
                # Parseval: fft2 total energy = query count * spatial energy.
                energy = centered.square().sum(dim=-1) * concentration.shape[-1]
                metric_defined = metric_defined and bool((torch.isfinite(energy) & (energy > 1e-8)).all())
            rho_before = hf_ratio_from_concentration(conc_before, spatial_shape, config.cutoff)
            rho_after = hf_ratio_from_concentration(conc_after, spatial_shape, config.cutoff)
            probs_before = torch.softmax(before_branch.float(), dim=-1)
            probs_after = torch.softmax(after_branch.float(), dim=-1)
            attn_delta = (probs_after - probs_before).abs()
            diagnostics.append(SpectralDiagnostic(
                branch=branch,
                batch_indices=batch_indices,
                rho_before=rho_before,
                rho_after=rho_after,
                delta_rho=rho_after - rho_before,
                attn_delta_mean=float(attn_delta.mean().detach().cpu().item()),
                attn_delta_max=float(attn_delta.max().detach().cpu().item()),
                edit_applied=edit_applied,
                metric_defined=metric_defined,
                metric_undefined_reason=None if metric_defined else "zero_or_nonfinite_centered_energy",
            ))
    return diagnostics


class AnimaAFMAttentionOverride:
    def __init__(self, config: AFMConfig):
        config.validate()
        self.config = config
        self.stats = AFMRuntimeStats()
        self.run_id = f"afm-{id(self):x}"
        self._diagnostic_call_indices = parse_call_index_scope(config.diagnostic_call_indices)
        self._target_call_indices = parse_call_index_scope(config.target_call_indices)
        self._scope_matcher = ScopeMatcher(config)
        self._evaluation_call_index: int | None = None
        self.model_evaluation_index = -1
        self.managed_lifecycle = False
        self.telemetry_errors = 0
        self.sampling_status = "unmanaged"
        self.sampling_error_type = None

    def begin_model_evaluation(self) -> None:
        self._evaluation_call_index = 0
        self.model_evaluation_index += 1

    def finalize(self) -> None:
        if self.managed_lifecycle:
            for step_index in sorted(self.stats.steps):
                self._finalize_step(step_index, "outer_sampling_finished")
        elif self.stats.active_step_index is not None:
            self._finalize_step(self.stats.active_step_index, "finalize_called")
        self._log_run_final_summary()

    def _step_for(self, progress: ProgressInfo) -> StepStats:
        active = self.stats.active_step_index
        if not self.managed_lifecycle and active is not None and active != progress.index:
            self._finalize_step(active, "step_change")
        self.stats.active_step_index = progress.index
        return self.stats.step_for(progress)

    def _finalize_step(self, step_index: int, final_reason: str) -> None:
        if step_index in self.stats.finalized_steps:
            return
        step = self.stats.steps.get(step_index)
        if step is None:
            return
        progress = ProgressInfo(
            index=step.index,
            num_steps=step.num_steps,
            last_index=step.last_index,
            progress=step.progress,
            sigma=step.sigma,
        )
        if self.config.debug_level != "off":
            self._log_step_summary(step, "step_final_summary", progress, final_reason, final_reason=final_reason)
        self.stats.finalized_steps.add(step_index)
        if step.total_calls > 0 and step_index != step.last_index and self.stats.expected_total_calls_per_step is None:
            self.stats.expected_total_calls_per_step = step.total_calls

    def _maybe_finalize_current_step(self, progress: ProgressInfo | None) -> None:
        if self.managed_lifecycle:
            return
        if progress is None or progress.index != progress.last_index:
            return
        expected = self.stats.expected_total_calls_per_step
        if expected is None:
            return
        step = self.stats.steps.get(progress.index)
        if step is None or step.total_calls < expected:
            return
        self._finalize_step(progress.index, "expected_call_count_reached")

    def _target_call_selected(self, eligible_call_index: int) -> bool:
        return self._target_call_indices is None or eligible_call_index in self._target_call_indices

    def _diagnostic_call_selected(self, eligible_call_index: int) -> bool:
        return self._diagnostic_call_indices is None or eligible_call_index in self._diagnostic_call_indices

    def _update_peak_estimate(
        self,
        step: StepStats,
        estimated_logits_mib: float,
        memory_estimate: dict[str, Any] | None = None,
    ) -> float:
        estimated_peak_mib = float(memory_estimate["estimated_peak_mib"]) if memory_estimate is not None else estimate_peak_mib(estimated_logits_mib)
        if estimated_peak_mib >= step.max_estimated_peak_mib and memory_estimate is not None:
            step.max_memory_estimate = memory_estimate
        step.max_estimated_logits_mib = max(step.max_estimated_logits_mib, estimated_logits_mib)
        step.max_estimated_peak_mib = max(step.max_estimated_peak_mib, estimated_peak_mib)
        return estimated_peak_mib

    def _record_spectral_diagnostics(
        self,
        step: StepStats,
        eligible_call_index: int,
        diagnostics: list[SpectralDiagnostic],
    ) -> None:
        for diagnostic in diagnostics:
            step.spectral_diagnostics[diagnostic.branch] = diagnostic
            step.spectral_diagnostic_records.append((eligible_call_index, diagnostic))
            step.rho_before = diagnostic.rho_before if diagnostic.metric_defined else None
            step.rho_after = diagnostic.rho_after if diagnostic.metric_defined else None
            step.delta_rho = diagnostic.delta_rho if diagnostic.metric_defined else None
            step.max_attn_delta = max(step.max_attn_delta or 0.0, diagnostic.attn_delta_max)

    def _unselected_indices(self, batch: int, selected: torch.Tensor) -> torch.Tensor:
        selected_set = set(int(index) for index in selected.detach().cpu().tolist())
        unselected = [index for index in range(batch) if index not in selected_set]
        return torch.tensor(unselected, dtype=torch.long, device=selected.device)

    def _emit_text(self, message: str, *args: Any) -> None:
        if self.config.debug_format in ("text", "both"):
            LOGGER.info(message, *args)

    def _emit_jsonl(self, record: dict[str, Any]) -> None:
        if self.config.debug_format in ("jsonl", "both"):
            line = json.dumps(record, sort_keys=True, separators=(",", ":"))
            LOGGER.info(line)
            if self.config.jsonl_path:
                path = Path(self.config.jsonl_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.write("\n")

    def _record_base(self, record_type: str, progress: ProgressInfo | None) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema_version": 2,
            "record_type": record_type,
            "run_id": self.run_id,
            "model_evaluation_index": self.model_evaluation_index,
            "sampling_status": self.sampling_status,
            "sampling_error_type": self.sampling_error_type,
            "telemetry_errors": self.telemetry_errors,
        }
        if progress is not None:
            record.update({
                "step_index": progress.index,
                "num_steps": progress.num_steps,
                "last_index": progress.last_index,
                "u": progress.progress,
                "sigma": progress.sigma,
            })
        return record

    def _spatial_config_record(self) -> dict[str, Any]:
        return {
            "spatial_shape_mode": self.config.spatial_shape_mode,
            "image_width": int(self.config.image_width),
            "image_height": int(self.config.image_height),
            "latent_width": int(self.config.latent_width),
            "latent_height": int(self.config.latent_height),
            "latent_downscale": int(self.config.latent_downscale),
            "aspect_tolerance": float(self.config.aspect_tolerance),
        }

    def _summarize_transformer_options(self, transformer_options: dict[str, Any]) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for key in list(transformer_options.keys())[:24]:
            summary[str(key)] = _safe_metadata_value(transformer_options[key])
        return summary

    def _maybe_log_metadata_discovery(
        self,
        kwargs: dict[str, Any],
        transformer_options: dict[str, Any],
        progress: ProgressInfo,
        eligible_call_index: int,
        block_id: str,
        metadata: dict[str, Any],
    ) -> None:
        if self.stats.metadata_discovery_emitted or self.config.debug_level == "off":
            return
        metadata_available = bool(metadata)
        status = "found" if metadata_available else "not_found"
        safe_options = self._summarize_transformer_options(transformer_options)
        record = self._record_base("metadata_discovery", progress)
        record.update({
            "kwargs_keys": [str(key) for key in kwargs.keys()],
            "transformer_option_keys": [str(key) for key in transformer_options.keys()],
            "transformer_options_keys": [str(key) for key in transformer_options.keys()],
            "safe_transformer_options": safe_options,
            "transformer_options_summary": safe_options,
            "eligible_call_to_block": {str(eligible_call_index): block_id},
            "metadata_available": metadata_available,
            "metadata_status": status,
        })
        if status == "not_found":
            record["message"] = "No useful transformer block/module identity found; call-index targeting remains primary."
        self._emit_jsonl(record)
        self.stats.metadata_discovery_emitted = True

    def _log_scope_discovery_call(self, context: AttentionCallContext) -> None:
        if self.config.debug_level == "off":
            return
        if self.config.mode != "discover" and self.config.debug_level != "verbose":
            return
        identity = context.scope_identity
        record = self._record_base("afm_scope_discovery_call", context.progress)
        record.update({
            "eligible_call_index": context.eligible_call_index,
            "global_call_index": context.step.total_calls - 1,
            "block_id": context.block_id,
            "block_path": identity.block_path,
            "module_class": identity.module_class,
            "block_index": identity.block_index,
            "stage_tag": identity.stage_tag,
            "attention_kind": "cross",
            "branch": context.cond_or_uncond,
            "cond_or_uncond": context.cond_or_uncond,
            "q_shape": list(context.q.shape),
            "k_shape": list(context.k.shape),
            "v_shape": list(context.v.shape),
            "spatial_shape": list(context.spatial_shape),
            "spatial_shape_source": context.spatial_shape_source,
            "spatial_shape_reason": context.spatial_shape_reason,
            "spatial_shape_aspect_error": context.spatial_shape_aspect_error,
            "text_len": context.text_len,
            "target_call_selected": context.target_call_selected,
            "scope_mode": self.config.scope_mode,
            "scope_selected": context.scope_selected,
            "scope_id": context.scope_id,
            "scope_reject_reason": context.scope_reject_reason,
            "metadata_source": identity.metadata_source,
            "fallback_reason": identity.fallback_reason,
            "metadata": context.metadata,
        })
        record.update(self._spatial_config_record())
        self._emit_jsonl(record)

    def _spectral_summary(self, step: StepStats) -> dict[str, Any]:
        records = [(index, diagnostic) for index, diagnostic in step.spectral_diagnostic_records if diagnostic.metric_defined]
        undefined_count = len(step.spectral_diagnostic_records) - len(records)
        if not records:
            return {
                "spectral_diag_count": 0,
                "spectral_undefined_count": undefined_count,
                "spectral_emitted_count": len(step.spectral_diagnostic_records),
                "spectral_delta_rho_mean": None,
                "spectral_delta_rho_min": None,
                "spectral_delta_rho_max": None,
                "spectral_by_call_branch": {},
            }

        deltas = [diagnostic.delta_rho for _, diagnostic in records]
        by_key: dict[str, list[SpectralDiagnostic]] = {}
        for eligible_call_index, diagnostic in records:
            by_key.setdefault(f"{eligible_call_index}/{diagnostic.branch}", []).append(diagnostic)

        return {
            "spectral_diag_count": len(records),
            "spectral_undefined_count": undefined_count,
            "spectral_emitted_count": len(step.spectral_diagnostic_records),
            "spectral_delta_rho_mean": sum(deltas) / len(deltas),
            "spectral_delta_rho_min": min(deltas),
            "spectral_delta_rho_max": max(deltas),
            "spectral_by_call_branch": {
                key: {
                    "n": len(items),
                    "delta_rho_mean": sum(item.delta_rho for item in items) / len(items),
                    "rho_before_mean": sum(item.rho_before for item in items) / len(items),
                    "rho_after_mean": sum(item.rho_after for item in items) / len(items),
                    "edit_applied": any(item.edit_applied for item in items),
                }
                for key, items in sorted(by_key.items())
            },
        }

    def _step_totals_record(self, step: StepStats) -> dict[str, Any]:
        spectral_summary = self._spectral_summary(step)
        return {
            "calls": step.total_calls,
            "eligible": step.eligible_calls,
            "edited": step.edited_calls,
            "observed": step.observed_calls,
            "target_skipped": step.target_skipped_calls,
            "scope_skipped": step.scope_skipped_calls,
            "fallbacks": step.fallback_calls,
            "fallback_reasons": _counter_dict(step.fallback_reasons),
            "fallback_suppressed_reasons": _counter_dict(step.fallback_suppressed_reasons),
            "eligible_call_indices": _counter_key_dict(step.eligible_call_indices),
            "shape_counts": _counter_dict(step.shape_counts),
            "max_estimated_logits_mib": step.max_estimated_logits_mib,
            "max_peak_mib": step.max_estimated_peak_mib,
            "memory_estimate": step.max_memory_estimate or memory_estimate_record(step.max_estimated_logits_mib, step.max_estimated_peak_mib),
            "max_logit_delta": step.max_logit_delta,
            "rho_before": None,
            "rho_after": None,
            "delta_rho": None,
            **spectral_summary,
        }

    def _log_run_final_summary(self) -> None:
        if self.stats.run_final_summary_emitted or self.config.debug_level == "off":
            return
        if not self.stats.steps and not self.managed_lifecycle:
            return
        last_step_index = max(self.stats.steps) if self.stats.steps else None
        record = self._record_base("run_final_summary", None)
        record.update({
            "last_step_index": last_step_index,
            "expected_total_calls_per_step": self.stats.expected_total_calls_per_step,
            "edited": self.stats.edited_calls,
            "observed": self.stats.observed_calls,
            "target_skipped": self.stats.target_skipped_calls,
            "scope_skipped": self.stats.scope_skipped_calls,
            "fallbacks": self.stats.fallback_calls,
            "fallback_reasons": dict(self.stats.fallback_reasons),
            "steps": {
                str(step_index): self._step_totals_record(step)
                for step_index, step in sorted(self.stats.steps.items())
            },
        })
        self._emit_text(
            "%s run_final_summary last_step_index=%s expected_total_calls_per_step=%s edited=%s observed=%s scope_skipped=%s fallbacks=%s",
            LOG_PREFIX,
            last_step_index,
            self.stats.expected_total_calls_per_step,
            self.stats.edited_calls,
            self.stats.observed_calls,
            self.stats.scope_skipped_calls,
            self.stats.fallback_calls,
        )
        self._emit_jsonl(record)
        self.stats.run_final_summary_emitted = True

    def __call__(self, original_func: Callable, *args: Any, **kwargs: Any) -> torch.Tensor:
        progress = self._progress_from_kwargs(kwargs)
        original_called = False
        original_result = None
        original_error = None
        def original_once(*call_args, **call_kwargs):
            nonlocal original_called, original_result, original_error
            if not original_called:
                original_called = True
                try:
                    original_result = original_func(*call_args, **call_kwargs)
                    if not self._handle_off_or_zero_original() and (not torch.is_tensor(original_result) or not bool(torch.isfinite(original_result).all())):
                        raise RuntimeError("Anima AFM stopped: nonfinite original attention output")
                except BaseException as exc:
                    original_error = exc
                    raise
            if original_error is not None:
                raise original_error
            return original_result
        try:
            result = self._call(original_once, *args, **kwargs)
        except Exception as exc:
            if original_error is not None or self.config.fail_mode == "raise":
                LOGGER.exception("%s attention override failed", LOG_PREFIX)
                raise
            if progress is not None:
                self._step_for(progress)
            self.stats.record_fallback(exc.reason if isinstance(exc, AFMFallback) else "oom_or_runtime_error", progress)
            LOGGER.warning("%s falling back after %s: %s", LOG_PREFIX, type(exc).__name__, exc)
            result = original_once(*args, **kwargs)
        self._maybe_finalize_current_step(progress)
        return result

    def _call(self, original_func: Callable, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self._handle_off_or_zero_original():
            return original_func(*args, **kwargs)

        try:
            context = self._prepare_context(original_func, args, kwargs)
        except AFMFallback as exc:
            progress = self._progress_from_kwargs(kwargs)
            return self._fallback(original_func, exc.reason, *args, progress=progress, **kwargs)

        if context.active_mode == "discover":
            return self._handle_observe_call(context)
        if not context.target_call_selected:
            return self._handle_target_skipped_call(context)
        if not context.scope_selected:
            return self._handle_scope_skipped_call(context)
        if context.active_mode == "observe":
            return self._handle_observe_call(context)
        return self._handle_edit_call(context)

    def _handle_off_or_zero_original(self) -> bool:
        return self.config.mode == "off" or (
            self.config.mode == "edit"
            and abs(float(self.config.strength)) == 0.0
            and self.config.zero_strength_mode == "original"
        )

    def _extract_raw_attention_args(self, args: tuple[Any, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        if len(args) < 4:
            raise AFMFallback("bad_rank")
        q, k, v, heads = args[:4]
        if not all(torch.is_tensor(t) and t.ndim == 4 for t in (q, k, v)):
            raise AFMFallback("bad_rank")
        if any(t.dtype not in (torch.float16, torch.bfloat16, torch.float32) for t in (q, k, v)) or len({t.dtype for t in (q,k,v)}) != 1:
            raise AFMFallback("unsupported_attention_dtype")
        if len({t.device for t in (q,k,v)}) != 1 or any(min(t.shape) <= 0 for t in (q,k,v)):
            raise AFMFallback("invalid_attention_shape")
        if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0] or k.shape[-2] != v.shape[-2] or q.shape[-1] != k.shape[-1] or int(heads) != q.shape[1]:
            raise AFMFallback("invalid_attention_shape")
        if not all(bool(torch.isfinite(t).all()) for t in (q,k,v)):
            raise AFMFallback("nonfinite_attention_input")
        return q, k, v, int(heads)

    def _prepare_context(self, original_func: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]) -> AttentionCallContext:
        q, k, v, heads = self._extract_raw_attention_args(args)
        transformer_options = kwargs.get("transformer_options") or {}
        scale = kwargs.get("scale")
        scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
        if not math.isfinite(scale):
            raise AFMFallback("nonfinite_attention_scale")
        progress = progress_from_sigmas(transformer_options)
        if progress is not None:
            self._step_for(progress).total_calls += 1
        if len(args) > 4 and args[4] is not None:
            raise AFMFallback("mask_shape_unsupported")
        if kwargs.get("mask") is not None:
            raise AFMFallback("mask_shape_unsupported")
        if not kwargs.get("skip_reshape", False):
            raise AFMFallback("not_skip_reshape")

        query_len = int(q.shape[-2])
        text_len = int(k.shape[-2])
        if query_len == text_len and transformer_options.get("_anima_afm_cross_attention") is not _AFM_CROSS_ATTENTION:
            raise AFMFallback("not_cross_attention")
        if progress is None:
            raise AFMFallback("missing_sigmas")
        if progress.progress < self.config.start_percent or progress.progress > self.config.end_percent:
            raise AFMFallback("progress_outside_window")

        batch = int(q.shape[0])
        cond_or_uncond = transformer_options.get("cond_or_uncond")
        selected = selected_branch_indices(batch, cond_or_uncond, self.config.branch_mode, q.device)
        if selected.numel() == 0:
            reason = "branch_layout_unknown" if self.config.branch_mode != "both" and not cond_or_uncond else "branch_not_selected"
            raise AFMFallback(reason)

        active_mode = self.config.mode
        if active_mode == "edit" and abs(float(self.config.strength)) == 0.0 and self.config.zero_strength_mode == "observe":
            active_mode = "observe"

        step = self._step_for(progress)
        eligible_call_index = step.eligible_calls if self._evaluation_call_index is None else self._evaluation_call_index
        block_id, metadata = discover_transformer_metadata(transformer_options)
        spatial_info = infer_spatial_shape(query_len, self.config, transformer_options, metadata)
        if spatial_info.shape is None:
            raise AFMFallback(spatial_info.reason)
        spatial_shape = spatial_info.shape
        scope_identity = scope_identity_from_metadata(block_id, metadata)
        scope_selection = self._scope_matcher.select(scope_identity)
        if self._evaluation_call_index is not None:
            self._evaluation_call_index += 1
        step.eligible_calls += 1
        step.eligible_call_indices[eligible_call_index] += 1
        step.shape_counts[shape_key(q, k)] += 1
        step.selected_counts[f"{int(selected.numel())}/{batch}"] += 1
        step.eligible_call_metadata[eligible_call_index] = {
            "block_id": block_id,
            "block_path": scope_identity.block_path,
            "module_class": scope_identity.module_class,
            "block_index": scope_identity.block_index,
            "stage_tag": scope_identity.stage_tag,
            "metadata_source": scope_identity.metadata_source,
            **metadata,
        }
        self._maybe_log_metadata_discovery(kwargs, transformer_options, progress, eligible_call_index, block_id, metadata)

        selected_indices = [int(index) for index in selected.detach().cpu().tolist()]
        return AttentionCallContext(
            original_func=original_func,
            args=args,
            kwargs=kwargs,
            q=q,
            k=k,
            v=v,
            heads=heads,
            scale=scale,
            transformer_options=transformer_options,
            progress=progress,
            step=step,
            batch=batch,
            query_len=query_len,
            text_len=text_len,
            spatial_shape=spatial_shape,
            spatial_shape_source=spatial_info.source,
            spatial_shape_reason=spatial_info.reason,
            spatial_shape_aspect_error=spatial_info.aspect_error,
            cond_or_uncond=cond_or_uncond,
            selected=selected,
            selected_indices=selected_indices,
            eligible_call_index=eligible_call_index,
            block_id=block_id,
            metadata=metadata,
            scope_identity=scope_identity,
            target_call_selected=self._target_call_selected(eligible_call_index),
            diagnostic_call_selected=self._diagnostic_call_selected(eligible_call_index),
            scope_selected=scope_selection.selected,
            scope_id=scope_selection.scope_id,
            scope_reject_reason=scope_selection.reject_reason,
            active_mode=active_mode,
        )

    def _compute_passthrough_diagnostics(self, context: AttentionCallContext, selected: torch.Tensor) -> list[SpectralDiagnostic]:
        if not self._should_run_spectral_diag(context.progress, context.eligible_call_index):
            return []
        diagnostics = []
        q_heads, k_heads, v_heads = (int(t.shape[1]) for t in (context.q, context.k, context.v))
        if k_heads != v_heads or q_heads % k_heads or (q_heads != k_heads and not context.kwargs.get("enable_gqa", False)):
            raise AFMFallback("gqa_head_mismatch")
        # Select each branch's batches and query heads before any QK allocation.
        for branch, positions, batch_indices in diagnostic_batch_positions(selected, context.batch, context.cond_or_uncond, self.config.diagnostic_branch):
            if self.config.spectral_diag == "sampled":
                batch_indices = batch_indices[:self.config.diagnostic_max_batches]
            if not batch_indices:
                continue
            heads = min(q_heads, self.config.diagnostic_max_heads) if self.config.spectral_diag == "sampled" else q_heads
            self._guard_allocation(context, len(batch_indices), heads, diagnostics=True)
            index = torch.tensor(batch_indices, device=context.q.device, dtype=torch.long)
            head_index = torch.arange(heads, device=context.q.device) // (q_heads // k_heads)
            q_diag = context.q[:, :heads].index_select(0, index)
            k_diag = context.k[index[:, None], head_index[None, :]]
            with torch.autocast(device_type=q_diag.device.type, enabled=False):
                logits = torch.matmul(q_diag.float(), k_diag.float().transpose(-2, -1)) * context.scale
            if not bool(torch.isfinite(logits).all()):
                raise AFMFallback("nonfinite_attention_logits")
            diagnostics.extend(sampled_spectral_diagnostics(logits, logits, context.spatial_shape, self.config,
                               index, context.batch, context.cond_or_uncond, edit_applied=False))
        return diagnostics

    def _guard_allocation(self, context: AttentionCallContext, batch: int, heads: int, diagnostics: bool = False) -> dict[str, Any]:
        estimate = estimate_attention_memory(batch, heads, context.query_len, context.text_len,
                    peak_multiplier=12.0 if diagnostics or self.config.spectral_diag != "off" else 8.0).to_record()
        # Branch copies, fp32 Q/K/V casts, GQA repeats and the output may coexist.
        qkv_elements = batch * heads * (context.query_len * context.q.shape[-1] +
                        context.text_len * (context.k.shape[-1] + context.v.shape[-1]))
        workspace = 3 * qkv_elements * 4 / (1024 ** 2)
        estimate["qkv_workspace_mib"] = workspace
        estimate["estimated_peak_mib"] += workspace
        self._update_peak_estimate(context.step, estimate["logits_mib"], estimate)
        self._enforce_memory_guards(context, context.q, context.k, estimate["logits_mib"], estimate["estimated_peak_mib"])
        return estimate

    def _handle_observe_call(self, context: AttentionCallContext) -> torch.Tensor:
        self.stats.observed_calls += 1
        context.step.observed_calls += 1
        memory_estimate = estimate_attention_memory(
            int(context.selected.numel()),
            int(context.q.shape[1]),
            context.query_len,
            context.text_len,
        ).to_record()
        estimated = memory_estimate["logits_mib"]
        estimated_peak = self._update_peak_estimate(context.step, estimated, memory_estimate)
        diagnostics = self._compute_passthrough_diagnostics(context, context.selected)
        self._record_spectral_diagnostics(context.step, context.eligible_call_index, diagnostics)
        out = context.original_func(*context.args, **context.kwargs)
        self._log_scope_discovery_call(context)
        self._log_eligible_from_context(context, context.active_mode, None, None, None, None, estimated, estimated_peak, None, diagnostics)
        return out

    def _handle_target_skipped_call(self, context: AttentionCallContext) -> torch.Tensor:
        self.stats.target_skipped_calls += 1
        context.step.target_skipped_calls += 1
        memory_estimate = estimate_attention_memory(
            int(context.selected.numel()),
            int(context.q.shape[1]),
            context.query_len,
            context.text_len,
        ).to_record()
        estimated = memory_estimate["logits_mib"]
        estimated_peak = self._update_peak_estimate(context.step, estimated, memory_estimate)
        diagnostics = self._compute_passthrough_diagnostics(context, context.selected)
        self._record_spectral_diagnostics(context.step, context.eligible_call_index, diagnostics)
        out = context.original_func(*context.args, **context.kwargs)
        self._log_scope_discovery_call(context)
        self._log_eligible_from_context(context, "passthrough", None, None, None, None, estimated, estimated_peak, None, diagnostics)
        return out

    def _handle_scope_skipped_call(self, context: AttentionCallContext) -> torch.Tensor:
        self.stats.scope_skipped_calls += 1
        context.step.scope_skipped_calls += 1
        memory_estimate = estimate_attention_memory(
            int(context.selected.numel()),
            int(context.q.shape[1]),
            context.query_len,
            context.text_len,
        ).to_record()
        estimated = memory_estimate["logits_mib"]
        estimated_peak = self._update_peak_estimate(context.step, estimated, memory_estimate)
        diagnostics = self._compute_passthrough_diagnostics(context, context.selected)
        self._record_spectral_diagnostics(context.step, context.eligible_call_index, diagnostics)
        out = context.original_func(*context.args, **context.kwargs)
        self._log_scope_discovery_call(context)
        self._log_eligible_from_context(context, "scope_skipped", None, None, None, None, estimated, estimated_peak, None, diagnostics)
        return out

    def _select_branch_tensors(self, context: AttentionCallContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        all_selected = int(context.selected.numel()) == context.batch
        if all_selected:
            return context.q, context.k, context.v, True
        return (
            context.q.index_select(0, context.selected),
            context.k.index_select(0, context.selected),
            context.v.index_select(0, context.selected),
            False,
        )

    def _compute_logits_bundle(self, context: AttentionCallContext) -> LogitsBundle:
        memory_estimate = self._guard_allocation(context, int(context.selected.numel()), int(context.q.shape[1]))
        q_sel, k_sel, v_sel, _ = self._select_branch_tensors(context)
        q_sel, k_sel, v_sel, gqa_info = maybe_repeat_gqa(q_sel, k_sel, v_sel, context.kwargs)
        with torch.autocast(device_type=q_sel.device.type, enabled=False):
            logits = torch.matmul(q_sel.float(), k_sel.float().transpose(-2, -1)) * context.scale
        if not bool(torch.isfinite(logits).all()):
            raise AFMFallback("nonfinite_attention_logits")
        return LogitsBundle(q_sel, k_sel, v_sel, logits, gqa_info, memory_estimate["logits_mib"], memory_estimate["estimated_peak_mib"], memory_estimate)

    def _enforce_memory_guards(
        self,
        context: AttentionCallContext,
        q_sel: torch.Tensor,
        k_sel: torch.Tensor,
        estimated: float,
        estimated_peak: float,
    ) -> None:
        if estimated > self.config.max_logits_mib:
            reason = "vram_guard_exceeded"
            if self.config.fail_mode == "raise":
                raise RuntimeError(
                    f"{LOG_PREFIX} {reason}: q={tuple(q_sel.shape)} k={tuple(k_sel.shape)} "
                    f"estimated_logits_mib={estimated:.1f} guard={self.config.max_logits_mib:.1f}"
                )
            raise AFMFallback(reason)
        if estimated_peak > self.config.max_peak_mib:
            reason = "peak_vram_guard_exceeded"
            if self.config.fail_mode == "raise":
                raise RuntimeError(
                    f"{LOG_PREFIX} {reason}: q={tuple(q_sel.shape)} k={tuple(k_sel.shape)} "
                    f"estimated_peak_mib={estimated_peak:.1f} guard={self.config.max_peak_mib:.1f}"
                )
            raise AFMFallback(reason)

    def _compose_partial_branch_output(self, context: AttentionCallContext, out_sel: torch.Tensor) -> torch.Tensor:
        if int(context.selected.numel()) == context.batch:
            return out_sel
        base_out = context.original_func(*context.args, **context.kwargs)
        return base_out.index_copy(
            0,
            context.selected.to(device=base_out.device),
            out_sel.to(device=base_out.device, dtype=base_out.dtype),
        )

    def _compute_edit_diagnostics(
        self,
        context: AttentionCallContext,
        logits: torch.Tensor,
        edited_logits: torch.Tensor,
    ) -> list[SpectralDiagnostic]:
        if not self._should_run_spectral_diag(context.progress, context.eligible_call_index):
            return []
        diagnostics = sampled_spectral_diagnostics(
            logits,
            edited_logits,
            context.spatial_shape,
            self.config,
            context.selected,
            context.batch,
            context.cond_or_uncond,
            edit_applied=True,
        )
        if self.config.diagnostic_include_unselected and int(context.selected.numel()) < context.batch:
            unselected = self._unselected_indices(context.batch, context.selected)
            if unselected.numel() > 0:
                diagnostics.extend(self._compute_passthrough_diagnostics(context, unselected))
        return diagnostics

    def _handle_edit_call(self, context: AttentionCallContext) -> torch.Tensor:
        try:
            bundle = self._compute_logits_bundle(context)
        except AFMFallback as exc:
            return self._fallback(context.original_func, exc.reason, *context.args, progress=context.progress, **context.kwargs)

        entropy_value = normalized_token_entropy(bundle.logits) if self.config.entropy_gate else None
        alpha_lf, alpha_hf = schedule_alphas(self.config, context.progress.progress, entropy_value)
        edited_logits = edit_logits_fft(bundle.logits, context.spatial_shape, alpha_lf, alpha_hf, self.config)
        if not bool(torch.isfinite(edited_logits).all()):
            raise AFMFallback("nonfinite_edited_logits")
        out_sel = attention_from_edited_logits(
            edited_logits,
            bundle.v,
            int(bundle.q.shape[1]),
            bool(context.kwargs.get("skip_output_reshape", False)),
        )
        if not bool(torch.isfinite(out_sel).all()):
            raise AFMFallback("nonfinite_attention_output")
        out = self._compose_partial_branch_output(context, out_sel)

        logits_delta = float((edited_logits - bundle.logits).abs().max().detach().cpu().item())
        context.step.max_logit_delta = max(context.step.max_logit_delta, logits_delta)
        diagnostics = self._compute_edit_diagnostics(context, bundle.logits, edited_logits)
        self.stats.edited_calls += 1
        context.step.edited_calls += 1
        self._record_spectral_diagnostics(context.step, context.eligible_call_index, diagnostics)
        try:
            self._log_eligible_from_context(
                context,
                "edit",
                alpha_lf,
                alpha_hf,
                entropy_value,
                bundle.gqa_info,
                bundle.estimated_logits_mib,
                bundle.estimated_peak_mib,
                logits_delta,
                diagnostics,
            )
        except Exception:
            # Telemetry failure must not turn an already computed edit into a
            # different inference result. Missing evidence invalidates validation.
            self.telemetry_errors += 1
            LOGGER.exception("%s edit returned but telemetry failed; this run is not valid evidence", LOG_PREFIX)
        return out

    def _log_eligible_from_context(
        self,
        context: AttentionCallContext,
        mode: str,
        alpha_lf: float | None,
        alpha_hf: float | None,
        entropy_value: float | None,
        gqa_info: GQAInfo | None,
        estimated_logits_mib: float,
        estimated_peak_mib: float,
        logits_delta: float | None,
        diagnostics: list[SpectralDiagnostic],
    ) -> None:
        self._log_eligible(
            mode=mode,
            progress=context.progress,
            q=context.q,
            k=context.k,
            v=context.v,
            spatial_shape=context.spatial_shape,
            spatial_shape_source=context.spatial_shape_source,
            spatial_shape_reason=context.spatial_shape_reason,
            spatial_shape_aspect_error=context.spatial_shape_aspect_error,
            alpha_lf=alpha_lf,
            alpha_hf=alpha_hf,
            entropy_value=entropy_value,
            selected=context.selected,
            cond_or_uncond=context.cond_or_uncond,
            gqa_info=gqa_info,
            estimated_logits_mib=estimated_logits_mib,
            estimated_peak_mib=estimated_peak_mib,
            logits_delta=logits_delta,
            diagnostics=diagnostics,
            eligible_call_index=context.eligible_call_index,
            block_id=context.block_id,
            metadata=context.metadata,
            scope_identity=context.scope_identity,
            scope_selected=context.scope_selected,
            scope_id=context.scope_id,
            scope_reject_reason=context.scope_reject_reason,
        )

    def _memory_estimate_for_log(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        selected: torch.Tensor,
        estimated_logits_mib: float | None,
        estimated_peak_mib: float | None,
    ) -> dict[str, Any] | None:
        if estimated_logits_mib is None or estimated_peak_mib is None:
            return None
        record = estimate_attention_memory(int(selected.numel()), int(q.shape[1]), int(q.shape[-2]), int(k.shape[-2])).to_record()
        record["estimated_peak_mib"] = estimated_peak_mib
        record["logits_mib"] = estimated_logits_mib
        record["peak_multiplier"] = estimated_peak_mib / estimated_logits_mib if estimated_logits_mib else None
        return record

    def _progress_from_kwargs(self, kwargs: dict[str, Any]) -> ProgressInfo | None:
        transformer_options = kwargs.get("transformer_options") or {}
        return progress_from_sigmas(transformer_options)

    def _should_run_spectral_diag(self, progress: ProgressInfo, eligible_call_index: int) -> bool:
        if self.config.spectral_diag == "off":
            return False
        if progress.index % self.config.diagnostic_every_n_steps != 0:
            return False
        return self._diagnostic_call_indices is None or eligible_call_index in self._diagnostic_call_indices

    def _fallback(self, original_func: Callable, reason: str, *args: Any, progress: ProgressInfo | None = None, **kwargs: Any) -> torch.Tensor:
        if progress is not None:
            self._step_for(progress)
        self.stats.record_fallback(reason, progress)
        if self.config.debug_level == "verbose" and self._should_log_verbose_fallback(reason, progress):
            q, k, v = (args + (None, None, None))[:3]
            shapes = ""
            q_shape = k_shape = v_shape = None
            if torch.is_tensor(q) and torch.is_tensor(k) and torch.is_tensor(v):
                shapes = f" q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)}"
                q_shape = list(q.shape)
                k_shape = list(k.shape)
                v_shape = list(v.shape)
            self._emit_text("%s fallback reason=%s%s", LOG_PREFIX, reason, shapes)
            transformer_options = kwargs.get("transformer_options") or {}
            spatial_shape = None
            spatial_shape_source = "none"
            spatial_shape_reason = reason
            spatial_shape_aspect_error = None
            if torch.is_tensor(q):
                spatial_info = infer_spatial_shape(int(q.shape[-2]), self.config, transformer_options, {})
                spatial_shape = None if spatial_info.shape is None else list(spatial_info.shape)
                spatial_shape_source = spatial_info.source
                spatial_shape_reason = spatial_info.reason
                spatial_shape_aspect_error = spatial_info.aspect_error
            record = self._record_base("fallback", progress)
            record.update({
                "reason": reason,
                "eligible_call_index": None,
                "q_shape": q_shape,
                "k_shape": k_shape,
                "v_shape": v_shape,
                "spatial_shape": spatial_shape,
                "spatial_shape_source": spatial_shape_source,
                "spatial_shape_reason": spatial_shape_reason,
                "spatial_shape_aspect_error": spatial_shape_aspect_error,
                "cond_or_uncond": transformer_options.get("cond_or_uncond"),
                "branch_mode": self.config.branch_mode,
                "selected_indices": [],
                "diagnostic_branch": self.config.diagnostic_branch,
                "alpha_lf": None,
                "alpha_hf": None,
                "rho_before": None,
                "rho_after": None,
                "delta_rho": None,
                "estimated_logits_mib": None,
                "estimated_peak_mib": None,
            })
            record.update(self._spatial_config_record())
            self._emit_jsonl(record)
        return original_func(*args, **kwargs)

    def _should_log_verbose_fallback(self, reason: str, progress: ProgressInfo | None) -> bool:
        if progress is None:
            return True
        summary_only_reasons = set(self.config.fallback_summary_only_reasons)
        if reason not in summary_only_reasons:
            return True
        key = (progress.index, reason)
        count = self.stats.verbose_fallback_counts_by_step_reason.get(key, 0)
        self.stats.verbose_fallback_counts_by_step_reason[key] = count + 1
        if count < self.config.max_verbose_fallbacks_per_step_per_reason:
            return True
        step = self.stats.step_for(progress)
        step.fallback_suppressed_reasons[reason] += 1
        return False

    def _log_eligible(
        self,
        mode: str,
        progress: ProgressInfo,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        spatial_shape: tuple[int, int],
        spatial_shape_source: str | None,
        spatial_shape_reason: str | None,
        spatial_shape_aspect_error: float | None,
        alpha_lf: float | None,
        alpha_hf: float | None,
        entropy_value: float | None,
        selected: torch.Tensor,
        cond_or_uncond: list[int] | None,
        gqa_info: GQAInfo | None,
        estimated_logits_mib: float,
        estimated_peak_mib: float,
        logits_delta: float | None,
        diagnostics: list[SpectralDiagnostic],
        eligible_call_index: int,
        block_id: str,
        metadata: dict[str, Any],
        scope_identity: ScopeIdentity,
        scope_selected: bool,
        scope_id: str | None,
        scope_reject_reason: str | None,
    ) -> None:
        if self.config.debug_level == "off":
            return
        should_log_snapshot = True
        if self.config.debug_level == "summary" and progress.index in self.stats.summaries_by_step:
            should_log_snapshot = False
        verbose_count = self.stats.verbose_counts_by_step.get(progress.index, 0)
        if self.config.debug_level == "verbose" and verbose_count >= 3:
            should_log_snapshot = False

        step = self.stats.step_for(progress)
        if should_log_snapshot:
            self._log_step_summary(
                step=step,
                record_type="step_snapshot",
                progress=progress,
                snapshot_reason="eligible_call",
                mode=mode,
                q=q,
                k=k,
                v=v,
                spatial_shape=spatial_shape,
                spatial_shape_source=spatial_shape_source,
                spatial_shape_reason=spatial_shape_reason,
                spatial_shape_aspect_error=spatial_shape_aspect_error,
                alpha_lf=alpha_lf,
                alpha_hf=alpha_hf,
                entropy_value=entropy_value,
                selected=selected,
                cond_or_uncond=cond_or_uncond,
                gqa_info=gqa_info,
                estimated_logits_mib=estimated_logits_mib,
                estimated_peak_mib=estimated_peak_mib,
                logits_delta=logits_delta,
                eligible_call_index=eligible_call_index,
                block_id=block_id,
                metadata=metadata,
                scope_identity=scope_identity,
                scope_selected=scope_selected,
                scope_id=scope_id,
                scope_reject_reason=scope_reject_reason,
            )
        for diagnostic in diagnostics:
            self._log_spectral_diag(
                mode=mode,
                progress=progress,
                diagnostic=diagnostic,
                eligible_call_index=eligible_call_index,
                q=q,
                k=k,
                v=v,
                spatial_shape=spatial_shape,
                spatial_shape_source=spatial_shape_source,
                spatial_shape_reason=spatial_shape_reason,
                spatial_shape_aspect_error=spatial_shape_aspect_error,
                selected=selected,
                cond_or_uncond=cond_or_uncond,
                alpha_lf=alpha_lf,
                alpha_hf=alpha_hf,
                estimated_logits_mib=estimated_logits_mib,
                estimated_peak_mib=estimated_peak_mib,
                scope_identity=scope_identity,
                scope_selected=scope_selected,
                scope_id=scope_id,
                scope_reject_reason=scope_reject_reason,
            )
        if should_log_snapshot and self.config.debug_level == "verbose":
            self.stats.verbose_counts_by_step[progress.index] = verbose_count + 1
        if should_log_snapshot:
            self.stats.summaries_by_step.add(progress.index)

    def _log_step_summary(
        self,
        step: StepStats,
        record_type: str,
        progress: ProgressInfo | None,
        snapshot_reason: str,
        mode: str | None = None,
        q: torch.Tensor | None = None,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        spatial_shape: tuple[int, int] | None = None,
        spatial_shape_source: str | None = None,
        spatial_shape_reason: str | None = None,
        spatial_shape_aspect_error: float | None = None,
        alpha_lf: float | None = None,
        alpha_hf: float | None = None,
        entropy_value: float | None = None,
        selected: torch.Tensor | None = None,
        cond_or_uncond: list[int] | None = None,
        gqa_info: GQAInfo | None = None,
        estimated_logits_mib: float | None = None,
        estimated_peak_mib: float | None = None,
        logits_delta: float | None = None,
        eligible_call_index: int | None = None,
        block_id: str = "unknown",
        metadata: dict[str, Any] | None = None,
        scope_identity: ScopeIdentity | None = None,
        scope_selected: bool | None = None,
        scope_id: str | None = None,
        scope_reject_reason: str | None = None,
        final_reason: str | None = None,
    ) -> None:
        fallback_summary = "{" + ", ".join(f"{key}:{value}" for key, value in step.fallback_reasons.items()) + "}"
        shape_summary = "{" + ", ".join(f"{key}:{value}" for key, value in step.shape_counts.items()) + "}"
        eligible_index_summary = "{" + ", ".join(f"{key}:{value}" for key, value in sorted(step.eligible_call_indices.items())) + "}"
        suppressed_summary = "{" + ", ".join(f"{key}:{value}" for key, value in step.fallback_suppressed_reasons.items()) + "}"
        selected_indices = [] if selected is None else [int(i) for i in selected.detach().cpu().tolist()]
        q_shape = None if q is None else tuple(q.shape)
        k_shape = None if k is None else tuple(k.shape)
        v_shape = None if v is None else tuple(v.shape)
        block_path = None if scope_identity is None else scope_identity.block_path
        module_class = None if scope_identity is None else scope_identity.module_class
        block_index = None if scope_identity is None else scope_identity.block_index
        stage_tag = None if scope_identity is None else scope_identity.stage_tag
        metadata_source = None if scope_identity is None else scope_identity.metadata_source
        scope_fallback_reason = None if scope_identity is None else scope_identity.fallback_reason
        summary_rho_before = None if record_type in ("step_final_summary", "run_final_summary") else step.rho_before
        summary_rho_after = None if record_type in ("step_final_summary", "run_final_summary") else step.rho_after
        summary_delta_rho = None if record_type in ("step_final_summary", "run_final_summary") else step.delta_rho
        effective_peak_mib = step.max_estimated_peak_mib if estimated_peak_mib is None else estimated_peak_mib
        spectral_summary = self._spectral_summary(step)
        message = (
            "%s %s step_index=%s num_steps=%s last_index=%s u=%.4f sigma=%.6g "
            "snapshot_reason=%s snapshot_call_index=%s mode=%s calls=%s eligible=%s edited=%s observed=%s "
            "target_skipped=%s fallbacks=%s fallback_reasons=%s fallback_suppressed_reasons=%s eligible_call_indices=%s "
            "eligible_call_index=%s block_id=%s metadata=%s q=%s k=%s v=%s spatial=%s spatial_source=%s shapes=%s "
            "cond_or_uncond=%s branch_mode=%s selected_indices=%s selected_count=%s batch=%s "
            "strength=%.4f cutoff=%.4f alpha_lf=%s alpha_hf=%s entropy=%s gqa=%s "
            "estimated_logits_mib=%s estimated_peak_mib=%s max_estimated_logits_mib=%.1f max_peak_mib=%.1f "
            "spectral_diag_count=%s max_logit_delta=%s final_reason=%s"
        )
        self._emit_text(
            message,
            LOG_PREFIX,
            record_type,
            progress.index,
            progress.num_steps,
            progress.last_index,
            progress.progress,
            progress.sigma,
            snapshot_reason,
            eligible_call_index,
            mode,
            step.total_calls,
            step.eligible_calls,
            step.edited_calls,
            step.observed_calls,
            step.target_skipped_calls,
            step.fallback_calls,
            fallback_summary,
            suppressed_summary,
            eligible_index_summary,
            eligible_call_index,
            block_id,
            metadata or {},
            q_shape,
            k_shape,
            v_shape,
            spatial_shape,
            spatial_shape_source,
            shape_summary,
            cond_or_uncond,
            self.config.branch_mode,
            selected_indices,
            len(selected_indices),
            "n/a" if q is None else int(q.shape[0]),
            self.config.strength,
            self.config.cutoff,
            "n/a" if alpha_lf is None else f"{alpha_lf:.4f}",
            "n/a" if alpha_hf is None else f"{alpha_hf:.4f}",
            "off" if entropy_value is None else f"{entropy_value:.4f}",
            "none" if gqa_info is None else (
                f"enabled={gqa_info.enabled},repeats={gqa_info.repeats},"
                f"q_heads={gqa_info.q_heads},kv_heads_before={gqa_info.kv_heads_before},"
                f"kv_heads_after={gqa_info.kv_heads_after}"
            ),
            "n/a" if estimated_logits_mib is None else f"{estimated_logits_mib:.1f}",
            f"{effective_peak_mib:.1f}",
            step.max_estimated_logits_mib,
            step.max_estimated_peak_mib,
            spectral_summary["spectral_diag_count"],
            "n/a" if logits_delta is None else f"{logits_delta:.6g}",
            final_reason,
        )
        record = self._record_base(record_type, progress)
        record.update({
            "snapshot_reason": snapshot_reason,
            "snapshot_call_index": eligible_call_index,
            "final_reason": final_reason,
            "call_mode": mode,
            "mode": mode,
            "calls": step.total_calls,
            "eligible": step.eligible_calls,
            "edited": step.edited_calls,
            "observed": step.observed_calls,
            "target_skipped": step.target_skipped_calls,
            "scope_skipped": step.scope_skipped_calls,
            "fallbacks": step.fallback_calls,
            "fallback_reasons": _counter_dict(step.fallback_reasons),
            "fallback_suppressed_reasons": _counter_dict(step.fallback_suppressed_reasons),
            "eligible_call_indices": _counter_key_dict(step.eligible_call_indices),
            "eligible_call_index": eligible_call_index,
            "block_id": block_id,
            "block_path": block_path,
            "module_class": module_class,
            "block_index": block_index,
            "stage_tag": stage_tag,
            "metadata_source": metadata_source,
            "metadata_fallback_reason": scope_fallback_reason,
            "metadata": metadata or {},
            "q_shape": None if q is None else list(q.shape),
            "k_shape": None if k is None else list(k.shape),
            "v_shape": None if v is None else list(v.shape),
            "spatial_shape": None if spatial_shape is None else list(spatial_shape),
            "spatial_shape_source": spatial_shape_source,
            "spatial_shape_reason": spatial_shape_reason,
            "spatial_shape_aspect_error": spatial_shape_aspect_error,
            "shape_counts": _counter_dict(step.shape_counts),
            "cond_or_uncond": cond_or_uncond,
            "branch_mode": self.config.branch_mode,
            "edit_selected_indices": selected_indices,
            "selected_indices": selected_indices,
            "selected_count": len(selected_indices),
            "diagnostic_branch": self.config.diagnostic_branch,
            "batch": None if q is None else int(q.shape[0]),
            "strength": float(self.config.strength),
            "cutoff": float(self.config.cutoff),
            "alpha_lf": alpha_lf,
            "alpha_hf": alpha_hf,
            "rho_before": summary_rho_before,
            "rho_after": summary_rho_after,
            "delta_rho": summary_delta_rho,
            "entropy": entropy_value,
            "gqa": None if gqa_info is None else {
                "enabled": gqa_info.enabled,
                "repeats": gqa_info.repeats,
                "q_heads": gqa_info.q_heads,
                "kv_heads_before": gqa_info.kv_heads_before,
                "kv_heads_after": gqa_info.kv_heads_after,
            },
            "estimated_logits_mib": estimated_logits_mib,
            "estimated_peak_mib": effective_peak_mib,
            "memory_estimate": self._memory_estimate_for_log(q, k, selected, estimated_logits_mib, effective_peak_mib)
            if q is not None and k is not None and selected is not None
            else step.max_memory_estimate or memory_estimate_record(estimated_logits_mib, effective_peak_mib),
            "max_estimated_logits_mib": step.max_estimated_logits_mib,
            "max_peak_mib": step.max_estimated_peak_mib,
            "target_call_indices": self.config.target_call_indices,
            "scope_mode": self.config.scope_mode,
            "scope_map_path": self.config.scope_map_path,
            "block_scope": self.config.block_scope,
            "stage_scope": self.config.stage_scope,
            "scope_selected": scope_selected,
            "scope_id": scope_id,
            "scope_reject_reason": scope_reject_reason,
            "diagnostic_call_indices": self.config.diagnostic_call_indices,
            "target_call_selected": None if eligible_call_index is None else self._target_call_selected(eligible_call_index),
            "diagnostic_call_selected": None if eligible_call_index is None else self._diagnostic_call_selected(eligible_call_index),
            "diagnostic_include_unselected": self.config.diagnostic_include_unselected,
            "max_logit_delta": logits_delta,
        })
        record.update(self._spatial_config_record())
        record.update(spectral_summary)
        self._emit_jsonl(record)

    def _log_spectral_diag(
        self,
        mode: str,
        progress: ProgressInfo,
        diagnostic: SpectralDiagnostic,
        eligible_call_index: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        spatial_shape: tuple[int, int],
        spatial_shape_source: str | None,
        spatial_shape_reason: str | None,
        spatial_shape_aspect_error: float | None,
        selected: torch.Tensor,
        cond_or_uncond: list[int] | None,
        alpha_lf: float | None,
        alpha_hf: float | None,
        estimated_logits_mib: float,
        estimated_peak_mib: float,
        scope_identity: ScopeIdentity,
        scope_selected: bool,
        scope_id: str | None,
        scope_reject_reason: str | None,
    ) -> None:
        diagnostic_mode = self._diagnostic_mode(mode, diagnostic)
        edit_selected_indices = [int(i) for i in selected.detach().cpu().tolist()]
        self._emit_text(
            "%s spectral_diag step_index=%s eligible_call_index=%s mode=%s branch=%s rho_before=%.6g "
            "rho_after=%.6g delta_rho=%.6g edit_applied=%s attn_delta_mean=%.6g attn_delta_max=%.6g batch_indices=%s",
            LOG_PREFIX,
            progress.index,
            eligible_call_index,
            mode,
            diagnostic.branch,
            diagnostic.rho_before,
            diagnostic.rho_after,
            diagnostic.delta_rho,
            diagnostic.edit_applied,
            diagnostic.attn_delta_mean,
            diagnostic.attn_delta_max,
            diagnostic.batch_indices,
        )
        record = self._record_base("spectral_diag", progress)
        record.update({
            "call_mode": mode,
            "diagnostic_mode": diagnostic_mode,
            "mode": mode,
            "eligible_call_index": eligible_call_index,
            "block_id": scope_identity.block_id,
            "block_path": scope_identity.block_path,
            "module_class": scope_identity.module_class,
            "block_index": scope_identity.block_index,
            "stage_tag": scope_identity.stage_tag,
            "metadata_source": scope_identity.metadata_source,
            "metadata_fallback_reason": scope_identity.fallback_reason,
            "target_call_indices": self.config.target_call_indices,
            "scope_mode": self.config.scope_mode,
            "scope_map_path": self.config.scope_map_path,
            "block_scope": self.config.block_scope,
            "stage_scope": self.config.stage_scope,
            "scope_selected": scope_selected,
            "scope_id": scope_id,
            "scope_reject_reason": scope_reject_reason,
            "diagnostic_call_indices": self.config.diagnostic_call_indices,
            "target_call_selected": self._target_call_selected(eligible_call_index),
            "diagnostic_call_selected": self._diagnostic_call_selected(eligible_call_index),
            "q_shape": list(q.shape),
            "k_shape": list(k.shape),
            "v_shape": list(v.shape),
            "spatial_shape": list(spatial_shape),
            "spatial_shape_source": spatial_shape_source,
            "spatial_shape_reason": spatial_shape_reason,
            "spatial_shape_aspect_error": spatial_shape_aspect_error,
            "cond_or_uncond": cond_or_uncond,
            "branch_mode": self.config.branch_mode,
            "edit_selected_indices": edit_selected_indices,
            "selected_indices": edit_selected_indices,
            "diagnostic_branch": diagnostic.branch,
            "diagnostic_batch_indices": diagnostic.batch_indices,
            "batch_indices": diagnostic.batch_indices,
            "alpha_lf": alpha_lf,
            "alpha_hf": alpha_hf,
            "metric_defined": diagnostic.metric_defined,
            "metric_undefined_reason": diagnostic.metric_undefined_reason,
            "rho_definition": "centered_concentration_hf_energy_ratio",
            "rho_centering": "spatial_mean_subtracted",
            "cutoff": self.config.cutoff,
            "diagnostic_top_k": self.config.diagnostic_top_k,
            "spectral_diag": self.config.spectral_diag,
            "diagnostic_max_batches": self.config.diagnostic_max_batches,
            "diagnostic_max_heads": self.config.diagnostic_max_heads,
            "rho_before": diagnostic.rho_before,
            "rho_after": diagnostic.rho_after,
            "delta_rho": diagnostic.delta_rho,
            "delta_rho_local": diagnostic.delta_rho,
            "edit_applied": diagnostic.edit_applied,
            "attn_delta_mean": diagnostic.attn_delta_mean,
            "attn_delta_max": diagnostic.attn_delta_max,
            "estimated_logits_mib": estimated_logits_mib,
            "estimated_peak_mib": estimated_peak_mib,
            "memory_estimate": self._memory_estimate_for_log(q, k, selected, estimated_logits_mib, estimated_peak_mib),
        })
        record.update(self._spatial_config_record())
        self._emit_jsonl(record)

    def _diagnostic_mode(self, call_mode: str, diagnostic: SpectralDiagnostic) -> str:
        if call_mode == "observe":
            return "observe"
        if call_mode == "passthrough":
            return "target_skipped"
        if call_mode == "scope_skipped":
            return "scope_skipped"
        if diagnostic.edit_applied:
            return "edited"
        return "passthrough"


def is_anima_like_model(model: Any) -> bool:
    inner = getattr(model, "model", model)
    diffusion_model = getattr(inner, "diffusion_model", inner)
    if diffusion_model.__class__.__name__ == "Anima":
        return True
    return hasattr(diffusion_model, "llm_adapter") and hasattr(diffusion_model, "blocks")
