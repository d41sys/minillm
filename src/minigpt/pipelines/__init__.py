"""Declarative training-pipeline matrix (Lab x Technique) and unified multi-stage runner."""

from minigpt.pipelines.matrix import (
    LAB_GROUPS,
    LAB_MATRIX,
    TECHNIQUE_BY_KEY,
    TECHNIQUES,
    TICK_ALIASES,
    PipelineSpec,
    Technique,
    apply_ticks,
    build_config,
    format_matrix,
    get_preset,
    list_presets,
    posttrain_commands,
)
from minigpt.pipelines.stages import (
    adapt_qsa_sparse,
    distill_qsa_indexer,
    evaluate_qsa,
    run_pipeline,
    upgrade_to_qsa,
)

__all__ = [
    "LAB_GROUPS",
    "LAB_MATRIX",
    "TECHNIQUES",
    "TECHNIQUE_BY_KEY",
    "TICK_ALIASES",
    "PipelineSpec",
    "Technique",
    "adapt_qsa_sparse",
    "apply_ticks",
    "build_config",
    "distill_qsa_indexer",
    "evaluate_qsa",
    "format_matrix",
    "get_preset",
    "list_presets",
    "posttrain_commands",
    "run_pipeline",
    "upgrade_to_qsa",
]
