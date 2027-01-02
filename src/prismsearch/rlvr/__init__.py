"""Multi-turn XML protocol, verifiable rewards, observation masking, rollout, and GRPO training."""

from prismsearch.rlvr.masking import build_masked_trajectory_tensors
from prismsearch.rlvr.protocol import (
    OFFLINE_HINT_MARKER,
    SYSTEM_PROMPT_2ACT_BASELINE,
    SYSTEM_PROMPT_3ACT,
    ParsedAction,
    format_read_obs,
    format_search_obs,
    parse_agent_turn,
    restore_stopped_action_tag,
    truncate_at_earliest_action_tag,
)
from prismsearch.rlvr.rewards import (
    RewardBreakdown,
    compute_citation_f1,
    compute_em_f1,
    compute_verifiable_reward,
    normalize_answer,
)

__all__ = [
    "OFFLINE_HINT_MARKER",
    "ParsedAction",
    "RewardBreakdown",
    "SYSTEM_PROMPT_2ACT_BASELINE",
    "SYSTEM_PROMPT_3ACT",
    "build_masked_trajectory_tensors",
    "compute_citation_f1",
    "compute_em_f1",
    "compute_verifiable_reward",
    "format_read_obs",
    "format_search_obs",
    "normalize_answer",
    "parse_agent_turn",
    "restore_stopped_action_tag",
    "truncate_at_earliest_action_tag",
]
