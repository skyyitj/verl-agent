# Copyright 2025 SegPO Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Core functions to implement the SegPO algorithm.

SegPO extends GiGPO with explicit segment/subgoal-level advantage estimation.
Key differences from GiGPO:
  - Trajectories are segmented into K role-labeled segments (e.g., locate/acquire/manipulate/place).
  - Segment-level returns blend local (within-segment) and tail (to-trajectory-end) discounted returns.
  - Segment advantages are normalised across same-role segments within an episode group.
  - Final advantage = α * trajectory_advantage + β * segment_advantage.
"""

import re
import uuid
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from verl import DataProto


# ========================================================================== #
# ========================  ALFWorld Action Taxonomy  ====================== #
# ========================================================================== #

# Canonical action list for ALFWorld (lowercased first token of the action string)
ALF_ACTION_LIST = [
    "pass", "goto", "pick", "put", "open", "close", "toggle",
    "heat", "clean", "cool", "slice", "inventory", "examine", "look",
]

# Milestone actions that mark the COMPLETION of a subgoal.
# When one of these actions is executed, the current segment is closed and
# the segment receives the milestone's role label.
# All navigation / exploration actions (goto, look, examine, open, close,
# inventory) are absorbed into the current subgoal as preparatory steps.
_MILESTONE_ACTIONS: Dict[str, str] = {
    "pick": "acquire",       # picked up an object  → subgoal "acquire" done
    "heat": "manipulate",    # heated an object      → subgoal "manipulate" done
    "clean": "manipulate",   # cleaned an object     → subgoal "manipulate" done
    "cool": "manipulate",    # cooled an object      → subgoal "manipulate" done
    "slice": "manipulate",   # sliced an object      → subgoal "manipulate" done
    "toggle": "manipulate",  # toggled a device      → subgoal "manipulate" done
    "put": "place",          # placed an object      → subgoal "place" done
}

# Actions that are navigation / exploration (never trigger a segment boundary)
_NAVIGATION_ACTIONS = {"goto", "go", "look", "examine", "inventory", "open", "close", "pass"}

# WebShop milestone mapping (for future extension)
_WEBSHOP_MILESTONE_ACTIONS: Dict[str, str] = {
    "search": "search",
    "inspect": "inspect",
    "select": "select",
    "commit": "commit",
}


# ========================================================================== #
# ======================  Action Role Classification  ====================== #
# ========================================================================== #

def is_milestone_action(action_text: str) -> Tuple[bool, Optional[str]]:
    """Check whether an ALFWorld action is a milestone (subgoal completion).

    Args:
        action_text: Lowercased, extracted action string.

    Returns:
        (is_milestone, role) — ``True`` and the subgoal role if the action
        completes a subgoal, otherwise ``(False, None)``.
    """
    action_text = action_text.strip().lower()
    first_token = action_text.split()[0] if action_text else ""
    # Direct match
    if first_token in _MILESTONE_ACTIONS:
        return True, _MILESTONE_ACTIONS[first_token]
    # Prefix fallback (e.g., "pick up" starts with "pick")
    for verb, role in _MILESTONE_ACTIONS.items():
        if action_text.startswith(verb):
            return True, role
    return False, None


def extract_action_from_response(response_text: str) -> str:
    """Extract the action string from a model response that uses <action>...</action> tags."""
    start_tag = "<action>"
    end_tag = "</action>"
    lower = response_text.lower()
    start_idx = lower.find(start_tag)
    end_idx = lower.find(end_tag)
    if start_idx != -1 and end_idx != -1:
        return response_text[start_idx + len(start_tag):end_idx].strip().lower()
    return response_text.strip().lower()


def extract_target_entity(action_text: str) -> Optional[str]:
    """Extract the target entity/object from an action string.

    For ALFWorld actions like "go to countertop 1" → "countertop 1",
    "pick up apple 2" → "apple 2", etc.
    """
    action_text = action_text.strip().lower()
    # Patterns: "verb [preposition] target"
    patterns = [
        r"^(?:go\s+to|goto)\s+(.+)$",
        r"^(?:pick\s+up|pick)\s+(.+)$",
        r"^(?:put)\s+(.+?)(?:\s+(?:in|on)\s+.+)?$",
        r"^(?:open|close|toggle|heat|clean|cool|slice|examine|look\s+at)\s+(.+)$",
        r"^(?:use)\s+(.+)$",
    ]
    for pattern in patterns:
        match = re.match(pattern, action_text)
        if match:
            return match.group(1).strip()
    # Fallback: everything after first word
    parts = action_text.split(maxsplit=1)
    return parts[1].strip() if len(parts) > 1 else None


# ========================================================================== #
# ========================  Trajectory Segmentation  ======================== #
# ========================================================================== #

def segment_trajectory(
    actions: List[str],
    anchor_obs: List[Any],
    env_name: str = "alfworld",
) -> List[Dict[str, Any]]:
    """Segment a trajectory into subgoal-aligned segments.

    A segment boundary is placed **after** each milestone action (pick, put,
    heat, clean, cool, slice, toggle).  All navigation / exploration steps
    preceding a milestone are absorbed into the same segment.  The segment
    receives the role label of its milestone (acquire / manipulate / place).

    If the trajectory ends without a milestone (e.g., the agent never
    completes the final subgoal), the trailing steps form a segment labelled
    ``"navigate"`` (an incomplete subgoal).

    Example for ``pick_clean_then_place``:
    ::

        goto desk      ─┐
        examine desk    ├─ segment 0  role="acquire"   (milestone: pick)
        pick apple     ─┘
        goto sink      ─┐
        open sink       ├─ segment 1  role="manipulate" (milestone: clean)
        clean apple    ─┘
        goto table     ─┐
        put apple      ─┘  segment 2  role="place"     (milestone: put)

    Args:
        actions: Raw action strings (or model responses) for each step.
        anchor_obs: Anchor observations for each step (unused in milestone
            segmentation but kept for API compatibility).
        env_name: Environment name for dispatching milestone definitions.

    Returns:
        List of segment dicts with keys ``role``, ``start``, ``end``,
        ``step_indices``.
    """
    num_steps = len(actions)
    if num_steps == 0:
        return []

    segments: List[Dict[str, Any]] = []
    segment_start = 0

    for step_idx in range(num_steps):
        extracted = extract_action_from_response(actions[step_idx])
        hit, role = is_milestone_action(extracted)

        if hit:
            # Close current segment at this milestone (inclusive)
            segments.append({
                "role": role,
                "start": segment_start,
                "end": step_idx + 1,
                "step_indices": list(range(segment_start, step_idx + 1)),
            })
            segment_start = step_idx + 1

    # Handle trailing steps after the last milestone (incomplete subgoal)
    if segment_start < num_steps:
        segments.append({
            "role": "navigate",  # incomplete subgoal — only navigation happened
            "start": segment_start,
            "end": num_steps,
            "step_indices": list(range(segment_start, num_steps)),
        })

    return segments


# ========================================================================== #
# ==================  Batch-Level Trajectory Segmentation  ================= #
# ========================================================================== #

def build_segment_info(batch: DataProto, env_name: str = "alfworld") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build segment metadata for the entire batch.

    For each sample (step) in the batch, assigns:
      - ``segment_role``: the role label of its segment
      - ``segment_uid``: a unique ID for each (trajectory, segment_index) pair
      - ``segment_index``: the 0-based segment index within its trajectory (k)
      - ``num_segments``: total number of segments in the trajectory (K)

    The segmentation is done per-trajectory (grouped by ``traj_uid``).

    Returns:
        segment_role, segment_uid, segment_index, num_segments — all np.ndarray of shape (batch_size,)
    """
    traj_uids = batch.non_tensor_batch['traj_uid']
    batch_size = len(traj_uids)

    segment_role = np.empty(batch_size, dtype=object)
    segment_uid = np.empty(batch_size, dtype=object)
    segment_index = np.zeros(batch_size, dtype=np.int64)
    num_segments = np.zeros(batch_size, dtype=np.int64)

    unique_traj_uids = np.unique(traj_uids)

    for tuid in unique_traj_uids:
        traj_mask = traj_uids == tuid
        traj_indices = np.where(traj_mask)[0]

        # Reconstruct action texts for this trajectory from responses
        responses = batch.batch['responses'][traj_indices]
        # Try to get tokenizer-decoded actions; if not available, use anchor_obs
        # In practice, responses are token IDs — we need the text.
        # Since we don't have the tokenizer here, we rely on anchor_obs for segmentation.
        anchor_obs_traj = batch.non_tensor_batch['anchor_obs'][traj_indices]

        # Attempt to get action text from non_tensor_batch if available
        if 'action_text' in batch.non_tensor_batch:
            action_texts = batch.non_tensor_batch['action_text'][traj_indices].tolist()
        else:
            # Fallback: use anchor_obs changes for segmentation
            # Create synthetic "actions" from observation transitions
            action_texts = _infer_actions_from_obs(anchor_obs_traj, env_name)

        segments = segment_trajectory(
            actions=action_texts,
            anchor_obs=anchor_obs_traj.tolist() if isinstance(anchor_obs_traj, np.ndarray) else anchor_obs_traj,
            env_name=env_name,
        )

        total_segments = len(segments)
        for seg_k, seg in enumerate(segments):
            seg_id = str(uuid.uuid4())
            for local_idx in seg["step_indices"]:
                global_idx = traj_indices[local_idx]
                segment_role[global_idx] = seg["role"]
                segment_uid[global_idx] = seg_id
                segment_index[global_idx] = seg_k
                num_segments[global_idx] = total_segments

    return segment_role, segment_uid, segment_index, num_segments


def _infer_actions_from_obs(anchor_obs: np.ndarray, env_name: str) -> List[str]:
    """Infer approximate action verbs from observation transitions.

    When explicit action text is not stored in the batch, we heuristically
    detect milestone actions from observation keywords.  ALFWorld observations
    typically echo the result of the action (e.g., "You pick up the apple").
    """
    num_steps = len(anchor_obs)
    actions = []
    for i in range(num_steps):
        obs_text = str(anchor_obs[i]).lower() if anchor_obs[i] is not None else ""
        # Detect milestone actions from observation feedback
        if any(kw in obs_text for kw in ["you pick up", "you take"]):
            actions.append("pick placeholder")
        elif any(kw in obs_text for kw in ["you put", "you place"]):
            actions.append("put placeholder")
        elif any(kw in obs_text for kw in ["you heat"]):
            actions.append("heat placeholder")
        elif any(kw in obs_text for kw in ["you clean"]):
            actions.append("clean placeholder")
        elif any(kw in obs_text for kw in ["you cool"]):
            actions.append("cool placeholder")
        elif any(kw in obs_text for kw in ["you slice"]):
            actions.append("slice placeholder")
        elif any(kw in obs_text for kw in ["you toggle", "you turn on", "you turn off"]):
            actions.append("toggle placeholder")
        else:
            # Navigation / exploration — not a milestone
            actions.append("goto placeholder")
    return actions


# ========================================================================== #
# ================  Segment-Level Discounted Returns  ====================== #
# ========================================================================== #

def compute_segment_returns(
    batch: DataProto,
    gamma: float,
    lambda_0: float = 0.5,
    segment_role: Optional[np.ndarray] = None,
    segment_index: Optional[np.ndarray] = None,
    num_segments: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """Compute segment-level blended returns for each step.

    For each segment k in trajectory i:
      - R_local:  discounted return from segment start to segment end
      - R_tail:   discounted return from segment start to trajectory end
      - λ_{i,k} = λ_0 * (1 - (k-1)/(K_i - 1))   (earlier segments rely more on tail)
      - R_seg = (1 - λ) * R_local + λ * R_tail

    Args:
        batch: DataProto with rewards, traj_uid, active_masks.
        gamma: Discount factor.
        lambda_0: Base blending coefficient.
        segment_role: Precomputed segment roles (if None, will be computed).
        segment_index: Precomputed segment indices (if None, will be computed).
        num_segments: Precomputed total segment counts (if None, will be computed).

    Returns:
        Tensor of shape (batch_size,) with blended segment returns.
    """
    rewards = batch.non_tensor_batch['rewards'].astype(np.float32)
    traj_uids = batch.non_tensor_batch['traj_uid']
    batch_size = len(rewards)

    seg_returns = np.zeros(batch_size, dtype=np.float32)

    unique_traj_uids = np.unique(traj_uids)

    for tuid in unique_traj_uids:
        traj_mask = traj_uids == tuid
        traj_indices = np.where(traj_mask)[0]
        traj_rewards = rewards[traj_indices]
        traj_seg_index = segment_index[traj_indices]
        traj_num_segments = num_segments[traj_indices]
        total_K = traj_num_segments[0]  # same for all steps in same traj

        # Compute full trajectory discounted returns (R_tail from each step)
        traj_length = len(traj_rewards)
        tail_returns = np.zeros(traj_length, dtype=np.float32)
        running_return = 0.0
        for t in reversed(range(traj_length)):
            running_return = traj_rewards[t] + gamma * running_return
            tail_returns[t] = running_return

        # Identify segment boundaries within trajectory
        seg_boundaries = {}  # seg_k -> (local_start, local_end_exclusive)
        for local_idx in range(traj_length):
            seg_k = traj_seg_index[local_idx]
            if seg_k not in seg_boundaries:
                seg_boundaries[seg_k] = [local_idx, local_idx + 1]
            else:
                seg_boundaries[seg_k][1] = local_idx + 1

        # Compute local returns for each segment
        for seg_k, (seg_start, seg_end) in seg_boundaries.items():
            seg_rewards = traj_rewards[seg_start:seg_end]
            seg_length = seg_end - seg_start

            # R_local: discounted return within segment
            local_returns = np.zeros(seg_length, dtype=np.float32)
            running_local = 0.0
            for t in reversed(range(seg_length)):
                running_local = seg_rewards[t] + gamma * running_local
                local_returns[t] = running_local

            # λ_{i,k} = λ_0 * (1 - (k-1)/(K-1)) for K > 1, else λ_0
            if total_K > 1:
                lambda_k = lambda_0 * (1.0 - (seg_k) / (total_K - 1))
            else:
                lambda_k = lambda_0

            # R_seg = (1 - λ) * R_local + λ * R_tail
            for t_local in range(seg_length):
                t_global_in_traj = seg_start + t_local
                global_idx = traj_indices[t_global_in_traj]
                blended = (1.0 - lambda_k) * local_returns[t_local] + lambda_k * tail_returns[t_global_in_traj]
                seg_returns[global_idx] = blended

    device = batch.batch['input_ids'].device
    return torch.tensor(seg_returns, dtype=torch.float32, device=device)


# ========================================================================== #
# ===================  Trajectory-Level Advantage (GRPO)  ================== #
# ========================================================================== #

def compute_trajectory_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    epsilon: float = 1e-6,
    remove_std: bool = False,
) -> torch.Tensor:
    """Compute trajectory-level advantage using GRPO-style group normalisation.

    Within each episode group (same ``index``), compute mean/std of
    trajectory-level scores and normalise.

    Returns:
        Tensor of shape (batch_size, response_length).
    """
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)  # (batch_size,)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    seen_pairs = set()
    with torch.no_grad():
        batch_size = scores.shape[0]
        for i in range(batch_size):
            # Deduplicate by (index, traj_index) to get one score per trajectory
            pair = (index[i], traj_index[i])
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            id2score[index[i]].append(scores[i])

        for idx in id2score:
            score_list = id2score[idx]
            if len(score_list) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            else:
                id2mean[idx] = torch.mean(torch.stack(score_list))
                id2std[idx] = torch.std(torch.stack(score_list))

        for i in range(batch_size):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)

        trajectory_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return trajectory_advantages


# ========================================================================== #
# ====================  Segment-Level Advantage  =========================== #
# ========================================================================== #

def compute_segment_advantage(
    segment_returns: torch.Tensor,
    response_mask: torch.Tensor,
    segment_role: np.ndarray,
    index: np.ndarray,
    epsilon: float = 1e-6,
    remove_std: bool = False,
) -> torch.Tensor:
    """Compute segment-level advantage with same-role normalisation.

    For each step, its segment return is normalised against the mean/std of
    segment returns from **segments with the same role** within the same
    episode group (same ``index``).

    A_{i,k}^{seg} = (R_{i,k}^{seg} - μ_{ρ_{i,k}}) / (σ_{ρ_{i,k}} + ε)

    Args:
        segment_returns: (batch_size,) blended segment returns per step.
        response_mask: (batch_size, response_length).
        segment_role: (batch_size,) role label per step.
        index: (batch_size,) episode group id.
        epsilon: Small value for numerical stability.
        remove_std: If True, only subtract mean (no std normalisation).

    Returns:
        Tensor of shape (batch_size, response_length).
    """
    response_length = response_mask.shape[-1]
    scores = segment_returns.clone()

    # Group by (index, role) → collect scores
    group_scores = defaultdict(list)
    with torch.no_grad():
        batch_size = scores.shape[0]
        for i in range(batch_size):
            group_key = (index[i], segment_role[i])
            group_scores[group_key].append((i, scores[i]))

        # Compute mean/std per group
        group_mean = {}
        group_std = {}
        for group_key, items in group_scores.items():
            values = torch.stack([v for _, v in items])
            if len(values) == 1:
                group_mean[group_key] = values[0]
                group_std[group_key] = torch.tensor(1.0, device=values.device)
            else:
                group_mean[group_key] = torch.mean(values)
                group_std[group_key] = torch.std(values)

        # Normalise
        for i in range(batch_size):
            group_key = (index[i], segment_role[i])
            if remove_std:
                scores[i] = scores[i] - group_mean[group_key]
            else:
                scores[i] = (scores[i] - group_mean[group_key]) / (group_std[group_key] + epsilon)

        segment_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return segment_advantages


# ========================================================================== #
# =======================  Main SegPO Entry Point  ========================= #
# ========================================================================== #

def compute_segpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray,
    segment_returns: torch.Tensor,
    segment_role: np.ndarray,
    traj_advantage_w: float = 1.0,
    segment_advantage_w: float = 1.0,
    mode: str = "mean_std_norm",
    epsilon: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute SegPO advantages.

    A_{i,t} = α * A_i^{traj} + β * A_{i,k(t)}^{seg}

    Args:
        token_level_rewards: (batch_size, response_length) token-level rewards.
        response_mask: (batch_size, response_length).
        index: (batch_size,) episode group UIDs.
        traj_index: (batch_size,) trajectory UIDs.
        segment_returns: (batch_size,) blended segment returns.
        segment_role: (batch_size,) segment role per step.
        traj_advantage_w: Weight α for trajectory advantage.
        segment_advantage_w: Weight β for segment advantage.
        mode: ``"mean_std_norm"`` or ``"mean_norm"``.
        epsilon: Small value for numerical stability.

    Returns:
        (advantages, returns) both of shape (batch_size, response_length).
    """
    remove_std = (mode == "mean_norm")

    # Trajectory-level advantage (GRPO-style)
    trajectory_advantages = compute_trajectory_advantage(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
        traj_index=traj_index,
        epsilon=epsilon,
        remove_std=remove_std,
    )

    # Segment-level advantage
    segment_advantages = compute_segment_advantage(
        segment_returns=segment_returns,
        response_mask=response_mask,
        segment_role=segment_role,
        index=index,
        epsilon=epsilon,
        remove_std=remove_std,
    )

    # Joint advantage: A = α * A_traj + β * A_seg
    advantages = traj_advantage_w * trajectory_advantages + segment_advantage_w * segment_advantages
    return advantages, advantages
