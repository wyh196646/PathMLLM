# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def assign_clusters_by_conch_text_alignment(
        patches: Optional[torch.Tensor] = None,
        cluster_text_fields: Optional[Iterable[str]] = None,
        conch_image_encoder: Optional[nn.Module] = None,
        conch_text_encoder: Optional[nn.Module] = None,
        patch_embeddings: Optional[torch.Tensor] = None,
        text_embeddings: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign patch clusters by CONCH image-text cosine alignment.

    Training normally consumes cached outputs from tissue_segmentation.py. This
    helper keeps the online path explicit and deliberately avoids any
    embedding-only unsupervised clustering.
    """
    if patch_embeddings is None:
        if patches is None or conch_image_encoder is None:
            raise ValueError(
                'patches and conch_image_encoder are required when '
                'patch_embeddings is not provided.')
        patch_embeddings = conch_image_encoder(patches)

    if text_embeddings is None:
        if cluster_text_fields is None or conch_text_encoder is None:
            raise ValueError(
                'cluster_text_fields and conch_text_encoder are required when '
                'text_embeddings is not provided.')
        text_embeddings = conch_text_encoder(list(cluster_text_fields))

    patch_embeddings = F.normalize(patch_embeddings, p=2, dim=-1)
    text_embeddings = F.normalize(text_embeddings, p=2, dim=-1)
    similarity = patch_embeddings @ text_embeddings.transpose(-1, -2)
    cluster_ids = torch.argmax(similarity, dim=-1)
    return patch_embeddings, cluster_ids, similarity


def _valid_cluster_ids(cluster_ids: torch.Tensor) -> torch.Tensor:
    cluster_ids = cluster_ids.reshape(-1).long()
    return cluster_ids[cluster_ids >= 0]


def compute_cluster_quota(cluster_ids: torch.Tensor, k: int) -> Dict[int, int]:
    """Compute deterministic cluster-balanced quotas for one WSI."""
    valid_ids = _valid_cluster_ids(cluster_ids)
    if k <= 0 or valid_ids.numel() == 0:
        return {}

    unique_ids, counts = torch.unique(valid_ids, sorted=True, return_counts=True)
    present = [int(item) for item in unique_ids.tolist()]
    sizes = {int(cid): int(count) for cid, count in zip(unique_ids, counts)}
    total_available = int(valid_ids.numel())
    target_k = min(int(k), total_available)

    num_clusters = len(present)
    base = target_k // num_clusters
    rem = target_k % num_clusters
    quota = {cid: base for cid in present}

    ranked = sorted(present, key=lambda cid: (-sizes[cid], cid))
    for cid in ranked[:rem]:
        quota[cid] += 1

    selected_quota = {cid: min(quota[cid], sizes[cid]) for cid in present}
    deficit = target_k - sum(selected_quota.values())

    while deficit > 0:
        candidates = [
            cid for cid in present if selected_quota[cid] < sizes[cid]
        ]
        if not candidates:
            break
        candidates = sorted(
            candidates, key=lambda cid: (-(sizes[cid] - selected_quota[cid]),
                                         cid))
        for cid in candidates:
            if deficit == 0:
                break
            selected_quota[cid] += 1
            deficit -= 1

    return selected_quota


def _sort_indices_by_coords(indices: torch.Tensor,
                            coords: Optional[torch.Tensor]) -> torch.Tensor:
    indices = indices.reshape(-1).long()
    if indices.numel() <= 1 or coords is None:
        return indices

    coords = coords.reshape(-1, coords.shape[-1])
    if coords.numel() == 0 or coords.shape[0] <= int(indices.max().item()):
        return indices

    coord_values = coords[indices].detach().cpu()
    order = sorted(
        range(indices.numel()),
        key=lambda pos: (int(coord_values[pos, 1].item())
                         if coord_values.shape[1] > 1 else 0,
                         int(coord_values[pos, 0].item())
                         if coord_values.shape[1] > 0 else int(indices[pos])))
    order = torch.tensor(order, dtype=torch.long, device=indices.device)
    return indices.index_select(0, order)


def _normalise_probs(probs: torch.Tensor) -> torch.Tensor:
    probs = probs.float().clamp_min(0)
    total = probs.sum()
    if not torch.isfinite(total) or total <= 0:
        return torch.full_like(probs, 1.0 / max(1, probs.numel()))
    return probs / total


def cluster_balanced_sample(probs: torch.Tensor,
                            cluster_ids: torch.Tensor,
                            coords: Optional[torch.Tensor],
                            k: int) -> torch.Tensor:
    """Sample one cluster-balanced rollout without replacement."""
    selected_indices, _ = cluster_balanced_sample_with_logprob(
        probs, cluster_ids, coords, k)
    return selected_indices


def cluster_balanced_sample_with_logprob(
        probs: torch.Tensor,
        cluster_ids: torch.Tensor,
        coords: Optional[torch.Tensor],
        k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample one rollout and return its policy log probability.

    Sampling is performed independently inside each quota-assigned cluster.
    The returned log probability follows the actual cluster-normalized,
    without-replacement sampling path used to draw the rollout. Clusters whose
    quota consumes all available patches are deterministic and contribute zero
    policy logprob.
    """
    probs = probs.reshape(-1)
    cluster_ids = cluster_ids.reshape(-1).long()
    device = probs.device
    logprob = probs.float().new_zeros(())
    quota = compute_cluster_quota(cluster_ids, k)
    if not quota:
        return torch.empty(0, dtype=torch.long, device=device), logprob

    selected: List[torch.Tensor] = []
    for cid in sorted(quota):
        take = int(quota[cid])
        if take <= 0:
            continue
        idx_c = torch.where(cluster_ids == cid)[0]
        if idx_c.numel() == 0:
            continue
        if take >= idx_c.numel():
            selected.append(idx_c)
            continue
        probs_c = _normalise_probs(probs.index_select(0, idx_c))
        rel = torch.multinomial(probs_c, take, replacement=False)
        remaining_mass = probs_c.float().sum().clamp_min(1e-8)
        for rel_idx in rel:
            chosen_prob = probs_c.index_select(0, rel_idx.reshape(1)).float()[0]
            logprob = logprob + torch.log(
                (chosen_prob / remaining_mass).clamp_min(1e-8))
            remaining_mass = (remaining_mass - chosen_prob).clamp_min(1e-8)
        selected.append(idx_c.index_select(0, rel))

    if not selected:
        return torch.empty(0, dtype=torch.long, device=device), logprob
    selected_indices = torch.cat(selected, dim=0)
    return _sort_indices_by_coords(selected_indices, coords), logprob


def cluster_balanced_topk(probs: torch.Tensor,
                          cluster_ids: torch.Tensor,
                          coords: Optional[torch.Tensor],
                          k: int) -> torch.Tensor:
    """Deterministically select one cluster-balanced top-k subset."""
    probs = probs.reshape(-1)
    cluster_ids = cluster_ids.reshape(-1).long()
    device = probs.device
    quota = compute_cluster_quota(cluster_ids, k)
    if not quota:
        return torch.empty(0, dtype=torch.long, device=device)

    selected: List[torch.Tensor] = []
    for cid in sorted(quota):
        take = int(quota[cid])
        if take <= 0:
            continue
        idx_c = torch.where(cluster_ids == cid)[0]
        if idx_c.numel() == 0:
            continue
        take = min(take, idx_c.numel())
        scores_c = probs.index_select(0, idx_c)
        rel = torch.topk(scores_c, k=take, largest=True).indices
        selected.append(idx_c.index_select(0, rel))

    if selected:
        selected_indices = torch.cat(selected, dim=0)
    else:
        selected_indices = torch.empty(0, dtype=torch.long, device=device)

    target_k = min(int(k), probs.numel())
    if selected_indices.numel() < target_k:
        chosen_mask = torch.zeros(probs.numel(), dtype=torch.bool, device=device)
        if selected_indices.numel() > 0:
            chosen_mask[selected_indices] = True
        remaining = torch.where(~chosen_mask)[0]
        fill_k = min(target_k - selected_indices.numel(), remaining.numel())
        if fill_k > 0:
            fill_rel = torch.topk(
                probs.index_select(0, remaining), k=fill_k,
                largest=True).indices
            selected_indices = torch.cat(
                [selected_indices, remaining.index_select(0, fill_rel)],
                dim=0)

    return _sort_indices_by_coords(selected_indices, coords)


class ClusterAwareSelector(nn.Module):
    """Question-guided cross-attention selector over text-aligned clusters."""

    def __init__(self,
                 patch_dim: int,
                 question_dim: int,
                 num_clusters: int,
                 attn_dim: int = 512,
                 hidden_dim: int = 1024):
        super().__init__()
        self.cluster_embedding = nn.Embedding(num_clusters, patch_dim)
        self.question_proj = nn.Linear(question_dim, attn_dim)
        self.key_proj = nn.Linear(patch_dim, attn_dim)
        self.value_proj = nn.Linear(patch_dim, attn_dim)
        self.score_head = nn.Sequential(
            nn.Linear(patch_dim + 1 + question_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self,
                patch_embeddings: torch.Tensor,
                question_tokens: torch.Tensor,
                cluster_ids: torch.Tensor,
                valid_mask: Optional[torch.Tensor] = None):
        squeeze_batch = False
        if patch_embeddings.dim() == 2:
            patch_embeddings = patch_embeddings.unsqueeze(0)
            cluster_ids = cluster_ids.unsqueeze(0)
            squeeze_batch = True
        if question_tokens.dim() == 1:
            question_tokens = question_tokens.unsqueeze(0).unsqueeze(0)
        elif question_tokens.dim() == 2:
            question_tokens = question_tokens.unsqueeze(1)

        bsz, num_patches, _ = patch_embeddings.shape
        cluster_ids = cluster_ids.long().clamp_min(0)
        if valid_mask is None:
            valid_mask = torch.ones(
                bsz, num_patches, dtype=torch.bool,
                device=patch_embeddings.device)
        else:
            valid_mask = valid_mask.bool()

        cluster_code = self.cluster_embedding(cluster_ids)
        x_cluster = patch_embeddings + cluster_code.to(patch_embeddings.dtype)

        queries = self.question_proj(question_tokens.to(patch_embeddings.dtype))
        keys = self.key_proj(x_cluster)
        values = self.value_proj(x_cluster)
        key_logits = torch.matmul(queries, keys.transpose(1, 2))
        value_logits = torch.matmul(queries, values.transpose(1, 2))
        attn_logits = 0.5 * (key_logits + value_logits) / math.sqrt(keys.shape[-1])
        attn_logits = attn_logits.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        attn = torch.softmax(attn_logits.float(), dim=-1).to(patch_embeddings.dtype)
        patch_attn = attn.mean(dim=1)

        q_global = question_tokens.to(patch_embeddings.dtype).mean(dim=1)
        q_global = q_global.unsqueeze(1).expand(-1, num_patches, -1)
        score_input = torch.cat([x_cluster, patch_attn.unsqueeze(-1), q_global],
                                dim=-1)
        logits = self.score_head(score_input).squeeze(-1)
        logits = logits.masked_fill(~valid_mask, -1e4)
        probs = torch.softmax(logits.float(), dim=-1).to(patch_embeddings.dtype)

        if squeeze_batch:
            return probs.squeeze(0), logits.squeeze(0), patch_attn.squeeze(0)
        return probs, logits, patch_attn
