"""Full-catalogue ranking evaluation with Recall@K and NDCG@K."""
import math

import torch


def recall_at_k(topk, ground_truth, k):
    if not ground_truth:
        return 0.0
    hits = sum(1 for item in topk[:k] if item in ground_truth)
    return hits / len(ground_truth)


def ndcg_at_k(topk, ground_truth, k):
    if not ground_truth:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(topk[:k]):
        if item in ground_truth:
            dcg += 1.0 / math.log2(rank + 2.0)
    ideal = sum(1.0 / math.log2(rank + 2.0) for rank in range(min(len(ground_truth), k)))
    return dcg / ideal if ideal > 0.0 else 0.0


def valid_topk_indices(scores, k):
    """Top-K item indices per row, excluding masked (-inf) entries.

    When fewer than K unmasked candidates are available the returned list is
    shorter, so masked items never appear in the valid recommendation list.
    """
    rows = scores.size(0)
    num_items = scores.size(-1)
    kk = min(int(k), num_items)
    if rows == 0 or kk <= 0:
        return [[] for _ in range(rows)]
    values, indices = torch.topk(scores, kk, dim=-1)
    finite = torch.isfinite(values)
    return [indices[row][finite[row]].cpu().tolist() for row in range(rows)]


@torch.no_grad()
def evaluate(model, dataset, split="test", k=20, batch_size=1024):
    """Evaluate all users in the split via full-catalogue Top-K ranking.

    Interactions observed in training are masked on validation; training and
    validation interactions are masked on test. Split ids and train/val/test
    overlaps are validated before scoring.
    """
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test', got %r" % (split,))
    if hasattr(dataset, "validate_splits"):
        dataset.validate_splits()

    model.eval()
    num_users, num_items = dataset.num_users, dataset.num_items
    if split == "val":
        ground_truth, seen = dataset.val, dataset.seen_val
    else:
        ground_truth, seen = dataset.test, dataset.seen_test

    users = sorted(ground_truth.keys())
    for user in users:
        if user < 0 or user >= num_users:
            raise ValueError(
                "%s ground truth contains illegal user id %d (valid range: 0..%d)"
                % (split, user, num_users - 1))
        for item in ground_truth[user]:
            if item < 0 or item >= num_items:
                raise ValueError(
                    "%s ground truth contains illegal item id %d for user %d "
                    "(valid range: 0..%d)" % (split, item, user, num_items - 1))

    emb = model.encode(dataset.norm_adj)
    user_emb, item_emb = emb[:num_users], emb[num_users:]

    recall_sum = 0.0
    ndcg_sum = 0.0
    total = 0
    hits_total = 0
    for start in range(0, len(users), batch_size):
        batch_users = users[start:start + batch_size]
        ut = torch.tensor(batch_users, device=emb.device, dtype=torch.long)
        scores = user_emb[ut] @ item_emb.t()
        for row, user in enumerate(batch_users):
            seen_items = seen.get(user, [])
            if seen_items:
                scores[row, torch.tensor(seen_items, device=emb.device, dtype=torch.long)] = float("-inf")
        topk = valid_topk_indices(scores, k)
        for row, user in enumerate(batch_users):
            gt = set(ground_truth[user])
            if not gt:
                continue
            recall_sum += recall_at_k(topk[row], gt, k)
            ndcg_sum += ndcg_at_k(topk[row], gt, k)
            hits_total += sum(1 for item in topk[row][:k] if item in gt)
            total += 1
    denom = float(max(1, total))
    return {
        "recall": recall_sum / denom,
        "ndcg": ndcg_sum / denom,
        "hits": int(hits_total),
        "users": len(users),
        "scored_users": total,
        "items": num_items,
        "k": int(k),
        "split": split,
    }
