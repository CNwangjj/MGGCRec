"""Data loading, bipartite graph construction, and negative sampling."""
import os

import torch


def read_interactions(path):
    """Read a split file with either "u i1 i2 ..." or "u i" line format.

    Returns an ordered dict {user: sorted list of unique items}.
    """
    user_to_items = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            fields = line.replace(",", " ").split()
            if len(fields) < 2:
                continue
            try:
                user = int(fields[0])
                items = [int(x) for x in fields[1:]]
            except ValueError:
                continue
            user_to_items.setdefault(user, []).extend(items)
    for user in user_to_items:
        user_to_items[user] = sorted(set(user_to_items[user]))
    return user_to_items


def count_list_entries(path):
    """Number of entries in a header + one-id-per-line list file."""
    with open(path, "r", encoding="utf-8") as handle:
        return max(len(handle.readlines()) - 1, 0)


def to_edge_index(user_to_items):
    """Flatten {user: items} into a [2, E] long tensor."""
    users, items = [], []
    for user, user_items in user_to_items.items():
        for item in user_items:
            users.append(user)
            items.append(item)
    if not users:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor([users, items], dtype=torch.long)


def validate_split(name, user_to_items, num_users, num_items):
    """Raise a clear error if a split contains an out-of-range user or item id."""
    for user, items in user_to_items.items():
        if user < 0 or user >= num_users:
            raise ValueError(
                "%s split contains illegal user id %d (valid range: 0..%d)"
                % (name, user, num_users - 1))
        for item in items:
            if item < 0 or item >= num_items:
                raise ValueError(
                    "%s split contains illegal item id %d for user %d "
                    "(valid range: 0..%d)" % (name, item, user, num_items - 1))


def _pair_keys(edge_index, num_items):
    if edge_index.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    return (edge_index[0].long() * int(num_items) + edge_index[1].long()).cpu()


def _overlap_info(keys_a, keys_b):
    """Return (count, sample_key) of keys shared by two 1-D key tensors."""
    if keys_a.numel() == 0 or keys_b.numel() == 0:
        return 0, None
    small, large = (keys_a, keys_b) if keys_a.numel() <= keys_b.numel() else (keys_b, keys_a)
    large_sorted = torch.sort(large).values
    pos = torch.searchsorted(large_sorted, small)
    safe = pos.clamp(max=large_sorted.numel() - 1)
    hit = (pos < large_sorted.numel()) & large_sorted[safe].eq(small)
    count = int(hit.sum().item())
    if count == 0:
        return 0, None
    return count, int(small[hit][0].item())


def check_split_overlap(train_edges, val_edges, test_edges, num_items):
    """Raise a clear error if any interaction appears in more than one split."""
    splits = (("train", train_edges), ("val", val_edges), ("test", test_edges))
    keys = {name: _pair_keys(edges, num_items) for name, edges in splits}
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            name_a, name_b = splits[i][0], splits[j][0]
            count, sample = _overlap_info(keys[name_a], keys[name_b])
            if count > 0:
                sample_user = sample // int(num_items)
                sample_item = sample % int(num_items)
                raise ValueError(
                    "Interaction overlap between %s and %s splits: %d shared "
                    "pair(s), e.g. user %d item %d"
                    % (name_a, name_b, count, sample_user, sample_item))


def build_normalized_adj(edge_index, num_users, num_items, device):
    """Symmetric normalized adjacency A_hat = D^{-1/2} A D^{-1/2} (sparse COO)."""
    num_nodes = num_users + num_items
    users = edge_index[0].long()
    items = edge_index[1].long() + num_users
    row = torch.cat([users, items], dim=0)
    col = torch.cat([items, users], dim=0)
    degree = torch.bincount(row, minlength=num_nodes).float()
    deg_inv_sqrt = degree.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    values = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    indices = torch.stack([row, col], dim=0)
    return torch.sparse_coo_tensor(
        indices=indices, values=values.to(device), size=(num_nodes, num_nodes),
        device=device, dtype=torch.float32).coalesce()


def _positive_mask(candidates, users, sorted_keys, num_items):
    """True where (user, candidate) is an observed training interaction."""
    if sorted_keys.numel() == 0:
        return torch.zeros_like(candidates, dtype=torch.bool)
    query = users.long().unsqueeze(1) * num_items + candidates.long()
    pos = torch.searchsorted(sorted_keys, query)
    in_range = pos < sorted_keys.numel()
    safe = pos.clamp(max=sorted_keys.numel() - 1)
    return in_range & sorted_keys[safe].eq(query)


def sample_negatives(users, pos_items, num_items, sorted_keys, seen_sets, generator):
    """Uniform negative sampling excluding all observed items of each user.

    Users without any legal negative item (all items observed) are rejected
    with an explicit error; the training loop excludes such users beforehand.
    """
    neg = torch.randint(0, num_items, (users.numel(),), device=users.device,
                        dtype=torch.long, generator=generator)
    for _ in range(16):
        bad = _positive_mask(neg.unsqueeze(1), users, sorted_keys, num_items).squeeze(1)
        if not bool(bad.any()):
            return neg
        count = int(bad.sum().item())
        neg[bad] = torch.randint(0, num_items, (count,), device=users.device,
                                 dtype=torch.long, generator=generator)
    bad = _positive_mask(neg.unsqueeze(1), users, sorted_keys, num_items).squeeze(1)
    if bool(bad.any()):
        rows = torch.nonzero(bad, as_tuple=True)[0].cpu().tolist()
        users_l = users.cpu().tolist()
        for row in rows:
            user = int(users_l[row])
            seen = seen_sets.get(user, set())
            if len(seen) >= num_items:
                raise ValueError(
                    "User %d has no legal negative item: all %d items are "
                    "observed in the training set" % (user, num_items))
            for item in range(num_items):
                if item not in seen:
                    neg[row] = item
                    break
    return neg


class Dataset:
    """Train/validation/test splits, normalized graph, seen sets, and negative sampling."""

    def __init__(self, config, device):
        data_dir = config["data_dir"]
        raw_dir = os.path.join(data_dir, "raw")
        self.device = device
        self.num_users = count_list_entries(os.path.join(raw_dir, "user_list.txt"))
        self.num_items = count_list_entries(os.path.join(raw_dir, "item_list.txt"))

        self.train = read_interactions(os.path.join(raw_dir, "train.txt"))
        self.val = read_interactions(os.path.join(raw_dir, config.get("val_file", "valid.txt")))
        self.test = read_interactions(os.path.join(raw_dir, "test.txt"))

        validate_split("train", self.train, self.num_users, self.num_items)
        validate_split("val", self.val, self.num_users, self.num_items)
        validate_split("test", self.test, self.num_users, self.num_items)

        # Full training graph (all users/interactions are kept for propagation).
        self.train_edges = to_edge_index(self.train)
        self.val_edges = to_edge_index(self.val)
        self.test_edges = to_edge_index(self.test)
        check_split_overlap(self.train_edges, self.val_edges, self.test_edges,
                            self.num_items)

        self.seen_sets = {u: set(v) for u, v in self.train.items()}

        # Users who interacted with every item cannot provide a legal negative.
        # They keep their graph edges but are excluded from training sampling.
        if self.train_edges.size(1) == 0:
            raise ValueError("Training split has no interactions: no trainable samples")
        train_users = self.train_edges[0].tolist()
        trainable_mask = torch.tensor(
            [len(self.seen_sets[int(u)]) < self.num_items for u in train_users],
            dtype=torch.bool)
        if not bool(trainable_mask.any()):
            raise ValueError(
                "No trainable training samples: every user has interacted "
                "with all %d items" % self.num_items)
        self.trainable_edges = self.train_edges[:, trainable_mask]

        self.edge_index = self.train_edges.to(device)
        self.trainable_edge_index = self.trainable_edges.to(device)
        self.norm_adj = build_normalized_adj(
            self.train_edges, self.num_users, self.num_items, device)

        self.seen_val = {u: list(v) for u, v in self.train.items()}
        merged = {u: list(v) for u, v in self.train.items()}
        for u, items in self.val.items():
            merged.setdefault(u, []).extend(items)
        self.seen_test = {u: sorted(set(v)) for u, v in merged.items()}

        keys = self.train_edges[0] * self.num_items + self.train_edges[1]
        self.sorted_keys = torch.sort(keys.to(device)).values
        self._splits_validated = True

    def validate_splits(self, force=False):
        """Re-validate ids and split overlaps (cheap no-op after first check)."""
        if self._splits_validated and not force:
            return
        validate_split("train", self.train, self.num_users, self.num_items)
        validate_split("val", self.val, self.num_users, self.num_items)
        validate_split("test", self.test, self.num_users, self.num_items)
        check_split_overlap(self.train_edges, self.val_edges, self.test_edges,
                            self.num_items)
        self._splits_validated = True

    def negative_sample(self, users, pos_items, generator):
        return sample_negatives(users, pos_items, self.num_items, self.sorted_keys,
                                self.seen_sets, generator)
