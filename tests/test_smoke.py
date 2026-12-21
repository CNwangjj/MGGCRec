"""Smoke tests for the LightGCN baseline framework.

Run with:  python tests/test_smoke.py
"""
import os
import sys
import tempfile

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import Dataset, sample_negatives  # noqa: E402
from evaluate import evaluate, ndcg_at_k, recall_at_k, valid_topk_indices  # noqa: E402
import main as safe_main  # noqa: E402
from main import main as cli_main  # noqa: E402
from model import LightGCN  # noqa: E402


DEFAULT_TRAIN = {0: [0, 1, 2], 1: [1, 2, 3], 2: [2, 3, 4], 3: [3, 4, 5], 4: [4, 5, 6]}
DEFAULT_VAL = {0: [3], 1: [4], 2: [5], 3: [6], 4: [7]}
DEFAULT_TEST = {0: [4], 1: [5], 2: [6], 3: [7], 4: [0]}


def _write_split(path, user_to_items, pair_format=False):
    with open(path, "w", encoding="utf-8") as f:
        for user, items in user_to_items.items():
            if pair_format:
                for item in items:
                    f.write("%d %d\n" % (user, item))
            else:
                f.write("%d %s\n" % (user, " ".join(str(i) for i in items)))


def _make_dataset_files(root, train=None, val=None, test=None, num_users=6, num_items=8):
    raw = os.path.join(root, "raw")
    os.makedirs(raw, exist_ok=True)
    train = DEFAULT_TRAIN if train is None else train
    val = DEFAULT_VAL if val is None else val
    test = DEFAULT_TEST if test is None else test
    with open(os.path.join(raw, "user_list.txt"), "w", encoding="utf-8") as f:
        f.write("user_id\n")
        for u in range(num_users):
            f.write("%d\n" % u)
    with open(os.path.join(raw, "item_list.txt"), "w", encoding="utf-8") as f:
        f.write("item_id\n")
        for i in range(num_items):
            f.write("%d\n" % i)
    _write_split(os.path.join(raw, "train.txt"), train, pair_format=False)
    _write_split(os.path.join(raw, "valid.txt"), val, pair_format=True)
    _write_split(os.path.join(raw, "val.txt"), val, pair_format=True)
    _write_split(os.path.join(raw, "test.txt"), test, pair_format=True)


def _tiny_config(root):
    return {
        "dataset": "tiny",
        "data_dir": root,
        "val_file": "valid.txt",
        "embedding_dim": 8,
        "num_layers": 2,
        "learning_rate": 0.001,
        "batch_size": 4,
        "batches_per_epoch": 3,
        "epochs": 2,
        "weight_decay": 0.0001,
        "seed": 42,
        "top_k": 2,
        "patience": 5,
        "eval_batch_size": 4,
    }


def test_data_and_graph():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = os.path.join(tmp, "tiny")
        _make_dataset_files(tmp_root)
        ds = Dataset(_tiny_config(tmp_root), torch.device("cpu"))
        assert ds.num_users == 6 and ds.num_items == 8
        assert ds.edge_index.shape == (2, 15)
        assert ds.trainable_edge_index.shape == (2, 15)
        dense = ds.norm_adj.to_dense()
        assert dense.shape == (14, 14)
        assert torch.allclose(dense, dense.t(), atol=1e-7)
        assert dense[0, 6] > 0 and dense[6, 0] > 0
        assert abs(float(dense[0, 6]) - 1.0 / (3.0 * 1.0) ** 0.5) < 1e-6
        edge = ds.edge_index
        neg = ds.negative_sample(edge[0], edge[1], torch.Generator().manual_seed(0))
        assert neg.shape == (15,)


def test_forward_backward_and_optimizer():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = os.path.join(tmp, "tiny")
        _make_dataset_files(tmp_root)
        cfg = _tiny_config(tmp_root)
        ds = Dataset(cfg, torch.device("cpu"))
        torch.manual_seed(0)
        model = LightGCN(ds.num_users, ds.num_items, embedding_dim=8, num_layers=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        emb = model.encode(ds.norm_adj)
        assert emb.shape == (14, 8) and torch.isfinite(emb).all()
        users = torch.tensor([0, 1, 2, 3])
        pos = torch.tensor([2, 3, 4, 5])
        neg = ds.negative_sample(users, pos, torch.Generator().manual_seed(1))
        bpr, reg = model.bpr_loss(ds.norm_adj, users, pos, neg)
        loss = bpr + 0.0001 * reg
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) == 2 and all(torch.isfinite(g).all() for g in grads)
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())


def test_ranking_metrics_and_masking():
    assert recall_at_k([0, 1, 2], {1, 3}, 1) == 0.0
    assert ndcg_at_k([1, 2], {1}, 2) == 1.0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = os.path.join(tmp, "tiny")
        _make_dataset_files(tmp_root)
        cfg = _tiny_config(tmp_root)
        ds = Dataset(cfg, torch.device("cpu"))
        torch.manual_seed(0)
        model = LightGCN(ds.num_users, ds.num_items, embedding_dim=8, num_layers=2)
        res = evaluate(model, ds, split="test", k=2, batch_size=4)
        assert 0.0 <= res["recall"] <= 1.0 and 0.0 <= res["ndcg"] <= 1.0
        assert res["users"] == len(ds.test)
        # Every user's seen training items are masked to -inf before ranking.
        emb = model.encode(ds.norm_adj)
        scores = emb[:ds.num_users][[0]] @ emb[ds.num_users:].t()
        seen = ds.seen_test[0]
        if seen:
            scores[0, torch.tensor(seen)] = float("-inf")
            full = valid_topk_indices(scores, 20)[0]  # K larger than candidate count
            assert len(full) == 8 - len(seen)
            assert not any(item in seen for item in full)
            assert valid_topk_indices(scores, 3)[0] == full[:3]


def test_saturated_user_and_no_trainable_samples():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = os.path.join(tmp, "sat")
        train = dict(DEFAULT_TRAIN)
        train[5] = list(range(8))  # user 5 interacts with all items
        _make_dataset_files(tmp_root, train=train)
        cfg = _tiny_config(tmp_root)
        ds = Dataset(cfg, torch.device("cpu"))
        # Graph keeps all interactions for propagation.
        assert ds.edge_index.shape == (2, 23)
        assert float(ds.norm_adj.to_dense()[5, 6:].sum()) > 0
        # Training sampling excludes the saturated user.
        assert ds.trainable_edge_index.shape == (2, 15)
        assert 5 not in set(ds.trainable_edge_index[0].tolist())
        edge = ds.trainable_edge_index
        gen = torch.Generator().manual_seed(0)
        for _ in range(5):
            neg = ds.negative_sample(edge[0], edge[1], gen)
            assert not bool((edge[0] == 5).any())
            assert torch.isfinite(neg.float()).all()
        with torch.no_grad():
            try:
                sample_negatives(torch.tensor([5]), torch.tensor([0]), 8,
                                 ds.sorted_keys, ds.seen_sets,
                                 torch.Generator().manual_seed(0))
                raise AssertionError("expected ValueError for saturated user")
            except ValueError as exc:
                assert "no legal negative" in str(exc).lower()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = os.path.join(tmp, "all_sat")
        _make_dataset_files(tmp_root, train={0: [0, 1], 1: [0, 1]}, val={}, test={},
                            num_users=2, num_items=2)
        try:
            Dataset(_tiny_config(tmp_root), torch.device("cpu"))
            raise AssertionError("expected ValueError when no trainable samples exist")
        except ValueError as exc:
            assert "no trainable" in str(exc).lower()


def test_candidate_less_than_k_masking():
    neg_inf = float("-inf")
    scores = torch.tensor([
        [1.0, neg_inf, 2.0, neg_inf],
        [neg_inf, neg_inf, neg_inf, neg_inf],
        [0.1, 0.5, 0.3, neg_inf],
    ])
    topk = valid_topk_indices(scores, 10)
    assert topk[0] == [2, 0]
    assert topk[1] == []
    assert topk[2] == [1, 2, 0]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = os.path.join(tmp, "tiny")
        _make_dataset_files(tmp_root)
        ds = Dataset(_tiny_config(tmp_root), torch.device("cpu"))
        torch.manual_seed(0)
        model = LightGCN(ds.num_users, ds.num_items, embedding_dim=8, num_layers=2)
        res = evaluate(model, ds, split="test", k=20, batch_size=4)  # K > num_items
        assert 0.0 <= res["recall"] <= 1.0 and 0.0 <= res["ndcg"] <= 1.0


def test_early_stopping_tie_does_not_reset():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = os.path.join(tmp, "tiny")
        _make_dataset_files(tmp_root)
        cfg = _tiny_config(tmp_root)
        cfg["epochs"] = 10
        cfg["patience"] = 2
        cfg_path = os.path.join(tmp, "config.yaml")
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)
        out_dir = os.path.join(tmp, "out")

        def fake_train(*args, **kwargs):
            return {"bpr": 0.69, "reg": 1.0}

        def fake_eval(model, dataset, split="test", k=20, batch_size=1024):
            return {"recall": 0.5, "ndcg": 0.25, "hits": 1, "users": 4,
                    "scored_users": 4, "items": 8, "k": k, "split": split}

        old_train, old_eval = safe_main.train_epoch, safe_main.evaluate
        safe_main.train_epoch, safe_main.evaluate = fake_train, fake_eval
        try:
            results = safe_main.main(["--config", cfg_path, "--output-dir", out_dir,
                                      "--device", "cpu"])
        finally:
            safe_main.train_epoch, safe_main.evaluate = old_train, old_eval
        # Epoch 1 improves; epochs 2 and 3 tie -> patience reaches 2 and stops.
        assert len(results["epoch_log"]) == 3
        assert results["best_epoch"] == 1


def test_checkpoint_safe_loading_and_cli():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = os.path.join(tmp, "tiny")
        _make_dataset_files(tmp_root)
        cfg = _tiny_config(tmp_root)
        cfg_path = os.path.join(tmp, "config.yaml")
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)
        out_dir = os.path.join(tmp, "out")
        cli_main(["--config", cfg_path, "--output-dir", out_dir,
                  "--device", "cpu", "--epochs", "2"])
        ckpt_path = os.path.join(out_dir, "best.pt")
        assert os.path.exists(ckpt_path)

        # Checkpoint must load with weights_only=True and contain only safe types.
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert set(blob.keys()) == {"epoch", "model_state_dict", "config",
                                    "val_recall", "val_ndcg"}
        assert "optimizer_state_dict" not in blob
        assert isinstance(blob["epoch"], int)
        assert isinstance(blob["val_recall"], float)
        assert isinstance(blob["val_ndcg"], float)
        assert all(isinstance(v, torch.Tensor) for v in blob["model_state_dict"].values())
        reloaded = safe_main.load_checkpoint(ckpt_path, "cpu")
        assert set(reloaded.keys()) == set(blob.keys())

        res = cli_main(["--config", cfg_path, "--eval", "--split", "test",
                        "--checkpoint", ckpt_path, "--output-dir", out_dir,
                        "--device", "cpu"])
        assert 0.0 <= res["recall"] <= 1.0

        model = LightGCN(6, 8, embedding_dim=8, num_layers=2)
        model.load_state_dict(blob["model_state_dict"])
        ds = Dataset(cfg, torch.device("cpu"))
        with torch.no_grad():
            emb = model.encode(ds.norm_adj)
        assert torch.isfinite(emb).all() and emb.shape == (14, 8)


def test_out_of_range_ids_raise():
    with tempfile.TemporaryDirectory() as tmp:
        bad_item_root = os.path.join(tmp, "bad_item")
        train = dict(DEFAULT_TRAIN)
        train[0] = [0, 1, 99]  # item 99 out of range (0..7)
        _make_dataset_files(bad_item_root, train=train)
        try:
            Dataset(_tiny_config(bad_item_root), torch.device("cpu"))
            raise AssertionError("expected ValueError for out-of-range item id")
        except ValueError as exc:
            assert "illegal item id" in str(exc).lower()

    with tempfile.TemporaryDirectory() as tmp:
        bad_user_root = os.path.join(tmp, "bad_user")
        _make_dataset_files(bad_user_root, train={0: [0, 1], 9: [2]}, val={}, test={})
        try:
            Dataset(_tiny_config(bad_user_root), torch.device("cpu"))
            raise AssertionError("expected ValueError for out-of-range user id")
        except ValueError as exc:
            assert "illegal user id" in str(exc).lower()


def test_split_overlap_raises():
    cases = [
        ("train_test", DEFAULT_TRAIN, DEFAULT_VAL, {0: [0]}),      # train & test overlap
        ("train_val", DEFAULT_TRAIN, {0: [0]}, DEFAULT_TEST),      # train & val overlap
        ("val_test", DEFAULT_TRAIN, {0: [7]}, {0: [7]}),           # val & test overlap
    ]
    for name, train, val, test in cases:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = os.path.join(tmp, name)
            _make_dataset_files(tmp_root, train=train, val=val, test=test)
            try:
                Dataset(_tiny_config(tmp_root), torch.device("cpu"))
                raise AssertionError("expected ValueError for overlapping split %s" % name)
            except ValueError as exc:
                assert "overlap" in str(exc).lower()


def test_independent_directory_run():
    """The package must run when copied to an unrelated directory."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = os.path.join(tmp, "tiny")
        _make_dataset_files(tmp_root)
        cfg = _tiny_config(tmp_root)
        cfg_path = os.path.join(tmp, "config.yaml")
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)
        out_dir = os.path.join(tmp, "out")
        old = os.getcwd()
        try:
            os.chdir(tmp)
            cli_main(["--config", cfg_path, "--output-dir", out_dir,
                      "--device", "cpu", "--epochs", "1"])
        finally:
            os.chdir(old)
        assert os.path.exists(os.path.join(out_dir, "best.pt"))


if __name__ == "__main__":
    test_data_and_graph()
    test_forward_backward_and_optimizer()
    test_ranking_metrics_and_masking()
    test_saturated_user_and_no_trainable_samples()
    test_candidate_less_than_k_masking()
    test_early_stopping_tie_does_not_reset()
    test_checkpoint_safe_loading_and_cli()
    test_out_of_range_ids_raise()
    test_split_overlap_raises()
    test_independent_directory_run()
    print("All smoke tests passed.")
