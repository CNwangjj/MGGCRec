"""Training and evaluation entry point for the LightGCN baseline framework."""
import argparse
import copy
import json
import os
import time

import torch
import yaml

from dataset import Dataset
from evaluate import evaluate
from model import LightGCN


def set_seed(seed):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(name):
    if name is None or str(name) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(name).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_model(config, dataset):
    return LightGCN(
        num_users=dataset.num_users,
        num_items=dataset.num_items,
        embedding_dim=int(config["embedding_dim"]),
        num_layers=int(config["num_layers"]),
    )


def train_epoch(model, dataset, optimizer, config, epoch):
    model.train()
    batch_size = int(config["batch_size"])
    batches_per_epoch = int(config.get("batches_per_epoch", 200))
    weight_decay = float(config.get("weight_decay", 0.0))
    edges = dataset.trainable_edge_index
    num_edges = edges.size(1)
    generator = torch.Generator(device=edges.device)
    generator.manual_seed(int(config["seed"]) + int(epoch))

    total_bpr = 0.0
    total_reg = 0.0
    for _ in range(batches_per_epoch):
        index = torch.randint(0, num_edges, (batch_size,), device=edges.device,
                              generator=generator)
        users = edges[0, index]
        pos_items = edges[1, index]
        neg_items = dataset.negative_sample(users, pos_items, generator)

        bpr, reg = model.bpr_loss(dataset.norm_adj, users, pos_items, neg_items)
        loss = bpr + weight_decay * reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_bpr += float(bpr.detach())
        total_reg += float(reg.detach())

    denom = float(max(1, batches_per_epoch))
    return {"bpr": total_bpr / denom, "reg": total_reg / denom}


def save_checkpoint(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def run_training(config, args):
    device = resolve_device(args.device)
    seed = int(args.seed if args.seed is not None else config["seed"])
    if args.epochs is not None:
        config["epochs"] = int(args.epochs)
    set_seed(seed)

    dataset = Dataset(config, device)
    model = build_model(config, dataset).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    print("LightGCN | device=%s | users=%d | items=%d | params=%d"
          % (device, dataset.num_users, dataset.num_items,
             sum(p.numel() for p in model.parameters())))

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)
    k = int(config.get("top_k", 20))
    patience = int(config.get("patience", 10))
    batch_size = int(config.get("eval_batch_size", 1024))
    best_recall = -1.0
    patience_count = 0
    epoch_log = []

    for epoch in range(1, int(config["epochs"]) + 1):
        start = time.time()
        metrics = train_epoch(model, dataset, optimizer, config, epoch)
        val = evaluate(model, dataset, split="val", k=k, batch_size=batch_size)
        improved = val["recall"] > best_recall
        if improved:
            best_recall = val["recall"]
            save_checkpoint(os.path.join(out_dir, "best.pt"), {
                "epoch": int(epoch),
                "model_state_dict": model.state_dict(),
                "config": copy.deepcopy(config),
                "val_recall": float(val["recall"]),
                "val_ndcg": float(val["ndcg"]),
            })
        patience_count = 0 if improved else patience_count + 1
        row = {"epoch": epoch, "bpr": metrics["bpr"], "reg": metrics["reg"],
               "val_recall": val["recall"], "val_ndcg": val["ndcg"],
               "seconds": round(time.time() - start, 2)}
        epoch_log.append(row)
        print("Epoch %03d | bpr %.4f | reg %.4f | val R@%d %.6f | val N@%d %.6f | %.1fs"
              % (epoch, metrics["bpr"], metrics["reg"], k, val["recall"], k,
                 val["ndcg"], row["seconds"]), flush=True)
        if patience_count >= patience:
            print("Early stopping at epoch %d" % epoch)
            break

    checkpoint = load_checkpoint(os.path.join(out_dir, "best.pt"), device)
    model.load_state_dict(checkpoint["model_state_dict"])
    results = {
        "best_epoch": int(checkpoint["epoch"]),
        "val": evaluate(model, dataset, split="val", k=k, batch_size=batch_size),
        "test": evaluate(model, dataset, split="test", k=k, batch_size=batch_size),
        "epoch_log": epoch_log,
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    return results


def run_evaluation(config, args):
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required with --eval")
    device = resolve_device(args.device)
    dataset = Dataset(config, device)
    model = build_model(config, dataset).to(device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    result = evaluate(model, dataset, split=args.split,
                      k=int(config.get("top_k", 20)),
                      batch_size=int(config.get("eval_batch_size", 1024)))
    result["checkpoint"] = args.checkpoint
    result["epoch"] = int(checkpoint.get("epoch", 0))
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "eval_%s.json" % args.split)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
    return result


def build_parser():
    parser = argparse.ArgumentParser(description="LightGCN baseline framework")
    parser.add_argument("--config", required=True, help="path to YAML config")
    parser.add_argument("--eval", action="store_true", help="evaluate a checkpoint")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--device", default=None, help="cuda / cpu / auto")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.data_dir is not None:
        config["data_dir"] = args.data_dir
    if args.eval:
        return run_evaluation(config, args)
    return run_training(config, args)


if __name__ == "__main__":
    main()
