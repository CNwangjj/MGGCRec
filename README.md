# MGGCRec — Recommendation Research Framework

## Overview

This repository provides a basic experimental framework for graph-based
collaborative filtering, including data processing, training, evaluation, and
a standard LightGCN baseline.

This release is a framework-only version: it contains generic experiment
utilities and a standard LightGCN baseline, and it does not include the
proposed MGGCRec model or any of its components.

The proposed MGGCRec model is not included in the current release. Further
research components may be released in future versions.

## Environment

- Python >= 3.10
- PyTorch >= 2.1
- NumPy >= 1.24
- PyYAML >= 6.0

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended for training and evaluation; the code also runs on
CPU.

Quick smoke test on a synthetic dataset:

```bash
python tests/test_smoke.py
```

## Data Format

Place each dataset under the configured `data_dir`:

```
<data_dir>/raw/
├── user_list.txt    # header line + one user id per line
├── item_list.txt    # header line + one item id per line
├── train.txt        # "u i1 i2 ..." or "u i"
├── valid.txt        # validation pairs "u i"
└── test.txt         # test pairs "u i"
```

See [`data/README.md`](data/README.md) for details. Validation masks training
items; test masks training and validation items.

## Training

```bash
python main.py --config config.yaml
```

The training script samples user-item interactions, trains the LightGCN
baseline with BPR loss and L2 regularization, evaluates validation Recall@K
after each epoch, saves the best checkpoint to `checkpoints/best.pt`, and
applies early stopping. Optional flags: `--data-dir`, `--output-dir`,
`--device cuda|cpu`, `--epochs N`, `--seed N`.

## Evaluation

```bash
python main.py --config config.yaml --eval --checkpoint checkpoints/best.pt
```

Use `--split val` to evaluate on the validation split. The script reports
full-catalogue Recall@20 and NDCG@20 and writes `checkpoints/eval_<split>.json`.

The default configuration values are generic examples for running the
framework, not tuned or reported results.

## Reference

```bibtex
@inproceedings{he2020lightgcn,
  title     = {LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation},
  author    = {He, Xiangnan and Deng, Kuan and Wang, Xiang and Li, Yan and Zhang, Yongdong and Wang, Meng},
  booktitle = {Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages     = {639--648},
  year      = {2020}
}
```
