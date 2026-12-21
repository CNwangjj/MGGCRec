# Data

Place a dataset under `data/<name>/` and set `data_dir` in `config.yaml`:

```
data/<name>/raw/
├── user_list.txt    # header line + one user per line
├── item_list.txt    # header line + one item per line
├── train.txt        # "u i1 i2 ..." (one line per user) or "u i" (one pair per line)
├── valid.txt        # "u i" pairs
└── test.txt         # "u i" pairs
```

- `num_users` and `num_items` are `len(lines) - 1` of the corresponding list file.
- The validation file defaults to `valid.txt`; set `val_file: val.txt` in `config.yaml` if your dataset uses that name.
- User and item ids are 0-based dense integers.
- Duplicate items per user are removed and items are sorted at load time.
- Training interactions build the user-item bipartite graph and the symmetric
  normalized adjacency matrix `D^{-1/2} A D^{-1/2}`.
- Validation evaluation masks training items; test evaluation masks training
  and validation items.
- Uniform negative sampling excludes all observed training items of each user.
