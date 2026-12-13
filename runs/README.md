# runs/

Per-run outputs (plots, checkpoints, predictions) go in `runs/<run_id>/` and are not committed.
`experiments.jsonl` is the append-only experiment log. It is committed so every reported number
can be traced back to the config, git commit, seed, dataset version and hardware that produced it.
Never edit or delete lines in it by hand.
