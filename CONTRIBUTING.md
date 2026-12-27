# Contributing

1. Pick or open an issue; assign yourself.
2. Branch from `main`: `exp/<short-name>`, `eval/<short-name>`, `infra/<short-name>` or `docs/<short-name>`.
3. Change `tools/build_notebook.py` (not the `.ipynb`), then regenerate:
   `python tools/build_notebook.py`. Commit both files.
4. Run quick mode on Colab before opening a pull request and paste the main-loop log into the PR.
5. Open a pull request that references the issue (`Closes #N`). One approving review is required.

Results: put curated outputs of a reported run in `results/<run>_<date>/` (config, `env.json`,
`calibration.json`, `SUMMARY.csv`, figures). Do not commit model weights, parquet files or image dumps.
