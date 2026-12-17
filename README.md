# Adaptive trust scoring for Zero Trust Architecture

Code, Colab notebook and result files for the MSc Cyber Security final project *An Adaptive Trust Scoring Framework for Zero Trust Architecture Inspired by Proprietary Trading Risk Management* by Seth Nisala Gunawardana (TP125082, Asia Pacific University, dual award with De Montfort University).

The project compares three trust engines on the CMU CERT r4.2 insider-threat dataset (1,000 users, 70 insiders, scenarios 1 to 3), all reading the same out-of-sample behavioural signal:

1. a static snapshot-plus-threshold baseline (thresholds 60 and 80, after Jeong and Yang, 2025),
2. a time-decay (exponentially weighted) trust benchmark, added as a memory-only comparator,
3. the adaptive stateful engine whose dynamics are adapted from proprietary-trading risk management (asymmetric update, bounded decay, trailing threshold, privilege tiers, volatility gate, sticky lockout).

## Layout

| Folder | Content |
|---|---|
| `src/` | The engine (`adaptive_trust.py`), the data pipeline, analysis, sweep, ablation, diagnosis, latency and benchmark modules |
| `tests/` | 18 unit tests (10 for the engine and pipeline, 8 for the time-decay benchmark) |
| `notebooks/` | The Colab notebook that writes the modules to disk and reproduces the tables |
| `results/` | The benchmark result files (`bench_*.csv`) and the 8-seed repeats |

## Run the tests

```
pip install -r requirements.txt
pytest tests
```

## Reproduce the results

The CERT r4.2 data are not included (the licence and size do not allow it). Download `r4.2.tar.bz2` and `answers.tar.bz2` from the official CMU Software Engineering Institute release, place them in a `raw/` folder of your Drive project folder, and open the notebook in Google Colab. Part 2 rebuilds everything from the raw logs (hours); Parts 3 and 4 load the saved outputs and run in minutes.

## Notes and limits

- The data are synthetic and only scenarios 1 to 3 are present; absolute numbers should not be transferred to a production environment.
- Decisions are made on one score per user-day, so attacks shorter than a day cannot be resolved.
- The static baseline applies the published decision rule to a trained signal; it is not a reproduction of the full published model.
- The forgetting factor 0.5 of the time-decay benchmark was chosen after seeing the default results (post hoc).
- Latency figures depend on the machine and its load.

## Licence and citation

MIT licence (see `LICENSE`). Cite via `CITATION.cff` or the Zenodo DOI of the release.
