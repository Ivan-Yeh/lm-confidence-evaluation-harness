# Packed results

Everything of value from `/hdd/ivny`, compressed into files under 50 MB so that GitHub accepts them.
`/hdd` is cleaned regularly; this folder is the copy that survives.

**Only need the numbers?** `summary/*.csv` is readable as is, no unpacking:

| File | Rows |
|---|---|
| `summary/in_domain_all_methods_five_runs.csv` | gECE, FD, ECE, AUROC, dAUROC for every dataset, method, model and run |
| `summary/ralc_in_and_cross_domain_run0.csv` | RALC before and after, all 9 train/test pairs |
| `summary/correctness_change.csv` | How often rewriting changes whether an answer is correct |
| `summary/entailment.csv` | How well a rewrite keeps the original meaning |

## Unpacking

Python 3.8+ is enough; nothing to install. Run from the repo root:

```
python data_archive/unpack.py --list                                   # what there is
python data_archive/unpack.py --verify                                 # are the archives intact?
python data_archive/unpack.py --dest /hdd/ivny                         # everything
python data_archive/unpack.py --dest /hdd/ivny --only 1_current        # current results only
python data_archive/unpack.py --dest /tmp/x --only beta_guided_five_runs
python data_archive/unpack.py --dest /tmp/x --path calibration_performance.csv
```

- `--only` matches part of a unit name, `--path` part of a file path. Both can be repeated.
- Checksums are verified. Existing files are never overwritten unless you add `--force`.
- The analysis scripts read `/hdd/ivny`. On another machine unpack anywhere and link it: `ln -s <folder> /hdd/ivny`.
- To load the pickles, run Python from the repo root (they need `lm_conf`), with pandas installed.

## What is inside

| Folder | Contents |
|---|---|
| `1_current/` | The 2026-12-30 rerun: answers, RALC in- and cross-domain, scalar, Hedged QA, Beta-Guided, all repeated runs, grades, metrics |
| `2_superseded/` | Earlier results: April 2026 runs, top-k ablation, the first rerun without shuffling, Gemma with the old judge prompt |
| `3_raw_gemma/` | Raw Together batch requests and responses for Gemma, with token probabilities. Rarely needed: the processed answers are in `1_current/`. **Not on GitHub** (837 MB, git-ignored): it exists only on the lab machine, and `unpack.py` skips it elsewhere |
| `files.csv` | Every original file: path, size, checksum, archive |
| `archives.csv` | Every archive file: size, checksum |

What each file and column means: `docs/results-guide.md`.

- An archive over 48 MB is cut into `.part00`, `.part01`, ... `unpack.py` joins them. By hand: `cat X.tar.xz.part* | tar -xJf -`.
- Identical files are stored once and restored to every place, so by hand you may miss copies. Prefer `unpack.py`.
- Left out: model weights, caches, job logs, and prompt files that `beta_rerun.py`, `beta_extra.py` and `hedged_rescore.py` rebuild.
- Account ids were removed from the Together `manifest.json`.

## Prompt for an agent

Copy this and fill in the last line:

```
The results of this project are packed in data_archive/. Read AGENTS.md, data_archive/README.md and docs/results-guide.md first.
1. If data_archive/summary/*.csv already answers my question, use it and do not unpack anything.
2. Otherwise run `python data_archive/unpack.py --verify`, then `--list`, and check the free disk space.
3. Unpack only the units you need with --only or --path. Use --dest /hdd/ivny if that folder exists and is mine; otherwise use an
   empty folder outside the git repo and tell me where it is. Never use --force without asking me.
4. The last line must say "0 problems". If not, stop and show me the messages.
5. Load pickles from the repo root with pandas. Metrics come from lc_prompt_v2/appendix/, not from the folders of the same name outside it.
   Ignore columns named *_beta_guided_*: the current Beta-Guided runs are in lc_prompt_v2/followup/.
6. Do not commit unpacked data.
What I need: <everything / the RALC rewrites for MMLU / ...>
```

## Packing new results

```
python data_archive/pack.py --src /hdd/ivny --check     # units, what is left out, possible secrets
python data_archive/pack.py --src /hdd/ivny             # about 12 minutes with 12 processes
python data_archive/summarise.py                        # needs pandas
python data_archive/unpack.py --verify
```

New folders need a line in `UNITS` in `pack.py`; `--check` prints `NOT IN ANY UNIT` for files without one.
Git keeps every version of an archive, so repack only when results have really changed.
