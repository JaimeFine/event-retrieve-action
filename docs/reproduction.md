# Reproduce the paper analyses

## CPU analysis from episode records

From the repository root, use Python 3.12 and install the dependencies from [`requirements-analysis.txt`](../requirements-analysis.txt). Then run either command with its matching CSV:

```sh
python -B analysis/primary.py five-seed /path/to/flights.csv
python -B analysis/primary.py clustering /path/to/PAIRED_EPISODES.csv
```

| Command | Required records | Statistical unit |
| --- | --- | --- |
| `five-seed` | One row per scored flight with `seed`, `difficulty`, `scenario`, `arm`, `decisions`, `warnings`, and `collisions`. | Five training-pair contrasts per difficulty, each computed over the same matched scenarios. |
| `clustering` | One row per matched scenario with `difficulty`, `scenario`, and `{arm}_{decision,warning,collision}_count` columns for both arms. | Matched scenario pairs resampled within each difficulty. |

Both commands check the supplied IDs against the [frozen protocols](../protocols/) and print JSON to standard output. The episode score is `(decisions - warnings - collisions) / max(1, decisions)`. Do not pass unscored qualification flights or interrupted attempts. The CPU commands do not train or run controllers.

## Simulator workflows

The [experiment directory](../experiments/) records the simulator and baseline workflows. The archived workers used Isaac Sim 5.1 and PyTorch. Full replay needs the companion workspace, pinned demonstrations, model weights, matching memory bank, and controller-specific dependencies. See the [paired-training input setup](../experiments/code/training_repeat_pilot/common.py) and [frozen evaluation input setup](../experiments/code/heldout_eval/harness.py).

- Native NMPC: see the [pinned acados build script](../experiments/code/external_nmpc/build_linux.sh).
- Frozen NavRL: see the [upstream and checkpoint pins](../experiments/code/external_navrl/upstream_pins.json) and the [shield build helper](../experiments/code/external_navrl/build_shield.py).

Keep generated builds and run outputs outside the distributed source tree. The records and model artifacts are not part of this source release.
