# ERA paper code

This directory contains the source and experiment settings for the ERA (Event-Retrieve-Action) simulated UAV navigation comparison. Start with `source/era_framework/agents/agent.py` for the training implementation, `heldout_eval/controllers.py` for frozen inference, and `scored_eval/metrics.py` for the episode score. The protocol JSON files record experimental inputs, including seeds, arm order and artifact identifiers.

| Part | Location |
|---|---|
| ERA encoder, memory, curriculum, simulation world and behavioral cloning | `source/` |
| Frozen ERA, filter-off, nearest-neighbor and cloning controllers | `heldout_eval/` |
| World-frame commands, matched initial conditions and scoring | `sim_bridge/`, `scored_eval/` |
| Native NMPC, frozen NavRL and matched external comparison | `external_nmpc/`, `external_navrl/`, `external_scored/`, `external_followup/` |
| Five independently trained controller pairs | `five_seed_campaign/`, `training_repeat_pilot/`, `protocols/five_seed.json` |
| Frozen clustering comparison | `clustering_followup/`, `protocols/clustering.json` |
| Paired primary analyses | `analysis/primary.py`, `48h_preparation/plan.py` |

Several historical folder names are retained because the frozen launchers check relative paths and hashes. The five-seed source comes from the sealed fresh-fit campaign bundle. Its continuation modules implement the second GPU leg. The clustering controller and supervisor retain the development and fixture modules that its frozen manifest checks.

## Recomputing the primary comparisons

Run these commands from this directory with Python 3.12 and NumPy. Supply the corresponding episode CSV separately. Each command prints the estimates and intervals to standard output.

```sh
python -B analysis/primary.py five-seed /path/to/flights.csv
python -B analysis/primary.py clustering /path/to/PAIRED_EPISODES.csv
python -B -m unittest discover -s scored_eval -p test_primary_analysis.py
```

The five-seed analysis reads seed, difficulty, scenario, arm, decisions, warnings and collisions. It checks coverage of the frozen schedule, pairs controllers within each scenario, then calculates the interval across the five training pairs. The clustering analysis reads one row per matched scenario with each arm's decision, warning and collision counts. It resamples scenario pairs within difficulty using the frozen generator, seed and arm order.

## Running the simulator

The archived workers use Isaac Sim 5.1 and PyTorch. Supply the demonstrations, model weights, matching memory bank, and controller-specific dependencies separately. Staging, qualification and continuation scripts expect the companion revision workspace and its pinned input paths. `training_repeat_pilot/common.py` and `heldout_eval/harness.py` define these inputs. The source code in `source/` preserves its original licenses. The pinned native acados build follows `external_nmpc/build_linux.sh`. For NavRL, populate `external_navrl/upstream/` at commit `3725bcc2e7c1be4ecf1455d922299ae85042603a`, including the checkpoint identified in `external_navrl/adapter.py`. Use `external_navrl/build_shield.py` with the upstream sources, matching their SHA-256 pins. Keep generated builds and run outputs outside the distributed source tree.
