# Event-Retrieve-Action (ERA)

Companion code for *Traceable Event-Centric Memory Retrieval for Simulated Unmanned Aerial Vehicle Navigation*. ERA uses stored simulated encounters to select velocity commands and traces those commands back to the retrieved maneuvers.

## Repository layout

| Path | Contents |
| --- | --- |
| [`code/source/`](code/source/) | ERA implementation, training code, behavioral cloning, and shared simulation components |
| [`code/heldout_eval/`](code/heldout_eval/) and [`code/scored_eval/`](code/scored_eval/) | Frozen controller evaluation, scoring, and tests |
| [`code/analysis/`](code/analysis/) and [`code/protocols/`](code/protocols/) | Primary analysis entry point and frozen experiment schedules |
| [`code/five_seed_campaign/`](code/five_seed_campaign/) and [`code/clustering_followup/`](code/clustering_followup/) | Five-seed and clustering experiment runners |
| [`code/external_nmpc/`](code/external_nmpc/) and [`code/external_navrl/`](code/external_navrl/) | External controller adapters |

The [code guide](code/README.md) maps the remaining directories and explains the archived simulator inputs. Directory names under `code/` follow the relative paths recorded by the experiment launchers and manifests.

## Reproduce the primary analyses

From the repository root, use Python 3.12 in a virtual environment. Supply the episode CSVs separately.

```sh
python -m pip install -r requirements-analysis.txt
python -B -m unittest discover -s code/scored_eval -p test_primary_analysis.py
python -B code/analysis/primary.py five-seed /path/to/flights.csv
python -B code/analysis/primary.py clustering /path/to/PAIRED_EPISODES.csv
```

The analysis commands print estimates and intervals as JSON. The corresponding author can provide the supporting simulation data on reasonable request.

The archived simulation runs used Isaac Sim 5.1 and PyTorch. Simulation reproduction requires the separately supplied checkpoints, memory banks, demonstrations, and workspace assets described in the [code guide](code/README.md). The CPU analysis environment above is sufficient for recomputing the primary statistics from episode CSVs.

## License

See [LICENSE](LICENSE) and the license files accompanying the source in [`code/source/`](code/source/).
