# Event-Retrieve-Action (ERA)

Companion code for *Traceable Event-Centric Memory Retrieval for Simulated Unmanned Aerial Vehicle Navigation*. ERA retrieves stored encounter maneuvers and records which candidates contributed to a simulated flight command.

## Start here

- **Read the controller:** [ERA agent](src/era_framework/agents/agent.py), [knowledge bank](src/era_framework/agents/bank.py), and [frozen evaluation controllers](experiments/code/heldout_eval/controllers.py).
- **Recompute the main analyses:** follow the commands below or see the [reproduction guide](docs/reproduction.md).
- **Inspect the simulation runs:** see the [experiment map](experiments/README.md) and the [frozen protocols](protocols/).

## Repository layout

| Directory | Contents |
| --- | --- |
| [`src/`](src/) | ERA implementation, training, behavioral cloning, and shared simulator components |
| [`experiments/`](experiments/) | Archived simulation, evaluation, and baseline runners organized by study |
| [`analysis/`](analysis/) | CPU entry point for the five-seed and clustering analyses |
| [`protocols/`](protocols/) | Frozen study schedules, configuration, and artifact digests |
| [`tests/`](tests/) | CPU tests that run without datasets, checkpoints, or a simulator |
| [`docs/`](docs/) | Reproduction instructions and input requirements |

## Quick start

Run from the repository root with Python 3.12 in a virtual environment:

```sh
python -m pip install -r requirements-analysis.txt
python -B -m unittest discover -s tests -v
```

With the study CSVs supplied separately, recompute the primary score estimates and intervals:

```sh
python -B analysis/primary.py five-seed /path/to/flights.csv
python -B analysis/primary.py clustering /path/to/PAIRED_EPISODES.csv
```

Generated results, datasets, and model checkpoints are not included in the current source tree. Supporting simulation data are available from the corresponding author on reasonable request. Full simulation reproduction additionally requires the archived inputs and runtime described in the [reproduction guide](docs/reproduction.md).

## License

See [LICENSE](LICENSE) and the license files accompanying the implementation in [`src/`](src/).
