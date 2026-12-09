# Simulation and evaluation code

| Study or component | Location |
| --- | --- |
| Frozen ERA, filter-off, plain latent nearest neighbor, and cloning | [`heldout_eval`](code/heldout_eval/) |
| Main frozen evaluation and episode scoring | [`scored_eval`](code/scored_eval/) |
| Five independently trained controller pairs | [`five_seed_campaign`](code/five_seed_campaign/) and [`training_repeat_pilot`](code/training_repeat_pilot/) |
| Directional clustering versus all-survivor averaging | [`clustering_followup`](code/clustering_followup/) |
| Native nonlinear model predictive control | [`external_nmpc`](code/external_nmpc/) |
| Frozen NavRL transfer | [`external_navrl`](code/external_navrl/) |
| Matched external evaluation and solver diagnostics | [`external_scored`](code/external_scored/) and [`external_followup`](code/external_followup/) |
| World-frame commands, scene resets, and trace recording | [`sim_bridge`](code/sim_bridge/) |
| Historical schedule preparation and paired calculator | [`48h_preparation`](code/48h_preparation/) |

The inner `code/` directory preserves the path convention of the archived experiment workspace. In that layout, `code/` is a sibling of separately supplied directories such as `evidence_archive/` and `issues/`. Some launchers also expect machine-specific paths and verified artifacts. These scripts are provided as the historical run record, not advertised as standalone launchers from a public clone. The public CPU entry point is [`analysis/primary.py`](../analysis/primary.py).
