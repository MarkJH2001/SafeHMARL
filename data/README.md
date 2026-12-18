# Gateway inspection data

Run `python -m safehmarl.results --output outputs/paper --figures` to compute
Tables 2 and 3 and plot the allocation, coordination, training and safety
comparisons. The task dimensions, random seeds and SHA-256 checksums are in
[manifest.json](manifest.json).

To summarize a new run, pass its directory to
`python -m safehmarl.results --evaluation outputs/run --output outputs/report`.
The resulting `evaluation.csv` groups missions by allocator or controller.
Controller runs report the time from entry into the visit radius to observation
acceptance on the final assignment and the RMS acceleration correction.

## Viewpoint assignment

`allocation/training.npz` contains three decision states from each of 512 source
missions. The split is by mission, with 384 for training and 128 for validation.
Each mission has eight candidate slots at the initial decision and four at each
of two later decisions. The 4,762 distinct rollouts provide the training and
validation targets. `valid` marks filled slots, `executed_here` marks distinct
rollouts and `split_train` identifies training rows. Target indices start at zero.

`allocation/initial_states.npz` stores 256 initial conditions in seed order,
with 32 missions per seed. The mission axis in `allocation/evaluation.npz` follows
the same order. Each `method__metric` array starts with the fit and mission axes.
The GNN has three fits. VRP, HAAL and REDA each have one profile. The comparison
averages over fits and resamples the same missions across all methods for the
bootstrap intervals in Fig. 5. In `first_visit_step`, a value of 2401 denotes a
viewpoint without an observation during the 2400 policy steps.

Tables 2 and 3 use the same initial conditions. The [evaluation settings](../configs/evaluation.json)
specify the allocator fits, mission order and safety constraints for each study.
All four allocators in Table 2 share the same pointing guidance and auxiliary
pointing constraints. The controller comparison in Table 3 uses pointing
guidance with the collision filter and a fixed GNN (`controller_reference.msgpack`).

## Component comparisons

| File under `components/` | Observation unit |
| --- | --- |
| `persistence.csv` | One rule and one GNN fit evaluated on 64 shared missions. The three fits give 192 runs per rule. |
| `persistence_ci.json` | Archived 95% intervals from resampling fits and missions for Fig. 7. |
| `training.csv` | Learning curves through round 64, averaged over 32 evaluation missions for each policy and seed. |
| `controller.csv` | One mission for each selected policy after 153,815 additional joint steps. Table 3 covers 256 missions per policy. |
| `controller_seeds.csv` | One policy and training seed on a separate set of 256 missions. |
| `safety.csv` | Paired trials with actuator clipping or a translational CBF and separate motion limits on 128 missions. Mesh contacts come from MuJoCo replay. |
| `safety_history.csv` | Policy-step samples from mission 6 (zero-based) of the filter comparison. |
| `substeps.csv` | Minimum clearance between joint QP updates in two batches of 32 missions. |

Restricted time assigns 600 s to an incomplete or unsafe run. The safety
comparison reports elapsed time to coverage, even for trajectories that violate
clearance. Pairwise margins are measured relative to 4.8 m.

Total path length and velocity increment each sum over the three spacecraft.
Nominal and applied effort use the corresponding normalized commands, with
squared norms averaged over spacecraft and summed over policy steps.
`near_field_s` averages the recorded entry-to-acceptance times within a mission.
`near_field_samples` counts the available observations. Table 3 weights missions
equally, including those with fewer timing samples.
