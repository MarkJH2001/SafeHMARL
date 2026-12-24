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

[Evaluation data](allocation/evaluation.npz) contain the mission outcomes in Table 2 and the observation times in Fig. 5. The array keys have the form `method__metric`. The four prefixes are `execution_aware` (GNN), `hungarian`, `compatibility` and `da` (deferred acceptance). Each array begins with the model and mission axes. The GNN has three fits and the other methods have one run per mission.

[Initial states](allocation/initial_states.npz) follow the same mission order. Each of eight seeds contributes 32 missions. The three spacecraft inspect eight of sixteen targets per mission. The control policy, pointing guidance, progress rule and collision filter are common to all four methods.

| Field | Meaning |
| --- | --- |
| `safe_success`, `coverage` | Safe mission completion and the fraction of assigned inspection targets observed. |
| `steps`, `duration_s`, `restricted_duration_s` | Policy steps and elapsed time. Restricted duration assigns 600 s to an incomplete or unsafe mission. |
| `path_m`, `nominal_effort`, `unfinished_switches` | Total path length, nominal control effort and reassignments of unfinished tasks. |
| `first_visit_step`, `first_visit_accepting_agents` | First accepted observation for each target and the observing spacecraft. Mask the catalog with `active_targets` from the initial states. |
| `min_pair_distance_m`, `min_station_physical_clearance_m` | Minimum spacecraft separation and minimum clearance from the station. |
| `mesh_contact_states` | Number of states with contact in the MuJoCo replay. |

For Fig. 5, sort the eight observation steps per mission and multiply by 0.25 s. A step value of 2401 denotes an unobserved target. The Hungarian run at seed 6925107, index 0, reached seven targets. Its eighth observation is capped at the 600 s horizon. The time differences are baseline minus GNN. The 10,000 paired bootstrap replicates resample the same missions across methods and independently resample the three GNN fits.

[Figure 6](allocation/mission) uses seed 6925106, zero-based mission index 2 and GNN fit 61140301. The CSV files give the spacecraft positions, viewpoint coordinates, assignment intervals and observation events. Spacecraft and viewpoint numbers start at one in these files. Mission durations are 110.00 s for GNN, 308.75 s for Hungarian, 336.50 s for Compatibility and 179.50 s for DA.

[The ablation](allocation/ablation.npz) sets the prediction weight to zero for the same 256 missions. Its metric arrays have a single mission axis. The [evaluation settings](../configs/evaluation.json) list the seeds, control period and time limit.

## Training data

`allocation/training.npz` contains three decision states from each of 512 source
missions. The split is by mission, with 384 for training and 128 for validation.
Each mission has eight candidate slots at the initial decision and four at each
of two later decisions. The 4,762 distinct rollouts provide the training and
validation targets. `valid` marks filled slots, `executed_here` marks distinct
rollouts and `split_train` identifies training rows. Target indices start at zero.

## Component comparisons

Table 3 uses the same 256 initial conditions and a fixed GNN (`controller_reference.msgpack`) for all three pose control policies.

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
