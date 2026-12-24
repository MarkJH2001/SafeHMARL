# SafeHMARL

**Safe Hierarchical Multi-Agent Reinforcement Learning for Multi-Spacecraft Close-Proximity Inspection**

Junhao Hou, Zeyang Zhao, Jinling Qi, and Qiang Shen

Shanghai Jiao Tong University · Innovation Academy for Microsatellites of Chinese Academy of Sciences

[Project page](https://markjh2001.github.io/SafeHMARL/) · [Video](https://markjh2001.github.io/SafeHMARL/#video) · [Data](data/README.md)

Three spacecraft inspect eight targets on Lunar Gateway. A graph neural network estimates how long each assignment will take to complete the inspection. At each decision, a spacecraft keeps its target if it is making progress toward an observation. The shared SE(3)-QPPO policy commands acceleration and torque, and a joint safety filter coordinates collision avoidance.

[<img src="https://markjh2001.github.io/SafeHMARL/static/images/safehmarl_demo_poster_tight.jpg" width="640" alt="Three inspector spacecraft around Lunar Gateway">](https://markjh2001.github.io/SafeHMARL/#video)

## Installation

Use Python 3.12. The following commands install the CPU environment for the allocation study and plots.

```bash
git clone https://github.com/MarkJH2001/SafeHMARL.git
cd SafeHMARL
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

To reproduce the controller study on an NVIDIA GPU, install [requirements-controller.txt](requirements-controller.txt) in a separate Python 3.12 environment. For CUDA 13, run `pip install -e '.[cuda,plots]'` and add `--backend gpu` to the simulation and training commands.

## Results

Rebuild Tables 2 and 3, the observation times and trajectories in Figs. 5 and 6, and the coordination, training and safety plots from the [recorded missions](data).

```bash
python -m safehmarl.results --output outputs/paper --figures
```

### Viewpoint assignment

The three spacecraft start from the same 256 initial conditions under each allocator. Each GNN entry averages three independently trained models. The 600 s limit applies to unfinished inspections.

| Allocator | Safe missions | Mean restricted duration (s) | Total path (m) | Nominal effort | Unfinished reassignments |
| --- | ---: | ---: | ---: | ---: | ---: |
| GNN | 256 | 174.19 | 178.42 | 9.79 | 0.365 |
| Hungarian | 255 | 222.40 | 223.87 | 16.78 | 1.270 |
| Compatibility | 256 | 198.44 | 203.85 | 12.32 | 0.656 |
| DA | 256 | 192.98 | 193.23 | 12.21 | 0.730 |

The [three baselines](src/safehmarl/allocation/baselines.py) differ in how they assign the available spacecraft to open targets.

- **Hungarian** minimizes the sum of distances to the approach guidance points ([Hu et al.](https://doi.org/10.1016/j.ast.2022.107494), [Li et al.](https://doi.org/10.1016/j.ast.2022.107917)).
- **Compatibility** minimizes the number of obstructed approaches and breaks ties by total geometric cost ([Govoni et al.](https://doi.org/10.1016/j.ast.2025.111058)).
- **Deferred acceptance (DA)** lets targets propose in order of estimated travel time. Each spacecraft ranks proposals by the longer of the estimated travel and pointing times ([Zhu et al.](https://doi.org/10.1016/j.ast.2026.113895)).

Setting the weight of the learned completion-time prediction to zero gives a mean restricted duration of 194.04 s. The paired reduction with the learned term is 19.85 s (95% bootstrap interval 12.67–27.38 s).

### Progress feedback and pose control

On a separate set of 64 missions with three GNN fits, progress feedback completed all 192 runs safely, compared with 164 for time-based retention and 137 for completion-based retention.

| Policy | Restricted time (s) | Total Δv (m/s) | Near-field acceptance (s) | Safe completion | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| SE(3)-QPPO | 179.6 | 12.16 | 0.44 | 100.00% | 100.00% |
| MAPPO | 266.4 | 17.23 | 1.81 | 92.19% | 99.02% |
| IPPO | 239.0 | 16.84 | 2.11 | 96.09% | 99.51% |

With CBF filtering, the spacecraft maintained separation and station clearance on all 128 collision-avoidance missions. MuJoCo replay found no contact with the station mesh.

## Simulation

Run a mission and save the assignments, spacecraft trajectories and observation events.

```bash
safehmarl evaluate --num-envs 1 --record --output outputs/demo
```

The default controller is `qppo` with the `execution-aware` allocator. Select an allocator with `--method hungarian`, `--method compatibility` or `--method da`. Select a controller with `--controller mappo` or `--controller ippo`.

Both comparisons start from the 256 initial states in [data/allocation](data/allocation). The allocation study evaluates three GNN fits and the three baselines. The ablation uses the same initial states with the prediction weight set to zero. The control study holds the allocator fixed across policies.

```bash
safehmarl evaluate --paper --output outputs/allocation
safehmarl evaluate --paper-ablation --output outputs/geometry
python -m safehmarl.results --evaluation outputs/allocation --output outputs/allocation
python -m safehmarl.results --evaluation outputs/geometry --output outputs/geometry
```

For the controller comparison, run the following in the controller environment.

```bash
safehmarl evaluate --paper-controllers --backend gpu --output outputs/control
python -m safehmarl.results --evaluation outputs/control --output outputs/control
```

## Training

The SE(3)-QPPO actor trains for 64 rounds across the approach, capture and full inspection stages, followed by 153,815 joint steps on full missions. The three GNN fits share a dataset of candidate assignments from 384 training and 128 validation missions.

```bash
safehmarl train-controller --output outputs/controller
safehmarl train --seed 61140301 --minibatch-seed 61140302 --output outputs/allocator
safehmarl evaluate --actor outputs/controller/qppo.npz \
  --checkpoint outputs/allocator/parameters_05000.msgpack --output outputs/trained
```

The [training configuration](configs/training.json) lists the three seed pairs and checkpoint intervals. Table 2 uses the GNN weights at update 5,000. The [evaluation configuration](configs/evaluation.json) specifies the mission order and the reference allocator for Table 3.

## Acknowledgments

We thank the authors of [SmallSatSim](https://github.com/usclaser/smallsat-sim) for their spacecraft simulation work and Lunar Gateway geometry, [JaxMARL](https://github.com/bold-lab-ai/JaxMARL) for its functional multi-agent learning design, and [CBFpy](https://github.com/StanfordASL/cbfpy) and [QPax](https://github.com/qpax-solver/qpax) for their safety filtering and optimization tools.

## License

The original SafeHMARL source code is released under the [MIT License](LICENSE).
See [NOTICE](NOTICE) for third-party components and their licenses.
