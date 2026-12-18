# SafeHMARL

**Safe Hierarchical Multi-Agent Reinforcement Learning for Multi-Spacecraft Close-Proximity Inspection**

Junhao Hou, Zeyang Zhao, Jinling Qi, and Qiang Shen

Shanghai Jiao Tong University · Innovation Academy for Microsatellites of Chinese Academy of Sciences

[Project page](https://markjh2001.github.io/SafeHMARL/) · [Video](https://markjh2001.github.io/SafeHMARL/#video) · [Data](data/README.md)

Three spacecraft inspect eight targets on Lunar Gateway. A graph neural network estimates how long each assignment will take to complete the inspection. At each decision, a spacecraft keeps its target if it is making progress toward an observation. The shared SE(3)-QPPO policy commands acceleration and torque, and a joint safety filter coordinates collision avoidance.

[<img src="https://markjh2001.github.io/SafeHMARL/static/images/safehmarl_demo_poster_tight.jpg" width="640" alt="Three inspector spacecraft around Lunar Gateway">](https://markjh2001.github.io/SafeHMARL/#video)

## Installation

The experiments use Python 3.12 and JAX. Clone the repository and install the dependencies.

```bash
git clone https://github.com/MarkJH2001/SafeHMARL.git
cd SafeHMARL
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

For a CUDA 13 installation, run `pip install -e '.[cuda,plots]'` and add `--backend gpu` to the simulation and training commands.

## Results

The following command computes Tables 2 and 3, the observation times and their bootstrap intervals in Fig. 5, and the coordination, learning and safety statistics.

```bash
python -m safehmarl.results --output outputs/paper --figures
```

Across 256 missions, GNN and VRP both finished in about 174 s. GNN reached the sixth observation 7.9 s earlier and made 38% fewer unfinished task switches. With progress feedback, all 192 runs finished safely, compared with 164 under time-based retention and 137 under completion-based retention.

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

The default controller is `qppo` with the `execution-aware` allocator. Select a baseline with `--method vrp`, `--method haal`, `--method reda`, `--controller mappo` or `--controller ippo`.

Both comparisons start from the 256 initial states in [data/allocation](data/allocation). The allocation study evaluates three GNN fits and the three baselines. The control study holds the allocator fixed across policies.

```bash
safehmarl evaluate --paper --output outputs/allocation
safehmarl evaluate --paper-controllers --output outputs/control
python -m safehmarl.results --evaluation outputs/allocation --output outputs/allocation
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
