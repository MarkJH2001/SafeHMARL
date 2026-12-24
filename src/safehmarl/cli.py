"""Command line tools for training and evaluating the inspection hierarchy."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .allocation import GNN, METHODS
from .paths import resource_root

CONTROLLERS = ("qppo", "mappo", "ippo")


def _backend(name):
    os.environ["JAX_PLATFORMS"] = "cuda" if name == "gpu" else "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _host(tree):
    import jax
    import numpy as np

    if isinstance(tree, dict):
        return {key: _host(value) for key, value in tree.items()}
    array = np.asarray(jax.device_get(tree))
    return array.item() if not array.shape else array.tolist()


def _arrays(tree):
    import jax
    import numpy as np

    def label(path):
        return "__".join(
            str(getattr(key, "key", getattr(key, "name", getattr(key, "idx", key)))) for key in path
        )

    return {
        label(path): np.asarray(jax.device_get(value))
        for path, value in jax.tree_util.tree_flatten_with_path(tree)[0]
    }


def _profiles(args, config):
    if args.study == "controller":
        for controller in CONTROLLERS:
            yield controller, GNN, None
    elif args.study == "ablation":
        yield "qppo", GNN, config["initialization_seeds"][0]
    elif args.study == "allocation":
        for method in config["methods"]:
            for seed in config["initialization_seeds"] if method == GNN else [None]:
                yield "qppo", method, seed
    else:
        yield args.controller or "qppo", args.method or GNN, args.fit_seed


def _checkpoint(args, method, seed, config, records):
    root = resource_root()
    if args.study == "controller":
        return root / config["controller_reference"], None
    if method != GNN:
        return None, None
    if args.checkpoint:
        metadata = args.checkpoint.parent / "training.json"
        if metadata.exists():
            training = json.loads(metadata.read_text())
            if training["method"] != method:
                raise ValueError("The checkpoint and --method refer to different allocators")
            return args.checkpoint, training["model_config"]
        training = json.loads((root / "configs/training.json").read_text())
        return args.checkpoint, training["model"]
    for row in records:
        if row["method"] == method and row["initialization_seed"] == seed:
            return root / "checkpoints/allocation" / row["file"], row["model_config"]
    raise ValueError(f"No checkpoint for {method}, seed {seed}")


def evaluate(args):
    import jax
    import numpy as np

    from .allocation.factory import load_checkpoint, make_policy
    from .simulation.execution import load_execution
    from .simulation.rollout import make_matching_rollout

    root = resource_root()
    config = json.loads((root / "configs/evaluation.json").read_text())
    index = json.loads((root / "checkpoints/allocation/index.json").read_text())
    profiles = list(_profiles(args, config))
    initial = None
    if args.study:
        seeds = config["mission_seeds"]
        count = config["missions_per_seed"]
        with np.load(root / config["initial_states"], allow_pickle=False) as states:
            initial = dict(states)
        if any(len(arr) != count * len(seeds) for arr in initial.values()):
            raise ValueError("Initial states do not match the evaluation cohort")
    else:
        seeds, count = [args.seed], args.num_envs

    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "study": args.study or "demo",
        "mission_seeds": seeds,
        "missions_per_seed": count,
        "profiles": {},
    }
    study = "allocation" if args.study == "ablation" else args.study
    weight = 0.0 if args.study == "ablation" else config["execution_cost_weight"]
    # The three allocator fits share a compiled rollout and differ only in their weights.
    last = None
    for controller, method, seed in profiles:
        checkpoint, settings = _checkpoint(args, method, seed, config, index["checkpoints"])
        variables = load_checkpoint(checkpoint) if checkpoint else {}
        if last != (controller, method):
            execution = load_execution(
                controller=controller,
                controller_checkpoint=args.actor,
                pointing_hocbf=config[f"{study}_pointing_rows"] if study else None,
            )
            policy = make_policy(
                method,
                env=execution.env,
                model_config=settings,
                geometry_scale=config["geometry_scale_m"],
                coefficient=weight,
            )
            collect = make_matching_rollout(
                execution,
                policy,
                num_envs=count,
                option_steps=config["option_steps"],
                max_steps=config["horizon_steps"],
                record_lowlevel=args.record,
            )
            last = controller, method
        if args.study == "controller":
            profile = controller
        elif args.study == "ablation":
            profile = "geometry-only"
        elif checkpoint and not args.checkpoint:
            profile = f"{method}_seed{seed}"
        else:
            profile = method
        directory = args.output / profile
        directory.mkdir()
        batches = []
        for i, master in enumerate(seeds):
            state = (
                None
                if initial is None
                else {name: arr[i * count : (i + 1) * count] for name, arr in initial.items()}
            )
            key = jax.random.fold_in(jax.random.PRNGKey(master), 0)
            started = time.perf_counter()
            result = collect(variables, key, deterministic=True, initial_state=state)
            jax.block_until_ready(result)
            elapsed = time.perf_counter() - started
            metrics = _host(result["final_metrics"])
            np.savez_compressed(
                directory / f"initial_{master}.npz", **_arrays(result["initial_state"])
            )
            if args.record:
                np.savez_compressed(
                    directory / f"trajectory_{master}.npz", **_arrays(result["option_records"])
                )
            path = directory / f"metrics_{master}.json"
            _write(path, metrics)
            batches.append({"seed": master, "metrics": str(path.relative_to(args.output))})
            print(
                f"{profile}  {master}  {sum(metrics['safe_success'])}/{count} safe  "
                f"{np.mean(metrics['restricted_duration_s']):.2f} s restricted  "
                f"{elapsed:.2f} s elapsed",
                flush=True,
            )
        report["profiles"][profile] = {
            **execution.provenance,
            "method": "geometry-only" if args.study == "ablation" else method,
            "execution_cost_weight": weight if method == GNN else None,
            "fit_seed": seed if checkpoint and not args.checkpoint else None,
            "checkpoint": checkpoint.name if checkpoint else None,
            "batches": batches,
        }
        _write(args.output / "evaluation.json", report)


def train(args):
    from .training.allocation import fit

    root = resource_root()
    config = json.loads((root / "configs/training.json").read_text())
    if args.output.exists():
        raise FileExistsError(args.output)
    initial = config["fits"][0]
    fit(
        args.dataset or root / config["dataset"],
        args.output,
        method=args.method,
        seed=args.seed if args.seed is not None else initial["initialization_seed"],
        minibatch_seed=(
            args.minibatch_seed if args.minibatch_seed is not None else initial["minibatch_seed"]
        ),
        updates=args.updates if args.updates is not None else config["max_updates"],
        batch_size=args.batch_size if args.batch_size is not None else config["batch_size"],
        checkpoints=config["checkpoints"],
        model_config=config["model"],
        loss_config=config["loss"],
    )


def train_controller(args):
    from .allocation.factory import load_checkpoint, make_policy
    from .control.learning import train
    from .simulation.execution import load_execution

    root = resource_root()
    settings = json.loads((root / "configs/controller_training.json").read_text())
    reference = json.loads((root / "configs/evaluation.json").read_text())["controller_reference"]
    allocator = load_checkpoint(root / reference)
    args.output.mkdir(parents=True, exist_ok=False)
    with load_execution(
        controller="qppo",
        controller_checkpoint=args.initial,
        pointing_hocbf=settings["pointing_hocbf"],
    ) as execution:
        history = train(
            execution,
            make_policy(),
            allocator,
            seed=settings["seed"] if args.seed is None else args.seed,
            num_envs=settings["num_envs"] if args.num_envs is None else args.num_envs,
            rounds=settings["rounds"] if args.updates is None else args.updates,
            output=args.output / "qppo.npz",
            resume=args.initial is not None,
            continuation_steps=(
                settings["continuation_steps"]
                if args.initial is None and args.updates is None
                else 0
            ),
        )
    _write(args.output / "metrics.json", history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    evaluation = sub.add_parser("evaluate", help="Run inspection missions")
    evaluation.add_argument("--method", choices=METHODS)
    evaluation.add_argument("--controller", choices=CONTROLLERS)
    evaluation.add_argument("--actor", type=Path, help="Custom controller checkpoint (.npz)")
    study = evaluation.add_mutually_exclusive_group()
    study.add_argument(
        "--paper-controllers",
        dest="study",
        action="store_const",
        const="controller",
        help="Compare the three selected policies on the Table 3 missions",
    )
    study.add_argument(
        "--paper",
        dest="study",
        action="store_const",
        const="allocation",
        help="Evaluate the Table 2 cohort and all three learned fits",
    )
    study.add_argument(
        "--paper-ablation",
        dest="study",
        action="store_const",
        const="ablation",
        help="Repeat the allocation study with the completion-time weight set to zero",
    )
    evaluation.add_argument("--seed", type=int)
    evaluation.add_argument("--num-envs", type=int)
    evaluation.add_argument("--fit-seed", type=int)
    evaluation.add_argument("--checkpoint", type=Path)
    evaluation.add_argument(
        "--record", action="store_true", help="Save assignments and physical trajectories"
    )
    evaluation.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    evaluation.set_defaults(run=evaluate)

    training = sub.add_parser("train", help="Train the inspection-time GNN")
    training.add_argument("--method", choices=(GNN,), default=GNN)
    training.add_argument("--seed", type=int)
    training.add_argument("--minibatch-seed", type=int)
    training.add_argument("--updates", type=int)
    training.add_argument("--batch-size", type=int)
    training.add_argument("--dataset", type=Path)
    training.add_argument("--output", type=Path, default=Path("outputs/training"))
    training.set_defaults(run=train)

    controller = sub.add_parser("train-controller", help="Train the shared SE(3)-QPPO controller")
    controller.add_argument("--seed", type=int)
    controller.add_argument(
        "--updates", type=int, help="Run this many rounds in place of the full training schedule"
    )
    controller.add_argument("--num-envs", type=int)
    controller.add_argument(
        "--initial", type=Path, help="Continue from trained QPPO weights on full missions"
    )
    controller.add_argument("--output", type=Path, default=Path("outputs/controller"))
    controller.set_defaults(run=train_controller)
    for command in (evaluation, training, controller):
        command.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    if getattr(args, "num_envs", None) is not None and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.command == "evaluate":
        if args.study and any(
            v is not None
            for v in (
                args.checkpoint,
                args.actor,
                args.controller,
                args.method,
                args.fit_seed,
                args.num_envs,
                args.seed,
            )
        ):
            parser.error("Paper comparisons use fixed controllers, allocators and initial states")
        if args.method and args.method != GNN and (args.checkpoint or args.fit_seed is not None):
            parser.error("--checkpoint and --fit-seed require a trainable allocator")
        if args.checkpoint and args.fit_seed is not None:
            parser.error("Choose either --checkpoint or --fit-seed")
        args.seed = 61151501 if args.seed is None else args.seed
        args.num_envs = args.num_envs or 4
        args.fit_seed = 61140301 if args.fit_seed is None else args.fit_seed
    _backend(args.backend)
    args.run(args)
