"""Fit SAIL-JEPA on complete archived Fossen simulations and evaluate holdouts."""

import argparse
from dataclasses import asdict, fields, is_dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_greybox_routes import sha, write_json
from world.sail_jepa import SailJEPA, SailJEPAConfig
from world.sail_jepa_data import SailJEPADataset, collate_sail_jepa


ROOT = Path("runs/sail-jepa-20261209")


def map_batch(function, *batches):
    sample = batches[0]
    if is_dataclass(sample):
        return type(sample)(**{
            field.name: map_batch(function, *(getattr(batch, field.name) for batch in batches))
            for field in fields(sample)
        })
    if sample is None:
        return None
    return function(*batches)


def atomic_save(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def make_cache(directory, samples_per_route, seed, config):
    cache_dir = directory / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    split_batches = {}
    manifest = {}
    signature = dict(
        samples_per_route=samples_per_route, seed=seed, model_config=asdict(config),
        sources={path: sha(Path(path)) for path in ("world/sail_jepa.py", "world/sail_jepa_data.py")},
    )
    for split in ("train", "validation", "test"):
        path = cache_dir / f"{split}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if saved["signature"] != signature:
                raise ValueError(f"{path} belongs to another data protocol. Choose a new output directory.")
            split_batches[split] = saved["batch"]
            manifest[split] = dict(saved["metadata"], cache_sha256=sha(path))
            continue
        dataset = SailJEPADataset(
            split, samples_per_route=samples_per_route, low_steps=config.low_steps, seed=seed,
        )
        try:
            metadata = dict(examples=len(dataset), sources=dataset.provenance)
            chunks = []
            began = perf_counter()
            for start in range(0, len(dataset), 32):
                samples = [dataset[index] for index in range(start, min(start + 32, len(dataset)))]
                chunks.append(collate_sail_jepa(samples))
                if (start + 32) % 256 == 0:
                    print(f"{split} data {min(start + 32, len(dataset))}/{len(dataset)} "
                          f"in {perf_counter() - began:.1f} s", flush=True)
        finally:
            dataset.close()
        if not chunks:
            raise ValueError(f"No data in {split}")
        batch = map_batch(lambda *items: torch.cat(items, dim=0), *chunks)
        atomic_save(dict(signature=signature, metadata=metadata, batch=batch), path)
        split_batches[split] = batch
        manifest[split] = dict(metadata, cache_sha256=sha(path))
        print(f"{split} data ready: {len(batch.actions)} examples", flush=True)
    write_json(cache_dir / "manifest.json", dict(signature=signature, splits=manifest))
    return split_batches


@torch.no_grad()
def average_loss(model, batch, batch_size):
    model.eval()
    sums = {}
    example_count = len(batch.actions)
    for start in range(0, example_count, batch_size):
        piece = map_batch(lambda x: x[start:start + batch_size], batch)
        loss, metrics = model.loss(piece)
        for key, value in dict(metrics, total=loss).items():
            sums[key] = sums.get(key, 0.0) + float(value) * len(piece.actions)
    return {name: total / example_count for name, total in sums.items()}


@torch.no_grad()
def test_metrics(model, batch, batch_size):
    model.eval()
    positional_error, persistence_error, angles, coverage, sigma = [], [], [], [], []
    tactical_position, tactical_speed, horizon = [], [], []
    for start in range(0, len(batch.actions), batch_size):
        item = map_batch(lambda x: x[start:start + batch_size], batch)
        present = model.encode(item.context)
        low = model.dynamics(present, item.actions)
        future = model.physics(low.mean)
        physical_delta = (future[..., :2] - item.physics_future[..., :2]) * 32
        positional_error.append(physical_delta.square().sum(-1))
        stationary = (item.physics_current[:, None, :2] - item.physics_future[..., :2]) * 32
        persistence_error.append(stationary.square().sum(-1))
        angles.append(((future[..., 3:5] - item.physics_future[..., 3:5]) * (180 / np.pi)).square())
        target = model.encode(item.low_target, target=True)
        coverage.append(((target - low.mean).abs() <= 1.644854 * low.std).float().mean(-1))
        sigma.append(low.std.mean(-1))
        tactical = model.tactical(present, item.route_context, item.tactical_horizon_seconds)
        offset = (tactical.subgoal[..., :2] - item.tactical_subgoal[..., :2]) * 1000
        tactical_position.append(offset.square().sum(-1))
        tactical_speed.append((tactical.subgoal[..., 4] - item.tactical_subgoal[..., 4]).square())
        horizon.append(item.tactical_horizon_seconds)
    position = torch.cat(positional_error)
    persistence = torch.cat(persistence_error)
    attitude = torch.cat(angles)
    latent_coverage = torch.cat(coverage)
    scales = torch.cat(sigma)
    horizon = torch.cat(horizon)
    position_tactical = torch.cat(tactical_position)
    speed_tactical = torch.cat(tactical_speed)
    low_valid = batch.low_valid if batch.low_valid is not None else torch.ones_like(position, dtype=torch.bool)
    high_valid = batch.tactical_valid if batch.tactical_valid is not None else torch.ones_like(horizon, dtype=torch.bool)
    low_rows = []
    for k in range(model.config.low_steps):
        mask = low_valid[:, k]
        if mask.any():
            low_rows.append(dict(
                horizon_seconds=(k + 1) * model.config.control_dt_seconds, windows=int(mask.sum()),
                position_rmse_m=float(position[mask, k].mean().sqrt()),
                persistence_rmse_m=float(persistence[mask, k].mean().sqrt()),
                roll_pitch_rmse_deg=attitude[mask, k].mean(0).sqrt().tolist(),
                nominal_90_percent_latent_interval_coverage=float(latent_coverage[mask, k].mean()),
                mean_latent_std=float(scales[mask, k].mean()),
            ))
    tactical_rows = []
    for lo, hi in ((600, 1800), (1800, 7200), (7200, 21601)):
        mask = high_valid & (horizon >= lo) & (horizon < hi)
        if mask.any():
            tactical_rows.append(dict(
                range_minutes=[lo / 60, min(hi, 21600) / 60], windows=int(mask.sum()),
                position_rmse_m=float(position_tactical[mask].mean().sqrt()),
                speed_rmse_mps=float(speed_tactical[mask].mean().sqrt()),
            ))
    return dict(low=low_rows, tactical=tactical_rows)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    data_config = SailJEPAConfig()
    base_config = replace(data_config, variance_weight=args.variance_weight, min_std=args.min_std)
    config = replace(base_config, physics_weight=0.0) if getattr(args, "no_joint_physics", False) else base_config
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "model.pt"
    if path.exists():
        raise FileExistsError(f"Trained model already exists at {path}")
    data_directory = getattr(args, "shared_data_dir", None) or args.data_dir or args.output_dir
    data = make_cache(data_directory, args.samples_per_route, args.seed, data_config)
    model = SailJEPA(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    best = float("inf")
    best_path = args.output_dir / "best_validation.pt"
    history = []
    began = perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        indices = torch.from_numpy(rng.integers(len(data["train"].actions), size=args.batch_size))
        batch = map_batch(lambda x: x[indices], data["train"])
        loss, _ = model.loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        model.update_target_encoder()
        if step == 1 or step % args.validate_every == 0 or step == args.steps:
            validation = average_loss(model, data["validation"], args.batch_size)
            history.append(dict(step=step, train_loss=float(loss.detach()), validation=validation,
                                seconds=perf_counter() - began))
            write_json(args.output_dir / "training.json", history)
            selection = validation["prior_nll"] + validation["tactical_embedding"] + 3 * validation["tactical_subgoal"]
            if selection < best:
                best = selection
                atomic_save(dict(config=asdict(config), state_dict=model.state_dict(), selected_step=step,
                                 validation=validation, selection_score=selection), best_path)
            print(f"Step {step}/{args.steps}. Training loss {float(loss.detach()):.4f}. "
                  f"Validation loss {validation['total']:.4f}.", flush=True)
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    checkpoint.update(seed=args.seed, steps=args.steps,
                      data_sha256=sha(data_directory / "data" / "manifest.json"),
                      model_source_sha256=sha(Path("world/sail_jepa.py")))
    atomic_save(checkpoint, path)
    best_path.unlink()
    write_json(args.output_dir / "test_metrics.json", dict(
        selected_step=checkpoint["selected_step"], test_loss=average_loss(model, data["test"], args.batch_size),
        **(test_metrics(model, data["test"], args.batch_size) if config.physics_weight else {}),
    ))
    print(f"Saved {path}. Validation selected step {checkpoint['selected_step']}.", flush=True)

    if args.ablate_physics:
        ablation = args.output_dir / "without_joint_physics"
        ablation.mkdir(exist_ok=True)
        ablation_args = argparse.Namespace(**vars(args))
        ablation_args.output_dir = ablation
        ablation_args.ablate_physics = False
        ablation_args.shared_data_dir = data_directory
        ablation_args.no_joint_physics = True
        train(ablation_args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--samples-per-route", type=int, default=256)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, help="Reuse a matching cache from another output directory.")
    parser.add_argument("--variance-weight", type=float, default=SailJEPAConfig().variance_weight)
    parser.add_argument("--min-std", type=float, default=SailJEPAConfig().min_std)
    parser.add_argument("--ablate-physics", action="store_true", help="Fit a second model with the physical loss set to zero.")
    args = parser.parse_args()
    if min(args.steps, args.samples_per_route, args.validate_every, args.threads) < 1 or args.batch_size < 2:
        parser.error("Use positive training settings and a batch size of at least two")
    train(args)


if __name__ == "__main__":
    main()
