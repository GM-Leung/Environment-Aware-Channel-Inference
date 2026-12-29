import argparse
from copy import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from flow import ARCHITECTURE, MiniUnet, integrate
from fusion import VE_MultimodalityMMW
from mmw_dataset import (
    DEFAULT_CAVS,
    DEFAULT_CHANNEL_CONFIG,
    DEFAULT_CHANNEL_SCENARIO,
    DEFAULT_ROOT,
    DEFAULT_SENSOR_SCENARIO,
    MMVTjunctionDataset,
    parse_csv_names,
    prepare_split,
    write_json,
)


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {"1", "true", "yes", "y"}:
        return True
    if value.lower() in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Jointly train the sensing encoder and velocity field on MMW sunny Town03 Tjunction V2I data."
    )
    parser.add_argument("--data_root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--weather", type=str, default="sunny")
    parser.add_argument("--town", type=str, default="Town03")
    parser.add_argument("--sensor_scenario", type=str, default=DEFAULT_SENSOR_SCENARIO)
    parser.add_argument("--channel_scenario", type=str, default=DEFAULT_CHANNEL_SCENARIO)
    parser.add_argument("--channel_config", type=str, default=DEFAULT_CHANNEL_CONFIG)
    parser.add_argument("--cavs", type=str, default=",".join(DEFAULT_CAVS))
    parser.add_argument(
        "--sensor_actor",
        type=str,
        default="rsu_1",
        help=(
            "Use RSU camera/LiDAR and target vehicle XY by default. "
            "Use 'same' for vehicle sensors or 'both' for roadside and vehicle views."
        ),
    )
    parser.add_argument("--camera", type=str, default="camera0")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--point_scale", type=float, default=50.0)
    parser.add_argument("--channel_domain", choices=["angular", "spatial"], default="angular")
    parser.add_argument("--csi_method", choices=["sum_paths", "steering"], default="sum_paths")
    parser.add_argument("--normalize_channel", type=parse_bool, default=True,
                        help="Normalize each nonzero CSI matrix to unit mean power per complex entry.")
    parser.add_argument("--max_samples", type=int, default=0)

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--kl_weight", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=50,
        help="Stop after this many epochs without validation NMSE improvement. 0 disables early stopping.",
    )
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    return parser


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def cfm_loss(velocity, target):
    """Eq. (16): squared Frobenius error per sample, averaged over the batch."""
    return (velocity - target).square().flatten(1).sum(dim=1).mean()


def kl_loss(mu, logvar):
    """Eq. (18) uses twice the conventional Gaussian KL divergence."""
    terms = mu.square() + torch.expm1(logvar) - logvar
    return terms.flatten(1).sum(dim=1).mean()


def alignment_loss(channel, prior, logit_scale, mu, logvar, kl_weight):
    channel_flat = F.normalize(channel.flatten(1), dim=-1)
    prior_flat = F.normalize(prior.flatten(1), dim=-1)
    logits = logit_scale * prior_flat @ channel_flat.t()
    targets = torch.arange(channel.shape[0], device=channel.device)
    contrastive_loss = F.cross_entropy(logits, targets)
    return contrastive_loss + kl_weight * kl_loss(mu, logvar)


def move_batch_to_device(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def train_one_epoch(loader, encoder, flow, optimizer, kl_weight, device):
    encoder.train()
    flow.train()
    totals = {"loss": 0.0, "flow_loss": 0.0, "alignment_loss": 0.0}
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        x_1 = batch["channel"]
        mu, logvar = encoder.encode_batch(batch)
        x_0 = encoder.reparameterize(mu, logvar)
        t = torch.rand(x_1.size(0), device=device)
        t_view = t[:, None, None, None]
        x_t = t_view * x_1 + (1.0 - t_view) * x_0
        flow_loss = cfm_loss(flow(x_t, t), x_1 - x_0)
        logit_scale = encoder.logit_scale.exp().clamp(max=100)
        alignment = alignment_loss(x_1, x_0, logit_scale, mu, logvar, kl_weight)
        loss = flow_loss + alignment
        loss.backward()
        optimizer.step()

        count = x_1.size(0)
        totals["loss"] += loss.item() * count
        totals["flow_loss"] += flow_loss.item() * count
        totals["alignment_loss"] += alignment.item() * count
    return {key: value / len(loader.dataset) for key, value in totals.items()}


@torch.no_grad()
def validation_nmse(loader, encoder, flow, device):
    """Mean of per-link linear NMSEs using the same deterministic prior as inference."""
    encoder.eval()
    flow.eval()
    total = 0.0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        mu, _ = encoder.encode_batch(batch)
        pred = integrate(flow, mu)
        target = batch["channel"]
        error = (pred - target).square().flatten(1).sum(1)
        energy = target.square().flatten(1).sum(1).clamp_min(1e-12)
        total += (error / energy).sum().item()
    return total / len(loader.dataset)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.epochs < 1 or args.early_stop_patience < 0:
        raise ValueError("epochs must be positive and early_stop_patience nonnegative.")
    set_seed(args.seed)

    script_dir = Path(__file__).resolve().parent
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = script_dir / output_dir
    if (output_dir / "config.json").exists():
        raise FileExistsError("Choose a fresh --output_dir to avoid mixing runs.")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = MMVTjunctionDataset(
        root=args.data_root,
        weather=args.weather,
        town=args.town,
        sensor_scenario=args.sensor_scenario,
        channel_scenario=args.channel_scenario,
        channel_config=args.channel_config,
        cavs=parse_csv_names(args.cavs),
        sensor_actor=args.sensor_actor,
        camera=args.camera,
        image_size=args.image_size,
        num_points=args.num_points,
        point_scale=args.point_scale,
        channel_domain=args.channel_domain,
        csi_method=args.csi_method,
        normalize_channel=args.normalize_channel,
        max_samples=args.max_samples,
        random_lidar=True,
    )
    manifest, indices = prepare_split(dataset)
    train_set = torch.utils.data.Subset(dataset, indices["train"])
    val_dataset = copy(dataset)
    val_dataset.random_lidar = False
    val_loader = DataLoader(
        torch.utils.data.Subset(val_dataset, indices["val"]),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ve_model = VE_MultimodalityMMW(dataset.channel_shape, args.image_size).to(device)
    flow_model = MiniUnet(base_channels=args.base_channels).to(device)

    optimizer = optim.Adam(
        [{"params": ve_model.parameters()}, {"params": flow_model.parameters()}],
        lr=args.lr, weight_decay=args.weight_decay,
    )

    config_payload = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "dataset": dataset.config_dict(),
        "train_count": len(train_set),
        "architecture": ARCHITECTURE,
        "split": manifest,
        "test_count": len(indices["test"]),
        "val_count": len(indices["val"]),
        "selection_metric": "mean_validation_nmse_linear",
        "device": str(device),
    }
    write_json(output_dir / "config.json", config_payload)

    print(f"Using device: {device}", flush=True)
    print(f"Dataset samples: {len(dataset)} | train: {len(train_set)}", flush=True)
    print(f"Validation: {len(val_loader.dataset)} | test: {len(indices['test'])}", flush=True)
    models = {"ve_multimodality_mmw": ve_model, "flow_matching_mmw": flow_model}

    best = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        metrics = train_one_epoch(train_loader, ve_model, flow_model, optimizer, args.kl_weight, device)
        score = validation_nmse(val_loader, ve_model, flow_model, device)
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite validation NMSE. Check data and learning rate.")
        print(f"Epoch {epoch} | train loss {metrics['loss']:.6f} | val NMSE {score:.8f}", flush=True)
        for name, model in models.items():
            torch.save(model.state_dict(), output_dir / f"{name}.pth")
        if score < best:
            best, best_epoch = score, epoch
            for name, model in models.items():
                torch.save(model.state_dict(), output_dir / f"{name}_best.pth")
        write_json(output_dir / "progress.json", {
            "epoch": epoch, "train": metrics, "val_nmse": score,
            "best_epoch": best_epoch, "best_val_nmse": best,
        })
        if args.early_stop_patience and epoch - best_epoch >= args.early_stop_patience:
            print(f"Early stopping after {args.early_stop_patience} epochs without improvement.")
            break
    print(f"Best validation NMSE {best:.8f} at epoch {best_epoch}.")


if __name__ == "__main__":
    main()
