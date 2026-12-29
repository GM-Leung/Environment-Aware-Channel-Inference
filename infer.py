import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from flow import ARCHITECTURE, MiniUnet, integrate
from fusion import VE_MultimodalityMMW
from mmw_dataset import (
    MMVTjunctionDataset,
    check_normalization,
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
        description="No-pilot Flow Matching inference on MMW sunny Town03 Tjunction V2I data."
    )
    parser.add_argument("--checkpoint_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--use_best", type=parse_bool, default=True)
    parser.add_argument("--data_root", type=Path, help="Relocated MMW dataset root.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--sample_start", type=int, default=0)
    parser.add_argument("--sample_num", type=int, default=0, help="0 evaluates the full split.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--solver", choices=["ab2", "euler"], default="ab2")
    parser.add_argument("--n_steps", type=int, default=7, help="Number of uniform integration steps.")
    parser.add_argument("--save", type=str, default="")
    return parser


def aggregate_nmse_db(pred, target):
    numerator = torch.sum((pred - target) ** 2)
    denominator = torch.sum(target ** 2).clamp_min(1e-12)
    return 10 * torch.log10(numerator / denominator)


def to_complex(channel):
    return torch.complex(channel[:, 0], channel[:, 1])


def move_batch_to_device(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


@torch.no_grad()
def run_inference(loader, ve_model, flow_model, args, device):
    ve_model.eval()
    flow_model.eval()

    predictions = []
    priors = []
    truths = []
    frames = []
    cav_indices = []
    dataset_indices = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        truth = batch["channel"]

        prior, _ = ve_model.encode_batch(batch)
        x_t = integrate(flow_model, prior, args.n_steps, args.solver)

        predictions.append(x_t.detach().cpu())
        priors.append(prior.detach().cpu())
        truths.append(truth.detach().cpu())
        frames.append(batch["frame"].detach().cpu())
        cav_indices.append(batch["cav_index"].detach().cpu())
        dataset_indices.append(batch["index"].detach().cpu())

    return {
        "prediction": torch.cat(predictions, dim=0),
        "prior": torch.cat(priors, dim=0),
        "truth": torch.cat(truths, dim=0),
        "frames": torch.cat(frames, dim=0),
        "cav_indices": torch.cat(cav_indices, dim=0),
        "dataset_indices": torch.cat(dataset_indices, dim=0),
    }


def spatial_csi(stacked, domain):
    channel = to_complex(stacked)
    if domain == "angular":
        # Invert F_r^H H F_t with the loader's unitary positive-exponent DFT.
        channel = torch.fft.ifft(channel, dim=-2, norm="ortho")
        channel = torch.fft.fft(channel, dim=-1, norm="ortho")
    return channel


def save_outputs(path, outputs, metadata, domain):
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {
        "H_pred_spatial": spatial_csi(outputs["prediction"], domain).numpy(),
        "H_true_spatial": spatial_csi(outputs["truth"], domain).numpy(),
        "csi_pred": outputs["prediction"].numpy(),
        "csi_true": outputs["truth"].numpy(),
        "prior_init": outputs["prior"].numpy(),
        "frames": outputs["frames"].numpy(),
        "cav_indices": outputs["cav_indices"].numpy(),
        "dataset_indices": outputs["dataset_indices"].numpy(),
    }

    if path.suffix == ".mat":
        try:
            import scipy.io as scio
        except ImportError as exc:
            raise ImportError("scipy is required for .mat output. Use a .npz save path instead.") from exc
        scio.savemat(path, arrays)
    else:
        np.savez_compressed(path, **arrays)

    write_json(path.with_suffix(path.suffix + ".metadata.json"), {"samples": metadata})
    print(f"Saved inference outputs to {path}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    checkpoint_dir = script_dir / args.checkpoint_dir
    with (checkpoint_dir / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError("Incompatible checkpoint. Retrain with the two-layer GPS encoder and updated DFT convention.")
    if "frames" not in config.get("split", {}):
        raise ValueError("This version requires a checkpoint trained with the 8:1:1 split.")
    saved = config["args"]
    if args.n_steps < 1 or min(args.sample_start, args.sample_num) < 0:
        raise ValueError("Use positive n_steps and nonnegative sample_start and sample_num.")
    cfg = config["dataset"]
    check_normalization(cfg, cfg["normalize_channel"])
    dataset = MMVTjunctionDataset(
        root=args.data_root or cfg["root"], max_samples=saved["max_samples"], random_lidar=False,
        **{key: cfg[key] for key in (
            "weather", "town", "sensor_scenario", "channel_scenario", "channel_config",
            "cavs", "sensor_actor", "camera", "image_size", "num_points", "point_scale",
            "channel_domain", "csi_method", "normalize_channel",
        )},
    )
    _, indices = prepare_split(dataset, config["split"])
    split_indices = indices[args.split]
    selected_indices = split_indices[args.sample_start :]
    if args.sample_num > 0:
        selected_indices = selected_indices[: args.sample_num]
    if not selected_indices:
        raise ValueError("Requested inference sample range is empty.")

    selected = Subset(dataset, selected_indices)
    loader = DataLoader(
        selected,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ve_model = VE_MultimodalityMMW(dataset.channel_shape, dataset.image_size).to(device)
    flow_model = MiniUnet(base_channels=saved["base_channels"]).to(device)

    suffix = "_best" if args.use_best else ""
    ve_path = checkpoint_dir / f"ve_multimodality_mmw{suffix}.pth"
    flow_path = checkpoint_dir / f"flow_matching_mmw{suffix}.pth"
    if not ve_path.exists() or not flow_path.exists():
        raise FileNotFoundError(f"Missing checkpoint files: {ve_path} / {flow_path}")

    ve_model.load_state_dict(torch.load(ve_path, map_location=device))
    flow_model.load_state_dict(torch.load(flow_path, map_location=device))

    print(f"Using device: {device}")
    print(f"Evaluating {len(selected_indices)} {args.split} links with {args.n_steps} {args.solver.upper()} steps.")
    outputs = run_inference(loader, ve_model, flow_model, args, device)
    pred, truth = to_complex(outputs["prediction"]), to_complex(outputs["truth"])
    energy = truth.abs().square().sum((1, 2)).clamp_min(1e-12)
    ratio = (pred - truth).abs().square().sum((1, 2)) / energy
    similarity = torch.linalg.matrix_norm(truth.conj().transpose(1, 2) @ pred)
    similarity /= (torch.linalg.matrix_norm(truth) * torch.linalg.matrix_norm(pred)).clamp_min(1e-12)
    print(f"NMSE (linear mean in dB): {10 * torch.log10(ratio.mean()).item():.4f} dB")
    print(f"Matrix cosine similarity: {similarity.mean().item():.6f}")
    for key in ("prior", "prediction"):
        nmse = aggregate_nmse_db(outputs[key], outputs["truth"])
        print(f"{key} aggregate NMSE: {nmse.item():.4f} dB")

    if args.save:
        metadata = dataset.metadata_for_indices(selected_indices)
        save_path = Path(args.save)
        if not save_path.is_absolute():
            save_path = checkpoint_dir / save_path
        save_outputs(save_path, outputs, metadata, dataset.channel_domain)


if __name__ == "__main__":
    main()
