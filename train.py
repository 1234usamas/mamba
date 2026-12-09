from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - environment-specific fallback
    plt = None
import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from mamba_crack.data import denormalize_image, make_loaders
from mamba_crack.losses import TopologyLoss
from mamba_crack.metrics import batch_metrics, crack_scale_name
from mamba_crack.model import MambaSegmenter, parameter_count


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_gallery(model, loader, device, path: Path, snake_scan: bool, mean: list[float], std: list[float]) -> None:
    if plt is None:
        return
    model.eval()
    batch = next(iter(loader))
    images, masks, _ = batch
    with torch.no_grad():
        predictions = model(images[:4].to(device), snake_scan=snake_scan).cpu()
    figure, axes = plt.subplots(len(predictions), 3, figsize=(9, 3 * len(predictions)))
    axes = np.atleast_2d(axes)
    for row, (image, mask, prediction) in enumerate(zip(images[:4], masks[:4], predictions)):
        display = denormalize_image(image.numpy(), mean, std).transpose(1, 2, 0)
        axes[row, 0].imshow(display)
        axes[row, 1].imshow(mask[0], cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(prediction[0] > 0.5, cmap="gray", vmin=0, vmax=1)
    for axis, title in zip(axes[0], ("Input", "Ground truth", "Prediction")):
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    train: bool,
    snake_scan: bool,
    grad_clip: float,
    scaler: torch.cuda.amp.GradScaler | None,
) -> dict[str, float]:
    model.train(train)
    metric_names = (
        "accuracy",
        "iou",
        "dice",
        "cldice",
        "f1",
        "precision",
        "recall",
        "crack_detection_accuracy",
        "betti_error",
    )
    totals = {"loss": 0.0, "seg": 0.0, "curvature": 0.0, "regularization": 0.0, **{name: 0.0 for name in metric_names}, "count": 0}
    scale_totals = {scale: {"iou": 0.0, "count": 0} for scale in ("small", "medium", "large")}
    use_amp = scaler is not None and scaler.is_enabled()
    for images, masks, _ in tqdm(loader, leave=False):
        images, masks = images.to(device), masks.to(device)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                predictions = model(images, snake_scan=snake_scan)
            loss = criterion(predictions.float(), masks, images)
            if train:
                assert scaler is not None
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
        batch_size = images.shape[0]
        totals["loss"] += loss.item() * batch_size
        for name, value in criterion.last_components.items():
            totals[name] += value * batch_size
        prediction_scores = predictions.detach().float().cpu().numpy()[:, 0]
        binary_masks = masks.detach().cpu().numpy()[:, 0] >= 0.5
        for prediction, target in zip(prediction_scores, binary_masks):
            image_metrics = batch_metrics(prediction, target)
            for name in metric_names:
                totals[name] += image_metrics[name]
            scale = crack_scale_name(image_metrics["crack_width"], image_metrics["foreground_pixels"])
            if scale is not None:
                scale_totals[scale]["iou"] += image_metrics["iou"]
                scale_totals[scale]["count"] += 1
        totals["count"] += batch_size
    count = max(totals["count"], 1)
    result = {name: totals[name] / count for name in ("loss", "seg", "curvature", "regularization", *metric_names)}
    for scale, bucket in scale_totals.items():
        result[f"{scale}_count"] = float(bucket["count"])
        if bucket["count"]:
            result[f"{scale}_iou"] = bucket["iou"] / bucket["count"]
    return result


def _format_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    widths = tuple(max(len(header), *(len(row[index]) for row in rows)) for index, header in enumerate(headers))
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    def format_row(row: tuple[str, ...]) -> str:
        return "| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |"

    lines = [border, format_row(headers), border]
    lines.extend(format_row(row) for row in rows)
    lines.append(border)
    return "\n".join(lines)


def print_epoch_results(epoch: int, train_stats: dict[str, float], val_stats: dict[str, float], snake_scan: bool, learning_rate: float) -> None:
    rows = [
        ("Loss", "loss", ".6f"),
        ("Accuracy", "accuracy", ".4f"),
        ("IoU", "iou", ".4f"),
        ("Dice", "dice", ".4f"),
        ("clDice", "cldice", ".4f"),
        ("Crack F1-score", "f1", ".4f"),
        ("Crack Precision", "precision", ".4f"),
        ("Crack Recall", "recall", ".4f"),
        ("Crack Det. Acc.", "crack_detection_accuracy", ".4f"),
        ("Betti Error", "betti_error", ".4f"),
    ]
    table_rows = [(metric, format(train_stats[key], fmt), format(val_stats[key], fmt)) for metric, key, fmt in rows]
    print(f"\nEpoch {epoch} | Snake scan: {'enabled' if snake_scan else 'disabled'} | lr {learning_rate:.2e}")
    print(
        "Loss parts (train) | "
        f"seg {train_stats['seg']:.4f} | curvature {train_stats['curvature']:.4f} | reg {train_stats['regularization']:.4f}"
    )
    print(_format_table(("Metric", "Train", "Validation"), table_rows))
    scale_rows = []
    for scale in ("small", "medium", "large"):
        count = int(val_stats.get(f"{scale}_count", 0))
        iou = "n/a" if count == 0 else format(val_stats[f"{scale}_iou"], ".4f")
        scale_rows.append((scale, str(count), iou))
    print("Validation IoU by crack width (small < 3 px, medium < 8 px, large >= 8 px)")
    print(_format_table(("Scale", "Images", "IoU"), scale_rows))


def _is_improved(value: float, best: float, lower_is_better: bool) -> bool:
    return value < best if lower_is_better else value > best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--no-dsconv", action="store_true")
    parser.add_argument("--no-cldice", action="store_true")
    parser.add_argument("--no-snake-scan", action="store_true")
    parser.add_argument("--no-light", action="store_true")
    parser.add_argument("--no-multiscale", action="store_true")
    parser.add_argument("--no-curvature", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--base-channels", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.image_size is not None:
        config["data"]["image_size"] = args.image_size
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.base_channels is not None:
        config["model"]["base_channels"] = args.base_channels
    if args.output_dir is not None:
        config["training"]["output_dir"] = str(args.output_dir)
    config["model"]["use_dsconv"] = config["model"]["use_dsconv"] and not args.no_dsconv
    config["model"]["use_cldice"] = config["model"]["use_cldice"] and not args.no_cldice
    config["model"]["snake_scan"] = config["model"]["snake_scan"] and not args.no_snake_scan
    config["model"]["use_multiscale"] = config["model"].get("use_multiscale", False) and not args.no_multiscale
    config.setdefault("light", {})["enabled"] = config.get("light", {}).get("enabled", False) and not args.no_light
    config.setdefault("loss", {})["enabled"] = config.get("loss", {}).get("enabled", False) and not args.no_curvature
    seed_everything(config["seed"])
    loaders, _, stats = make_loaders(config)
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (output_dir / "normalization.json").write_text(json.dumps({"mean": stats[0], "std": stats[1]}, indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MambaSegmenter(config).to(device)
    loss_config = config.get("loss", {})
    curvature_enabled = bool(loss_config.get("enabled", False))
    criterion = TopologyLoss(
        config["model"]["use_cldice"],
        lambda_curvature=float(loss_config.get("lambda_curvature", 0.35)) if curvature_enabled else 0.0,
        lambda_regularization=float(loss_config.get("lambda_regularization", 0.04)) if curvature_enabled else 0.0,
    )
    base_lr = float(config["training"]["learning_rate"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=config["training"]["weight_decay"])
    total_epochs = int(config["training"]["epochs"])
    warmup_epochs = int(config["training"].get("warmup_epochs", 0))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_epochs - warmup_epochs, 1),
    )
    use_amp = bool(config["training"].get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    grad_clip = float(config["training"].get("grad_clip", 1.0))
    monitor = config["training"].get("monitor", "cldice")
    lower_is_better = monitor in {"loss", "betti_error"}
    writer = SummaryWriter(output_dir / "tensorboard")
    results_path = output_dir / "epoch_results.csv"
    result_names = (
        "loss",
        "accuracy",
        "iou",
        "dice",
        "cldice",
        "f1",
        "precision",
        "recall",
        "crack_detection_accuracy",
        "betti_error",
        "seg",
        "curvature",
        "regularization",
    )
    scale_names = ("small_iou", "medium_iou", "large_iou", "small_count", "medium_count", "large_count")
    result_columns = [f"{split}_{name}" for split in ("train", "val") for name in result_names]
    result_columns += [f"val_{name}" for name in scale_names]
    results_path.write_text("epoch,lr," + ",".join(result_columns) + "\n", encoding="utf-8")
    best_metric = float("inf") if lower_is_better else -float("inf")
    stale_epochs = 0
    warmup = config["model"]["snake_scan_warmup_epochs"]
    print(
        f"parameters={parameter_count(model)} backend={model.mamba_core.backend} "
        f"device={device} multiscale={model.use_multiscale} amp={use_amp}"
    )
    for epoch in range(config["training"]["epochs"]):
        if epoch < warmup_epochs:
            warmup_lr = base_lr * (epoch + 1) / warmup_epochs
            for group in optimizer.param_groups:
                group["lr"] = warmup_lr
        snake_scan = config["model"]["snake_scan"] and epoch >= warmup
        train_stats = run_epoch(model, loaders["train"], criterion, optimizer, device, True, snake_scan, grad_clip, scaler)
        val_stats = run_epoch(model, loaders["val"], criterion, optimizer, device, False, snake_scan, grad_clip, None)
        if epoch >= warmup_epochs:
            scheduler.step()
        learning_rate = float(optimizer.param_groups[0]["lr"])
        epoch_metrics = {f"train/{key}": value for key, value in train_stats.items()}
        epoch_metrics.update({f"val/{key}": value for key, value in val_stats.items()})
        epoch_metrics["train/lr"] = learning_rate
        for name, value in epoch_metrics.items():
            writer.add_scalar(name, value, epoch)
        with results_path.open("a", encoding="utf-8") as results_file:
            row_values = [epoch + 1, learning_rate]
            row_values += [stats[name] for stats in (train_stats, val_stats) for name in result_names]
            row_values += [val_stats.get(name, "") for name in scale_names]
            results_file.write(",".join(map(str, row_values)) + "\n")
        writer.add_scalar("scan/snake_enabled", int(snake_scan), epoch)
        current = val_stats[monitor] if monitor in val_stats else val_stats["loss"]
        if _is_improved(current, best_metric, lower_is_better):
            best_metric = current
            stale_epochs = 0
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "config": config, "snake_scan": snake_scan, "monitor": monitor, "metric": current},
                output_dir / "best.pt",
            )
        else:
            stale_epochs += 1
        if (epoch + 1) % config["training"]["gallery_every"] == 0:
            save_gallery(model, loaders["val"], device, output_dir / f"val_epoch_{epoch + 1:03d}.png", snake_scan, stats[0], stats[1])
        print_epoch_results(epoch + 1, train_stats, val_stats, snake_scan, learning_rate)
        state = "saved" if stale_epochs == 0 else f"waiting {stale_epochs}/{config['training']['patience']}"
        print(f"Checkpoint | {monitor} {current:.4f} | best {best_metric:.4f} | {state}")
        if stale_epochs >= config["training"]["patience"]:
            break
    writer.add_text("model", f"parameters={parameter_count(model)} backend={model.mamba_core.backend}")
    writer.close()


if __name__ == "__main__":
    main()
