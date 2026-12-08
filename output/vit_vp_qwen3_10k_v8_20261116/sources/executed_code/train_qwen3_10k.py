#!/usr/bin/env python3
"""Fit Qwen3 labels using the frozen Qwen2.5 10k deployment baseline, on CUDA."""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import train_finetune as tf
from predict_finetuned import load_seed_model, predict_one
from safetensors.torch import save_file
from torch import nn

from extract_features import DEFAULT_CHECKPOINT, checkpoint_sha256, make_model, require_cuda
from train_finetune import (
    ACCUMULATION, SEEDS, load_prefix_cache, original_last_blocks,
    reset_last_blocks, schedule, set_finetune_parameters, train_epoch,
)

ROOT = Path(__file__).resolve().parents[1]


class RegressionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Dropout(0.5), nn.Linear(128, 1))

    def forward(self, x):
        return self.network(x).squeeze(-1)


def save_atomic(payload: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=path.name + ".", suffix=".tmp", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        save_file({key: value.detach().cpu().contiguous() for key, value in payload.items()}, str(temp))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fit_seed(model, base_blocks, cache, ids, targets, edge, learning_rate, seed, epochs, device):
    reset_last_blocks(model, base_blocks)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    head = RegressionHead().to(device)
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if p.requires_grad], "lr": learning_rate},
         {"params": list(head.parameters()), "lr": learning_rate * 10}], weight_decay=0.01)
    steps = int(np.ceil(len(ids) / ACCUMULATION))
    lr_scheduler = schedule(optimizer, steps, epochs)
    target_mean = float(np.mean([targets[image_id] for image_id in ids]))
    target_std = float(np.std([targets[image_id] for image_id in ids])) or 1.0
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        loss = logged_train_epoch(model, head, optimizer, lr_scheduler, cache, ids, targets, edge,
                    target_mean, target_std, device, rng)
        torch.cuda.synchronize()
        row = {"seed": seed, "epoch": epoch, "epochs": epochs, "n": len(ids),
               "train_online_mse_standardized": loss,
               "elapsed_seconds": time.perf_counter() - started,
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
               "backbone_lr_end": optimizer.param_groups[0]["lr"]}
        print(json.dumps(row), flush=True)
        if EPOCH_LOG is not None:
            with EPOCH_LOG.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
    assert any(not torch.equal(v, model.state_dict()[k].detach().cpu()) for k, v in base_blocks.items()), "Backbone did not update"
    payload = {
        **{f"encoder.{name}": value.detach().cpu() for name, value in model.state_dict().items()
           if name.startswith("model.layer.10.") or name.startswith("model.layer.11.")},
        **{f"head.{name}": value.detach().cpu() for name, value in head.state_dict().items()},
    }
    reference = predict_one(REFERENCE_IMAGE, [(model.eval(), head.eval(),
        {"target_mean": target_mean, "target_std": target_std})], device, {"feature_cache_edge": edge})
    return payload, target_mean, target_std, reference


EPOCH_LOG = None
REFERENCE_IMAGE = None

def logged_train_epoch(model, head, optimizer, scheduler, cache, image_ids, target_by_id, edge, y_mean, y_std, device, rng):
    model.train(); head.train()
    batches = tf.image_batches(list(image_ids), cache, edge, rng)
    optimizer.zero_grad(set_to_none=True)
    accumulated = 0
    total_loss, total_n = 0.0, 0
    for image_ids_batch in batches:
        embedding = tf.batched_embeddings(model, [cache[(edge, image_id)] for image_id in image_ids_batch], device)
        target = torch.tensor([(target_by_id[i] - y_mean) / y_std for i in image_ids_batch], dtype=torch.float32, device=device)
        loss_sum = torch.nn.functional.mse_loss(head(embedding), target, reduction="sum")
        assert torch.isfinite(loss_sum), "Nonfinite training loss"
        total_loss += float(loss_sum.detach())
        total_n += len(image_ids_batch)
        loss_sum.backward()
        accumulated += len(image_ids_batch)
        if accumulated >= ACCUMULATION:
            for parameter in list(model.parameters()) + list(head.parameters()):
                if parameter.grad is not None:
                    parameter.grad.div_(accumulated)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); accumulated = 0
    if accumulated:
        for parameter in list(model.parameters()) + list(head.parameters()):
            if parameter.grad is not None:
                parameter.grad.div_(accumulated)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)

    return total_loss / total_n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=ROOT / "output/vit_vp_qwen3_10k_v8_20261116")
    parser.add_argument("--training-dir", type=Path, default=ROOT / "output/vit_vp_10k_v8/finetune_last2")
    parser.add_argument("--prefix-dir", type=Path, default=ROOT / "output/vit_vp_qwen3_10k_v8_20261116/prefix")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/vit_vp_qwen3_10k_v8_20261116/deployment/finetuned_last2_qwen3_v8")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = require_cuda(torch.device(args.device))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("V8 deployment fitting requires CUDA; CPU training is disabled")

    selected_path = args.training_dir / "inner_selected_configs.csv"
    selected = pd.read_csv(selected_path)
    if len(selected) != 15:
        raise ValueError(f"Expected 15 complete outer-fold selections in {selected_path}")
    edge_counts = selected.selected_edge.astype(int).value_counts()
    lr_counts = selected.backbone_lr.astype(float).value_counts()
    edge = int(sorted(edge_counts[edge_counts == edge_counts.max()].index)[0])
    learning_rate = float(sorted(lr_counts[lr_counts == lr_counts.max()].index)[0])
    epochs = max(1, int(statistics.median(selected.refit_epochs.astype(int).tolist())))

    manifest = pd.read_csv(args.audit_dir / "image_manifest.csv", dtype={"image_id": str})
    if len(manifest) != 10000 or manifest.image_id.nunique() != 10000:
        raise ValueError("Expected 10,000 unique V8 training images")
    provenance = json.loads((args.audit_dir / "label_provenance.json").read_text())
    assert provenance["teacher"] == "Qwen3-VL-8B-Instruct NF4"
    assert checkpoint_sha256(args.audit_dir / "image_manifest.csv") == provenance["image_manifest_sha256"]
    assert np.isfinite(manifest.target_visual_pollution_score_0_10).all()
    assert checkpoint_sha256(Path(provenance["scores"])) == provenance["scores_sha256"]
    source_labels = pd.read_csv(provenance["scores"])
    source_labels["image_id"] = source_labels.image_id.str.removesuffix(".jpg")
    joined = manifest.merge(source_labels[["image_id", "visual_pollution_score_0_10"]],
                            on="image_id", validate="one_to_one")
    assert len(joined) == 10000
    assert np.array_equal(joined.target_visual_pollution_score_0_10, joined.visual_pollution_score_0_10)
    cache_meta = json.loads((args.prefix_dir / "provenance.json").read_text())
    assert cache_meta["source_checkpoint_sha256"] == checkpoint_sha256(args.checkpoint)
    assert cache_meta["image_manifest_sha256"] == provenance["image_manifest_sha256"]
    assert cache_meta["image_integrity_sha256"] == provenance["image_integrity_sha256"]
    assert cache_meta["frozen_blocks_zero_based"] == list(range(10)) and cache_meta["edge"] == edge
    assert checkpoint_sha256(args.prefix_dir / "edge512/index.csv") == cache_meta["index_sha256"]

    global REFERENCE_IMAGE
    REFERENCE_IMAGE = Path(manifest.image_path.iloc[0])
    ids = manifest.image_id.astype(str).tolist()
    targets = dict(zip(ids, manifest.target_visual_pollution_score_0_10.astype(float)))
    cache_meta = json.loads((args.prefix_dir / "provenance.json").read_text())
    assert cache_meta["source_checkpoint_sha256"] == checkpoint_sha256(args.checkpoint) == provenance["source_checkpoint_sha256"]
    assert cache_meta["image_manifest_sha256"] == checkpoint_sha256(args.audit_dir / "image_manifest.csv")
    assert cache_meta["index_sha256"] == checkpoint_sha256(args.prefix_dir / f"edge{edge}/index.csv")
    assert cache_meta["frozen_blocks_zero_based"] == list(range(10)) and cache_meta["edge"] == edge
    for name, digest in cache_meta["code_sha256"].items():
        assert checkpoint_sha256(ROOT / "vit_vp" / name) == digest
    cache = load_prefix_cache(args.prefix_dir, (edge,), torch.device("cpu"))
    for hidden, cos, sin, geometry in cache.values():
        assert hidden.dtype == cos.dtype == sin.dtype == np.float16
        assert hidden.shape[0] == cos.shape[0] + 5 and cos.shape == sin.shape
        assert np.isfinite(hidden).all() and np.isfinite(cos).all() and np.isfinite(sin).all()
    cached_ids = {image_id for current_edge, image_id in cache if current_edge == edge}
    if cached_ids != set(ids):
        raise ValueError("Prefix cache IDs do not match the V8 image manifest")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "model.json"
    config = {"label_version": "Qwen3-VL-8B NF4 V8 TrueSkill 10,000-image labels",
              "training_images": 10000, "training_cities": sorted(manifest.city.astype(str).unique()),
              "initialization": "original pretrained DINOv3 checkpoint for each seed; no V6/V9 fine-tuned weights",
              "source_checkpoint_sha256": checkpoint_sha256(args.checkpoint),
              "edge": edge, "backbone_learning_rate": learning_rate,
              "head_learning_rate": learning_rate * 10, "weight_decay": 0.01,
              "dropout": 0.5, "epochs": epochs, "seeds": list(SEEDS),
              "selection_rule": "Fixed Qwen2.5 10k baseline, not selected on Qwen3; no new Qwen3 OOF",
              "manifest_sha256": checkpoint_sha256(args.audit_dir / "image_manifest.csv"),
              "label_provenance_sha256": checkpoint_sha256(args.audit_dir / "label_provenance.json"),
              "micro_batch": tf.MICRO_BATCH, "accumulation_target": tf.ACCUMULATION,
              "scheduler": "5 epoch linear warmup, cosine decay; same existing code",
              "baseline_selection_sha256": checkpoint_sha256(selected_path),
              "training_blocks_zero_based": [10, 11],
              "cache_metadata_sha256": checkpoint_sha256(args.prefix_dir / "provenance.json")}
    config_path = args.output_dir / "fit_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Existing deployment fit configuration differs")
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if model_path.exists():
        print(f"Deployment ensemble already complete: {args.output_dir}", flush=True)
        return

    partial_path = args.output_dir / "seed_artifacts_partial.json"
    artifacts = json.loads(partial_path.read_text(encoding="utf-8")) if partial_path.exists() else []
    by_seed = {int(row["seed"]): row for row in artifacts}
    model = make_model(args.checkpoint, device)
    set_finetune_parameters(model)
    base_blocks = original_last_blocks(model)
    assert all(p.device.type == "cuda" for p in model.parameters())
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all(n.startswith(("model.layer.10.", "model.layer.11.")) for n in names)
    (args.output_dir / "trainable_parameters.json").write_text(json.dumps({
        "names": names, "backbone_trainable_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "head_trainable_count": sum(p.numel() for p in RegressionHead().parameters())}, indent=2))
    # GPU backward and real-image save/reload before any full-data fitting.
    pilot_ids = ids[:16]
    pilot, mean, std, reference = fit_seed(model, base_blocks, cache, pilot_ids, targets, edge, learning_rate, 42, 1, device)
    pilot_path = args.output_dir / "pilot.safetensors"
    save_atomic(pilot, pilot_path)
    del pilot
    a = load_seed_model(args.checkpoint, pilot_path, device)
    seed_meta = {"target_mean": mean, "target_std": std}
    meta = {"feature_cache_edge": edge}
    image = Path(manifest.image_path.iloc[0])
    first = predict_one(image, [(*a, seed_meta)], device, meta)
    del a
    b = load_seed_model(args.checkpoint, pilot_path, device)
    second = predict_one(image, [(*b, seed_meta)], device, meta)
    del b
    assert np.isfinite([first, second]).all() and abs(first-second) < 1e-6 and abs(first-reference) < 1e-6
    (args.output_dir / "pilot.json").write_text(json.dumps({"n": 16, "cuda_forward_backward": True,
        "before_save_and_two_reloads": [reference, first, second], "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}, indent=2))
    global EPOCH_LOG
    EPOCH_LOG = args.output_dir / "epoch_metrics.jsonl"
    for seed in SEEDS:
        if seed in by_seed:
            row = by_seed[seed]
            weight_path = args.output_dir / row["weights"]
            if not weight_path.is_file() or checkpoint_sha256(weight_path) != row["sha256"]:
                raise ValueError(f"Partial deployment seed missing/hash mismatch: {weight_path}")
            print(f"resume: deployment seed={seed} complete", flush=True)
            continue
        payload, target_mean, target_std, reference = fit_seed(model, base_blocks, cache, ids, targets,
                                                    edge, learning_rate, seed, epochs, device)
        weight_path = args.output_dir / f"seed_{seed}.safetensors"
        save_atomic(payload, weight_path)
        row = {"seed": seed, "weights": weight_path.name, "sha256": checkpoint_sha256(weight_path),
               "bytes": weight_path.stat().st_size, "target_mean": target_mean, "target_std": target_std}
        encoder, head = load_seed_model(args.checkpoint, weight_path, device)
        reloaded = predict_one(REFERENCE_IMAGE, [(encoder, head, row)], device, {"feature_cache_edge": edge})
        assert np.isfinite([reference, reloaded]).all() and abs(reference-reloaded) < 1e-6
        row["reload_smoke"] = {"before_save": reference, "after_reload": reloaded,
                               "image": str(REFERENCE_IMAGE), "absolute_difference": abs(reference-reloaded)}
        del encoder, head
        artifacts.append(row)
        by_seed[seed] = row
        partial_path.write_text(json.dumps(artifacts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        del payload
        torch.cuda.empty_cache()

    if set(by_seed) != set(SEEDS):
        raise ValueError("Expected one completed model for each of the three fixed seeds")
    artifacts = [by_seed[seed] for seed in SEEDS]
    provenance = json.loads((args.audit_dir / "label_provenance.json").read_text(encoding="utf-8"))
    metadata = {
        "model": "DINOv3 ViT-B/16 LVD-1689M; final two transformer blocks fine-tuned; patch-mean MLP head",
        "label": "Qwen3-VL-8B NF4 V8 TrueSkill visual_pollution_score_0_10; higher means more pollution; not human ground truth",
        "training_images": 10000, "source_checkpoint": str(args.checkpoint.resolve()),
        "source_checkpoint_sha256": checkpoint_sha256(args.checkpoint), "feature_cache_edge": edge,
        "preprocessing": "EXIF transpose, RGB, aspect-preserving resize to selected long edge; dimensions rounded to nearest multiple of 16; Pillow bicubic; ImageNet mean/std",
        "pooling": "mean of final normalized image patch tokens excluding CLS and four register tokens",
        "optimizer": "AdamW", "backbone_learning_rate": learning_rate,
        "head_learning_rate": learning_rate * 10, "weight_decay": 0.01, "dropout": 0.5,
        "epochs": epochs, "epoch_selection_rule": config["selection_rule"],
        "seed_ensemble": list(SEEDS), "prediction_rule": "arithmetic mean of the three seed-model predictions",
        "device": str(device), "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "label_provenance": provenance, "artifacts": artifacts,
        "generalization_metrics": "No new Qwen3 OOF validation. Qwen2.5 baseline borrowed without tuning; all-data training fit is not generalization. Global pairwise label construction crosses city folds.",
    }
    model_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Deployment ensemble complete: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

