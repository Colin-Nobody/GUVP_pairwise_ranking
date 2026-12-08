"""Verify 5K labels and prepare a read-only subset of the original DINOv3 cache."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from extract_features import DEFAULT_CHECKPOINT, checkpoint_sha256 as sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/vit_vp_qwen3_5k_v8"
OLD = ROOT / "output/vit_vp_qwen3_10k_v8_20261116"
DISK = Path("/media/colin/白1")
CACHE = DISK / "GUVP_storage/vit_prefix_qwen3_10k_edge512_20261116"
BASELINE = ROOT / "output/vit_vp_10k_v8/finetune_last2/inner_selected_configs.csv"
N = 5000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=("qwen3", "gemma-e4b", "qwen25"), default="qwen3")
    args = parser.parse_args()
    directories = {
        "qwen3": OUT,
        "gemma-e4b": ROOT / "output/vit_vp_gemma_e4b_5k_v8",
        "qwen25": ROOT / "output/vit_vp_qwen25_5k_v8",
    }
    out = directories[args.teacher]
    out.mkdir(parents=True, exist_ok=True)
    sources = OUT / "sources"
    teacher_dir = sources / args.teacher
    snapshot = json.loads((sources / "source_snapshot.json").read_text())
    for item in snapshot["files"]:
        path = sources / item["path"].removeprefix("experiments/qwen-5k/")
        data = path.read_bytes()
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        assert digest == item["sha"], path

    score_path = teacher_dir / "perception_scores.csv"
    labels = pd.read_csv(score_path)
    assert len(labels) == N and labels.image_id.is_unique
    assert labels.dimension.eq("visual_pollution_v8").all()
    assert labels.image_id.str.fullmatch(r"[a-f0-9-]{36}\.jpg").all()
    for model in ("qwen25", "qwen3", "gemma-e4b"):
        scores = pd.read_csv(sources / model / "perception_scores.csv")
        assert len(scores) == N and set(scores.image_id) == set(labels.image_id)
    with gzip.open(teacher_dir / "pair_audit.csv.gz", "rt") as stream:
        pairs = pd.read_csv(stream, usecols=["image_a", "image_b"])
    assert len(pairs) == 32500
    assert set(pairs.image_a) | set(pairs.image_b) == set(labels.image_id)
    target = labels.visual_pollution_score_0_10
    mu = labels.trueskill_mu
    assert target.between(0, 10).all()
    assert np.max(np.abs(target - 10 * (1 - (mu - mu.min()) / (mu.max() - mu.min())))) < 2e-6

    assert DISK.is_mount()
    info = json.loads((CACHE / "provenance.json").read_text())
    assert sha(DEFAULT_CHECKPOINT) == info["source_checkpoint_sha256"]
    assert sha(OLD / "image_manifest.csv") == info["image_manifest_sha256"]
    assert sha(OLD / "image_integrity.csv") == info["image_integrity_sha256"]
    assert sha(CACHE / "edge512/index.csv") == info["index_sha256"]
    assert sha(CACHE / "metadata.json") == info["original_metadata_sha256"]
    assert info["frozen_blocks_zero_based"] == list(range(10)) and info["edge"] == 512
    assert info["generation_autocast"] == "bfloat16 CUDA" and info["stored_dtype"] == "float16"
    for name, digest in info["code_sha256"].items():
        assert sha(ROOT / "vit_vp" / name) == digest, name

    hpc_manifest = ROOT / "data/vlm_hpc_10k/manifest_10000.csv"
    hpc = pd.read_csv(hpc_manifest, usecols=["uuid", "image_filename", "city", "sha256"]).set_index("uuid", verify_integrity=True)
    old_manifest = pd.read_csv(OLD / "image_manifest.csv").set_index("image_id", verify_integrity=True)
    integrity = pd.read_csv(OLD / "image_integrity.csv").set_index("image_id", verify_integrity=True)
    index = pd.read_csv(CACHE / "edge512/index.csv").set_index("image_id", verify_integrity=True)
    assert index.index.equals(old_manifest.index)
    labels["image_id"] = labels.image_id.str.removesuffix(".jpg")
    labels = labels.set_index("image_id").loc[index.index.intersection(labels.image_id)]
    assert len(labels) == N
    ids = labels.index
    image_rows = hpc.loc[ids].copy()
    assert image_rows.city.equals(old_manifest.loc[ids, "city"])
    assert image_rows.sha256.equals(integrity.loc[ids, "sha256"])
    assert image_rows.sha256.is_unique
    paths = []
    old_mount = Path("/media/colin/白")
    for n, row in enumerate(image_rows.itertuples(), 1):
        path = DISK / Path(integrity.at[row.Index, "image_path"]).relative_to(old_mount)
        assert path.name == row.image_filename and sha(path) == row.sha256, path
        with Image.open(path) as image:
            image.load()
            assert image.size == (integrity.at[row.Index, "width"], integrity.at[row.Index, "height"])
        paths.append(str(path))
        if n % 1000 == 0:
            print(f"Verified images {n}/{N}", flush=True)
    image_rows["image_path"] = paths
    image_rows.to_csv(out / "image_integrity.csv", index_label="image_id")
    manifest = image_rows[["image_path", "city"]].copy()
    manifest["target_visual_pollution_score_0_10"] = labels.visual_pollution_score_0_10
    manifest.to_csv(out / "image_manifest.csv", index_label="image_id")

    edge = out / "prefix/edge512"
    edge.mkdir(parents=True, exist_ok=True)
    subset = index.loc[ids]
    for name in subset.file:
        source = CACHE / "edge512" / name
        target = edge / name
        assert source.is_file() and source.stat().st_size > 0, source
        if not target.is_symlink():
            target.symlink_to(source)
        assert target.resolve(strict=True) == source.resolve(strict=True), target
    assert {p.name for p in edge.glob("*.npz")} == set(subset.file)
    subset.to_csv(edge / "index.csv", index_label="image_id")
    if args.teacher != "qwen3":
        local_sources = out / "sources"
        local_sources.mkdir(exist_ok=True)
        for name in ("perception_scores.csv", "ranking_summary.json", "manifest.json",
                     "pair_audit.csv.gz", "vlm_pairwise_votes.csv.gz", "timing.json"):
            (local_sources / name).write_bytes((teacher_dir / name if name != "manifest.json" or args.teacher == "gemma-e4b"
                                                  else sources / name).read_bytes())
        (local_sources / "source_snapshot.json").write_bytes((sources / "source_snapshot.json").read_bytes())
    teacher = ("Qwen3-VL-8B-Instruct" if args.teacher == "qwen3"
               else json.loads((teacher_dir / "timing.json").read_text())["model"])
    provenance = {
        "teacher": teacher, "prompt": "V8", "aggregation": "TrueSkill",
        "archive_commit": snapshot["commit"],
        "scores_sha256": sha(score_path), "image_count": N,
        "image_manifest_sha256": sha(out / "image_manifest.csv"),
        "image_integrity_sha256": sha(out / "image_integrity.csv"),
        "hpc_10k_manifest_sha256": sha(hpc_manifest), "images_decoded_and_hash_verified": N,
        "image_identity_basis": "Exact UUID match to HPC 10K manifest and verification of original bytes against its SHA-256. The 5K archive records filenames and pairs.",
        "city_counts": image_rows.city.value_counts().sort_index().to_dict(),
        "source_checkpoint_sha256": sha(DEFAULT_CHECKPOINT),
        "cache": {"source": str(CACHE), "provenance_sha256": sha(CACHE / "provenance.json"),
                  "subset_index_sha256": sha(edge / "index.csv")},
        "baseline_selection_sha256": sha(BASELINE),
    }
    if args.teacher in ("qwen3", "qwen25"):
        provenance["qwen_commit"] = snapshot["qwen_commit"]
    (out / "label_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
