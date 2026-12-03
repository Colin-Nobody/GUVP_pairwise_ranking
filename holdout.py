"""Prepare and evaluate a held-out 20-city Qwen3 VLM-to-ViT comparison."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import unicodedata
from urllib.request import urlopen
import shutil
from collections import Counter, defaultdict, deque

ROOT = Path.cwd()
OUT = ROOT / "output/qwen3_vit_unseen_20city_5k"
MODEL = ROOT / "output/vit_vp_qwen3_5k_v8/deployment/finetuned_last2_v8"
CHECKPOINT = ROOT / "models/checkpoints/dinov3_vitb.safetensors"
LABEL = "visual_pollution_score_0_10"
EXPECTED_TRAINING_SCORE_SHA = "0781b4fec69ef98fef364f2f80bf9ffc34690b0e202c276b1788e13a7bf4d643"
VIT_REF = "bf41bcdaad6abb0932e8f15992463d6d75fe2817"
ARCHIVE = ROOT / "oecd_europe_50city_10000"
CITIES = 20
PER_CITY = 250
SEED = 20261203

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def write(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def stem(value):
    return Path(value).stem.casefold()

def city_key(value):
    return "".join(c for c in unicodedata.normalize("NFKD", value).casefold() if c.isalnum())

def manifest_rows(path):
    records = read(path)
    groups = Counter(row["city"].strip() for row in records)
    if len(groups) != 135 or set(groups.values()) != {1000} or "" in groups:
        raise ValueError("Expected exact 135-city source cohort: {} cities, {} rows at {}".format(len(groups), len(records), path))
    return records

def locate_manifest():
    return ARCHIVE / "images_manifest_expanded_1000.csv"

def install_deployment():
    relative = MODEL.relative_to(ROOT).as_posix()
    metadata_payload = subprocess.check_output(["git", "show", VIT_REF + ":" + relative + "/model.json"])
    metadata = json.loads(metadata_payload.decode())
    MODEL.mkdir(parents=True, exist_ok=True)
    meta = MODEL / "model.json"
    if meta.exists() and meta.read_bytes() != metadata_payload:
        raise ValueError("Existing deployment metadata differs from the pinned Qwen3 ensemble")
    if not meta.exists():
        tmp = meta.with_suffix(".download")
        tmp.write_bytes(metadata_payload)
        tmp.replace(meta)
    for artifact in metadata["artifacts"]:
        target = MODEL / artifact["weights"]
        if target.exists():
            if digest(target) == artifact["sha256"]:
                continue
            with target.open("rb") as handle:
                pointer = handle.read(80)
            if not pointer.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError("Existing weight failed integrity check: " + str(target))
        url = "https://media.githubusercontent.com/media/Colin-Nobody/GUVP_pairwise_ranking/{}/{}/{}".format(VIT_REF, relative, target.name)
        temp = target.with_suffix(".download")
        with urlopen(url, timeout=90) as response, temp.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        if digest(temp) != artifact["sha256"]:
            raise ValueError("Downloaded weight checksum mismatch: " + target.name)
        temp.replace(target)
        print("Verified deployment weight:", target.name, flush=True)
    return metadata

def pairs_for(names, rng):
    order = sorted(names)
    rng.shuffle(order)
    n = len(order)
    for offset in range(1, 7):
        for i, a in enumerate(order):
            yield (a, order[(i + offset) % n])
    for i in range(n // 2):
        yield order[i], order[i + n // 2]

def prepare(args):
    manifest = args.manifest or locate_manifest()
    images = (args.images or manifest.parent / "images").resolve()
    if not images.is_dir():
        raise SystemExit("Original images directory absent: {}".format(images))
    metadata = install_deployment()
    provenance = metadata["label_provenance"]
    if (provenance["teacher"] != "Qwen3-VL-8B-Instruct"
            or provenance["scores_sha256"] != EXPECTED_TRAINING_SCORE_SHA
            or metadata["training_images"] != 5000 or set(metadata["seed_ensemble"]) != {42, 137, 2026}):
        raise ValueError("Deployment does not match the Qwen3 5K ensemble")
    if digest(CHECKPOINT) != metadata["source_checkpoint_sha256"]:
        raise ValueError("Original DINOv3 checkpoint checksum mismatch")
    for artifact in metadata["artifacts"]:
        if digest(MODEL / artifact["weights"]) != artifact["sha256"]:
            raise ValueError("ViT artifact checksum mismatch: " + artifact["weights"])
    training = args.training_scores
    if digest(training) != EXPECTED_TRAINING_SCORE_SHA:
        raise ValueError("Training score CSV checksum differs from model provenance")
    excluded_ids = {stem(row["image_id"]) for row in read(training)}
    excluded_cities = {city_key(city) for city in provenance["city_counts"]}
    if len(excluded_ids) != 5000 or len(excluded_cities) != 20:
        raise ValueError("Unexpected training IDs or cities")
    inventory = defaultdict(list)
    for path in images.rglob("*"):
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and path.is_file():
            inventory[stem(path.name)].append(path)
    grouped = defaultdict(list)
    ids = set()
    for r in manifest_rows(manifest):
        raw_id = next((r.get(k, "").strip() for k in ("uuid", "image_filename", "image_id") if r.get(k, "").strip()), "")
        key = stem(raw_id)
        if not key or key in ids:
            raise ValueError("Missing or duplicate source image ID: " + raw_id)
        ids.add(key)
        city = r["city"].strip()
        if city_key(city) in excluded_cities or key in excluded_ids or len(inventory[key]) != 1:
            continue
        grouped[city].append({"id":key, "city":city, "country":r.get("country",""), "path":str(inventory[key][0].resolve()),
                              "sha256":r.get("sha256","")})
    eligible = sorted(city for city in grouped if len(grouped[city]) >= PER_CITY)
    if len(eligible) < CITIES:
        raise SystemExit("Only {} non-training cities have at least 250 uniquely resolvable images under {}".format(len(eligible), images))
    rng = random.Random(SEED)
    countries = defaultdict(list)
    for city in eligible:
        country = grouped[city][0]["country"].strip()
        countries[country].append(city)
    country_order = sorted(countries)
    rng.shuffle(country_order)
    for pool in countries.values():
        rng.shuffle(pool)
    chosen = []
    while len(chosen) < CITIES:
        for country in country_order:
            if countries[country] and len(chosen) < CITIES:
                chosen.append(countries[country].pop())
    selected = []
    for city in chosen:
        selected.extend(rng.sample(sorted(grouped[city], key=lambda r: r["id"]), PER_CITY))
    for row in selected:
        path = Path(row["path"])
        with path.open("rb") as handle:
            if not handle.read(1):
                raise ValueError("Empty image: " + str(path))
        expected = row["sha256"].strip().lower()
        if expected and digest(path) != expected:
            raise ValueError("Image checksum mismatch: " + str(path))
    names = [r["id"] + Path(r["path"]).suffix.lower() for r in selected]
    graph = list(pairs_for(names, rng))
    rng.shuffle(graph)
    graph = [pair if rng.randrange(2) else pair[::-1] for pair in graph]
    degrees = Counter(image for pair in graph for image in pair)
    if len(set(map(frozenset, graph))) != 32500 or set(degrees.values()) != {13} or len(degrees) != 5000:
        raise ValueError("Invalid 13-regular pair graph")
    OUT.mkdir(parents=True, exist_ok=False)
    image_dir = OUT / "images"
    image_dir.mkdir()
    for name, r in zip(names, selected):
        (image_dir / name).symlink_to(r["path"])
    write(OUT / "sample.csv", selected, list(selected[0]))
    write(OUT / "pairs.csv", (dict(zip(("image_a","image_b"), pair)) for pair in graph), ["image_a","image_b"])
    (OUT / "provenance.json").write_text(json.dumps({
        "seed": SEED, "manifest": str(manifest.resolve()), "manifest_sha256": digest(manifest),
        "cities": chosen, "excluded_training_cities": sorted(provenance["city_counts"]),
        "training_scores_sha256": digest(training), "model_json_sha256": digest(MODEL / "model.json"),
        "pairs_sha256": digest(OUT / "pairs.csv"), "eligible_cities": len(eligible),
    }, indent=2))
    print("Prepared", len(selected), "images from", chosen, flush=True)
    if args.submit:
        result = subprocess.check_output(["sbatch", "--parsable", str(Path(__file__).resolve().with_suffix(".sbatch"))])
        print("Slurm job:", result.decode().strip(), flush=True)

def evaluate():
    import numpy as np
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr, kendalltau
    sample = pd.read_csv(OUT / "sample.csv", dtype={"id":str}).set_index("id")
    def scores(path, column):
        data = pd.read_csv(path, dtype={"image_id":str})
        data["id"] = data.image_id.map(stem)
        if len(data) != 5000 or not data.id.is_unique or set(data.id) != set(sample.index):
            raise ValueError("Prediction coverage mismatch for " + str(path))
        series = data.set_index("id")[column].reindex(sample.index)
        if not np.isfinite(series).all():
            raise ValueError("Non-finite scores in " + str(path))
        return series
    sample["vlm"] = scores(OUT / "vlm/perception_scores.csv", LABEL)
    sample["vit"] = scores(OUT / "vit_predictions.csv", "predicted_vp_score")
    votes = read(OUT / "vlm/vlm_pairwise_votes.csv")
    adj = defaultdict(set)
    for row in votes:
        a,b = stem(row["image_a"]), stem(row["image_b"])
        adj[a].add(b)
        adj[b].add(a)
    start = sample.index[0]
    reached, queue = {start}, deque([start])
    while queue:
        for neighbor in adj[queue.popleft()] - reached:
            reached.add(neighbor)
            queue.append(neighbor)
    if reached != set(sample.index):
        raise ValueError("Effective label comparison graph is not connected")
    def metrics(d):
        a,b = d.vlm.to_numpy(), d.vit.to_numpy()
        return {"n":len(d), "spearman":float(spearmanr(a,b)[0]), "pearson":float(pearsonr(a,b)[0]),
                "kendall":float(kendalltau(a,b)[0]), "mae_raw":float(np.mean(np.abs(a-b))),
                "rmse_raw":float(np.sqrt(np.mean((a-b)**2))), "vit_minus_vlm_mean":float(np.mean(b-a))}
    sample.drop(columns=["path","sha256"]).to_csv(OUT / "matched_scores.csv")
    pd.DataFrame([dict(city=c, **metrics(d)) for c,d in sample.groupby("city")]).to_csv(OUT / "per_city_metrics.csv", index=False)
    city = sample.groupby("city")[["vlm","vit"]].mean()
    city.to_csv(OUT / "city_image_equal_scores.csv")
    (OUT / "metrics.json").write_text(json.dumps({
        "image":metrics(sample), "city_image_equal":metrics(city),
        "valid_pairs":len(votes), "scheduled_pairs":32500,
        "scale_note":"MAE and RMSE compare independently normalized holdout teacher scores with uncalibrated ViT outputs on its training label scale.",
    }, indent=2, allow_nan=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(7,6))
    plot = ax.hexbin(sample.vlm, sample.vit, gridsize=40, mincnt=1, bins="log", cmap="Blues")
    ax.plot([0,10],[0,10],"--",color="#a74336",label="Equal scores")
    ax.set(xlabel="Qwen3 VLM VP", ylabel="Qwen3-trained ViT VP", title="Held-out streetscape evaluation, 20 cities")
    ax.legend()
    fig.colorbar(plot,ax=ax,label="Images per bin")
    fig.savefig(OUT / "agreement.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest",type=Path)
    cli.add_argument("--images",type=Path)
    cli.add_argument("--training-scores",type=Path, default=ROOT / "output/vlm_qwen3_5k_v8_pairbatch50_mec3/perception_scores.csv")
    cli.add_argument("--submit",action="store_true")
    cli.add_argument("--evaluate",action="store_true")
    args = cli.parse_args()
    if args.evaluate:
        evaluate()
    else:
        prepare(args)
