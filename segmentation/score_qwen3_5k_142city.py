"""Apply the published raw-share Elastic Net fit to the frozen 142-city cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import torch

from run_audit import baseline_inference, init_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fit_vp_pollution_elastic_net import prepare_and_fit

TRAIN = ROOT / "output/segmentation_qwen3_5k_v8"
COHORT = ROOT / "output/vit_vp_qwen3_5k_v8/score_142city/image_predictions.csv"
ARCHIVE = Path("/media/colin/白1/GUVP_archive")
EXTENSION = {"Boston", "Chicago", "Los Angeles", "New York", "San Francisco", "Seattle", "Shanghai"}
OUT = TRAIN / "score_142city"
FIELDS = ["image_id", "mapillary_image_id", "city", "country", "lat", "lon", "sha256", "training_image"]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    out = OUT / "pilot" if args.pilot else OUT
    out.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.parent.is_mount() or not torch.cuda.is_available():
        raise RuntimeError("The image drive and CUDA must be available")

    schema = pd.read_csv(TRAIN / "elastic_net_feature_schema.csv").sort_values("class_id")
    columns = schema.feature_column.tolist()
    train = pd.read_csv(TRAIN / "elastic_net_ready.csv")
    fit_info = json.loads((TRAIN / "regression/run_metadata.json").read_text())
    reg = prepare_and_fit(
        train[columns].to_numpy(), train[fit_info["target"]].to_numpy(),
        train.city.to_numpy(), fit_info["final_raw_l1_ratio"], fit_info["final_raw_lambda"], "raw",
    )
    archived = pd.read_csv(TRAIN / "regression/semantic_element_weights.csv").set_index("feature_column").loc[columns]
    for value, name in zip(reg.coefficients(len(columns)), ("standardised_beta", "beta_per_full_share")):
        np.testing.assert_allclose(value, archived[name], rtol=1e-8, atol=1e-10)

    cohort = pd.read_csv(COHORT, usecols=FIELDS, dtype={"mapillary_image_id": str})
    assert len(cohort) == 142000 and cohort.image_id.is_unique and cohort.sha256.is_unique
    assert cohort.city.nunique() == 142 and cohort.groupby("city").size().eq(1000).all()
    assert cohort.training_image.equals(cohort.image_id.isin(train.image_id))
    assert cohort.training_image.sum() == 5000
    config = json.loads((TRAIN / "run_config.json").read_text())
    checkpoint = Path(config["checkpoint"])
    if not checkpoint.is_file():
        checkpoint = ARCHIVE.parent / checkpoint.relative_to("/media/colin/白")
    cfg = Path(config["config"])
    model = init_model(str(cfg), str(checkpoint), device="cuda:0")
    assert all(p.is_cuda for p in model.parameters())
    classes = list(model.dataset_meta["classes"])
    assert classes == config["classes"] == schema.class_name.tolist() and len(classes) == 124
    seen_cities = set(reg.prepared.y_city_means)
    cohort["city_calibration"] = np.where(cohort.city.isin(seen_cities), "training_city", "global_fallback")
    if args.pilot:
        cohort = pd.concat([cohort[cohort.training_image].head(8),
                            cohort[cohort.city_calibration.eq("global_fallback")].head(8)])
    meta = {
        "cohort_sha256": digest(COHORT), "training_sha256": digest(TRAIN / "elastic_net_ready.csv"),
        "weights_sha256": digest(TRAIN / "regression/semantic_element_weights.csv"),
        "checkpoint_sha256": digest(checkpoint), "config_sha256": digest(cfg),
        "inference_code_sha256": digest(Path(__file__)), "image_count": len(cohort),
        "unseen_city_calibration": "Use training global means for features and target, as in FittedModel.predict",
        "target": fit_info["target"], "alpha": fit_info["final_raw_lambda"],
        "l1_ratio": fit_info["final_raw_l1_ratio"], "observed_city_count": len(seen_cities),
    }
    info = out / "run_metadata.json"
    if info.exists():
        if json.loads(info.read_text()) != meta:
            raise ValueError("Existing outputs have different provenance")
    else:
        info.write_text(json.dumps(meta, indent=2) + "\n")
    with sqlite3.connect(out / "predictions.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS scores (image_id TEXT PRIMARY KEY, score REAL NOT NULL)")
        done = {r[0] for r in db.execute("SELECT image_id FROM scores")}
        assert not done.difference(cohort.image_id)
        pending = cohort[~cohort.image_id.isin(done)]
        print(f"Starting from {len(done)}/{len(cohort)} verified predictions", flush=True)
        lookup = train.set_index("image_id") if args.pilot else None
        for start in range(0, len(pending), 64):
            chunk = pending.iloc[start:start + 64]
            features = []
            for row in chunk.itertuples(index=False):
                parent = (ARCHIVE / "mapillary_cn_us_202611/images" / row.city.replace(" ", "_")
                          if row.city in EXTENSION else ARCHIVE / "oecd_europe_50city_10000/images")
                path = parent / f"{row.image_id}.jpg"
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != row.sha256:
                    raise ValueError(f"Image hash mismatch: {path}")
                import cv2
                decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if decoded is None:
                    raise ValueError(f"Image decode failed: {path}")
                shape = decoded.shape[:2]
                mask = baseline_inference(model, path, shape)
                assert mask.shape == shape and int(mask.max()) < len(classes)
                ratio = np.bincount(mask.ravel(), minlength=len(classes)) / mask.size
                if lookup is not None and row.training_image:
                    np.testing.assert_allclose(ratio, lookup.loc[row.image_id, columns].to_numpy(float),
                                               rtol=0, atol=1e-12)
                features.append(ratio)
            scores = reg.predict(np.asarray(features), chunk.city.to_numpy())
            assert np.isfinite(scores).all()
            with db:
                db.executemany("INSERT INTO scores VALUES (?, ?)", zip(chunk.image_id, map(float, scores)))
            print(f"{len(done) + start + len(chunk)}/{len(cohort)} images", flush=True)
        predictions = pd.read_sql_query("SELECT image_id, score AS predicted_vp_score FROM scores", db)

    result = cohort.merge(predictions, on="image_id", validate="one_to_one")
    assert len(result) == len(cohort) and np.isfinite(result.predicted_vp_score).all()
    summary = result.groupby(["city", "country", "city_calibration"], as_index=False).agg(
        image_count=("image_id", "size"), mean_vp=("predicted_vp_score", "mean"),
        median_vp=("predicted_vp_score", "median"), sd_vp=("predicted_vp_score", "std"),
    ).sort_values(["mean_vp", "city"], ascending=[False, True])
    if not args.pilot:
        assert len(summary) == 142 and summary.image_count.eq(1000).all()
    summary.insert(0, "rank_high_vp_first", range(1, len(summary) + 1))
    for table, name in ((result, "image_predictions.csv"), (summary, "city_summary.csv")):
        temp = out / f"{name}.tmp"
        table.to_csv(temp, index=False)
        temp.replace(out / name)
    print(f"Complete: {len(result):,} images", flush=True)


if __name__ == "__main__":
    main()
