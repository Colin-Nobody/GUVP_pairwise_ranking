#!/usr/bin/env python3
"""Create a reproducible 20-city x 500-image VLM subset using HPC-side symlinks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def read_city_list(path: Path) -> list[str]:
    cities = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        city = line.split("#", 1)[0].strip()
        if city:
            cities.append(city)
    if len(cities) != 20 or len(set(cities)) != 20:
        raise ValueError(f"City list must contain exactly 20 unique names; got {len(cities)}")
    return cities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--source-integrity", type=Path, required=True,
                        help="Full image audit containing UUID, SHA-256, and decode status")
    parser.add_argument("--source-images", type=Path, required=True)
    parser.add_argument("--cities-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-city", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--replace-symlinks", action="store_true",
                        help="Remove old symlinks in output images/ before rebuilding; real files are never removed")
    args = parser.parse_args()

    if args.per_city != 500:
        raise ValueError("This pre-registered experiment requires exactly 500 images per city")
    cities = read_city_list(args.cities_file)
    manifest = pd.read_csv(
        args.source_manifest, dtype={"uuid": str}, encoding="utf-8-sig", low_memory=False
    )
    required = {"uuid", "city"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Source manifest must include {sorted(required)}")
    manifest["uuid"] = manifest["uuid"].astype(str).str.strip()
    manifest["city"] = manifest["city"].astype(str).str.strip()
    if manifest["uuid"].duplicated().any():
        raise ValueError("Source manifest contains duplicate UUIDs")

    selected_parts = []
    city_counts = manifest.groupby("city", sort=False).size()
    for city_index, city in enumerate(cities):
        candidates = manifest.loc[manifest["city"] == city].sort_values("uuid").reset_index(drop=True)
        if len(candidates) < args.per_city:
            raise ValueError(f"{city!r} has only {len(candidates)} candidates; need {args.per_city}")
        rng = np.random.default_rng(args.seed + city_index * 104729)
        positions = rng.permutation(len(candidates))[:args.per_city]
        selected_parts.append(candidates.iloc[positions].copy())

    selected = pd.concat(selected_parts, ignore_index=True)
    selected = selected.sort_values(["city", "uuid"], kind="stable").reset_index(drop=True)
    if len(selected) != 10_000 or selected["uuid"].nunique() != 10_000:
        raise AssertionError("Selected dataset is not 10,000 unique images")
    if selected.groupby("city").size().ne(500).any():
        raise AssertionError("Selected dataset does not have exactly 500 images per city")

    integrity = pd.read_csv(
        args.source_integrity,
        dtype={"uuid": str, "sha256": str, "decode": str},
        encoding="utf-8-sig",
        low_memory=False,
        keep_default_na=False,
    )
    integrity_required = {"uuid", "sha256", "decode"}
    if not integrity_required.issubset(integrity.columns):
        raise ValueError(f"Source integrity file must include {sorted(integrity_required)}")
    integrity["uuid"] = integrity["uuid"].astype(str).str.strip()
    if integrity["uuid"].duplicated().any():
        raise ValueError("Source integrity file contains duplicate UUIDs")
    if "sha256" in selected.columns:
        selected = selected.drop(columns=["sha256"])
    selected = selected.merge(
        integrity[["uuid", "sha256", "decode"]],
        on="uuid", how="left", validate="one_to_one",
    )
    missing_hash = selected["sha256"].fillna("").eq("")
    if missing_hash.any():
        missing = selected.loc[missing_hash, "uuid"].head(10).tolist()
        raise ValueError(f"Selected UUIDs are missing SHA-256 integrity rows: {missing}")
    bad_decode = selected["decode"].ne("ok")
    if bad_decode.any():
        bad = selected.loc[bad_decode, ["uuid", "decode"]].head(10).to_dict("records")
        raise ValueError(f"Selected images are not marked decode=ok: {bad}")
    if selected["sha256"].fillna("").eq("").any() or selected["sha256"].nunique() != 10_000:
        raise ValueError("Selected image hashes are missing or duplicated")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    current_files = list(image_dir.iterdir())
    if current_files:
        if not args.replace_symlinks:
            raise FileExistsError(
                f"{image_dir} is not empty. Use --replace-symlinks to rebuild; only symlinks are removed."
            )
        non_symlinks = [item for item in current_files if not item.is_symlink()]
        if non_symlinks:
            raise RuntimeError(f"Refusing to remove non-symlink files from {image_dir}")
        for item in current_files:
            item.unlink()

    filenames = []
    for image_uuid in selected["uuid"]:
        filename = f"{image_uuid}.jpg"
        source = (args.source_images / filename).resolve(strict=True)
        destination = image_dir / filename
        destination.symlink_to(os.path.relpath(source, image_dir))
        filenames.append(filename)
    selected.insert(0, "image_filename", filenames)
    selected.to_csv(args.output_dir / "manifest_10000.csv", index=False, encoding="utf-8-sig")

    audit = {
        "n_images": len(selected),
        "n_cities": len(cities),
        "images_per_city": 500,
        "city_counts": {city: int(city_counts.get(city, 0)) for city in cities},
        "selected_city_counts": selected.groupby("city").size().astype(int).to_dict(),
        "unique_uuid": int(selected["uuid"].nunique()),
        "unique_sha256": int(selected["sha256"].nunique()),
        "selection_seed": args.seed,
        "city_list": cities,
        "source_manifest": str(args.source_manifest.resolve()),
        "source_integrity": str(args.source_integrity.resolve()),
        "source_images": str(args.source_images.resolve()),
        "image_links": str(image_dir.resolve()),
    }
    (args.output_dir / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
