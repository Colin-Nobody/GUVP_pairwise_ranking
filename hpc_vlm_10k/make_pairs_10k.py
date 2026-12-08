#!/usr/bin/env python3
"""Build a connected 13-regular comparison graph for 20 cities x 500 images."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd


def round_robin(city_names: list[str]) -> list[list[tuple[str, str]]]:
    if len(city_names) != 20:
        raise ValueError("Expected exactly 20 cities")
    ring = sorted(city_names)
    rounds = []
    for _ in range(len(ring) - 1):
        rounds.append([(ring[i], ring[-1 - i]) for i in range(len(ring) // 2)])
        ring = [ring[0], ring[-1], *ring[1:-1]]
    return rounds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261029)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype={"uuid": str, "image_filename": str}, encoding="utf-8-sig")
    required = {"uuid", "city", "image_filename"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest must include {sorted(required)}")
    if len(manifest) != 10_000 or manifest["uuid"].nunique() != 10_000:
        raise ValueError("Expected exactly 10,000 unique images")
    groups = {
        str(city): list(group.sort_values("uuid")["image_filename"].astype(str))
        for city, group in manifest.groupby("city", sort=True)
    }
    if len(groups) != 20 or any(len(items) != 500 for items in groups.values()):
        raise ValueError("Expected exactly 20 cities with 500 images each")

    rng = np.random.default_rng(args.seed)
    edges: dict[tuple[str, str], dict[str, str]] = {}
    degree: Counter[str] = Counter()
    adjacency: dict[str, set[str]] = defaultdict(set)

    # Six within-city neighbors per image: a randomized 6-regular circulant graph.
    for city, filenames in groups.items():
        permuted = list(np.asarray(filenames, dtype=object)[rng.permutation(len(filenames))])
        for offset in (1, 2, 3):
            for index, image_a in enumerate(permuted):
                image_b = permuted[(index + offset) % len(permuted)]
                key = tuple(sorted((str(image_a), str(image_b))))
                if key in edges:
                    raise AssertionError("Duplicate within-city pair")
                edges[key] = {"pair_type": "within_city", "city_a": city, "city_b": city}

    # Seven rounds of the 20-city round robin give every image seven distinct-city partners.
    city_rounds = round_robin(list(groups))
    for city_pairs in city_rounds[:7]:
        for city_a, city_b in city_pairs:
            left = groups[city_a]
            right = groups[city_b]
            shuffled_left = list(np.asarray(left, dtype=object)[rng.permutation(500)])
            shuffled_right = list(np.asarray(right, dtype=object)[rng.permutation(500)])
            for image_a, image_b in zip(shuffled_left, shuffled_right, strict=True):
                a, b = str(image_a), str(image_b)
                if rng.integers(2):
                    a, b = b, a
                key = tuple(sorted((a, b)))
                if key in edges:
                    raise AssertionError("Duplicate cross-city pair")
                edges[key] = {
                    "pair_type": "cross_city",
                    "city_a": city_a if a in left else city_b,
                    "city_b": city_b if b in right else city_a,
                }

    edge_list = list(edges.items())
    rng.shuffle(edge_list)
    rows = []
    for pair_index, (key, metadata) in enumerate(edge_list, start=1):
        # Store a randomized A/B order independent of map order.
        image_a, image_b = key
        if rng.integers(2):
            image_a, image_b = image_b, image_a
            metadata = {**metadata, "city_a": metadata["city_b"], "city_b": metadata["city_a"]}
        rows.append({"pair_id": f"hpc10k_{pair_index:05d}",
                     "image_a": image_a, "image_b": image_b, **metadata})
        degree[image_a] += 1
        degree[image_b] += 1
        adjacency[image_a].add(image_b)
        adjacency[image_b].add(image_a)

    if len(rows) != 65_000 or set(degree.values()) != {13}:
        raise AssertionError(f"Expected 65,000 pairs and degree 13; got {len(rows)}, {Counter(degree.values())}")
    reached: set[str] = set()
    queue = deque([next(iter(degree))])
    while queue:
        node = queue.popleft()
        if node not in reached:
            reached.add(node)
            queue.extend(adjacency[node] - reached)
    if len(reached) != 10_000:
        raise AssertionError(f"Comparison graph is disconnected: reached {len(reached)} images")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output, index=False, encoding="utf-8-sig")
    summary = {
        "n_images": 10_000,
        "n_cities": 20,
        "images_per_city": 500,
        "pairs": len(rows),
        "comparisons_per_image": 13,
        "within_city_pairs": int((frame["pair_type"] == "within_city").sum()),
        "cross_city_pairs": int((frame["pair_type"] == "cross_city").sum()),
        "graph_connected": True,
        "degree_min": min(degree.values()),
        "degree_max": max(degree.values()),
        "mec_samples_per_position": 3,
        "ab_ba_directional_generations": 2 * 3 * len(rows),
        "seed": args.seed,
        "city_counts": manifest.groupby("city").size().astype(int).to_dict(),
        "pair_manifest": str(args.output.resolve()),
        "design": "6 within-city edges/image plus 7 cross-city edges/image from seven round-robin city matchings; shuffled pair order and orientation",
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
