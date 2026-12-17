"""Freeze a balanced cohort and the same 13-regular pair design as holdout.py."""
import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
OUT = ROOT / "output/qwen3_global_25k"
NEW = ROOT / "data/newdata/extracted/data"
OLD = ROOT / "oecd_europe_50city_10000"
SEED = 20261214
EXT = {".jpg", ".jpeg", ".png", ".webp"}

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def images(path):
    for p in sorted(path.rglob("*")):
        if p.suffix.lower() in EXT and p.is_file() and p.stat().st_size:
            yield p

def prepare():
    from PIL import Image

    cities = read(HERE / "cities.csv")
    assert len(cities) == len({r["city"] for r in cities}) == 100
    assert Counter(r["dataset"] for r in cities) == {"new": 64, "old": 36}
    assert any(r["city"] == "Tokyo" and r["dataset"] == "new" for r in cities)
    new_ids = {(r["city"], r["country_code"]): r["geoname_id"]
               for r in read(NEW / "cities_top.csv")}
    # GeoNames lists Jiangsu Suzhou and Anhui Suzhou under the same name and country.
    new_ids["Suzhou", "CN"] = "1886760"
    old_groups = defaultdict(list)
    for row in read(OLD / "images_manifest_expanded_1000.csv"):
        old_groups[row["city"]].append(row)
    old_paths = defaultdict(list)
    for p in images(OLD / "images"):
        old_paths[p.stem.casefold()].append(p)
    rng = random.Random(SEED)
    selected = []
    content_hashes = set()
    for r in cities:
        city, dataset = r["city"], r["dataset"]
        if dataset == "new":
            folder = NEW / "images" / new_ids[city, r["country_or_area_code"]]
            candidates = list(images(folder))
        else:
            keys = [p["uuid"].strip().casefold() for p in old_groups[city]]
            candidates = sorted({old_paths[key][0] for key in keys if len(old_paths[key]) == 1})
        rng.shuffle(candidates)
        count = 0
        for path in candidates:
            try:
                with Image.open(path) as im:
                    im.load()
            except (OSError, ValueError):
                continue
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha in content_hashes:
                continue
            content_hashes.add(sha)
            image = f"{dataset}_{len(selected):05d}{path.suffix.lower()}"
            selected.append(dict(image_id=image, city=city,
                                 country_or_area_code=r["country_or_area_code"],
                                 dataset=dataset, path=str(path), sha256=sha))
            count += 1
            if count == 250:
                break
        print(f"{city}: {count}/250 from {dataset} ({len(candidates)} candidates)", flush=True)
        if count != 250:
            raise ValueError(f"Insufficient decodable nonduplicate images for {city}")
    order = sorted(r["image_id"] for r in selected)
    rng.shuffle(order)
    n = len(order)
    pairs = [(a, order[(i+d) % n]) for d in range(1, 7) for i, a in enumerate(order)]
    pairs.extend(zip(order[:n//2], order[n//2:]))
    rng.shuffle(pairs)
    pairs = [p if rng.randrange(2) else p[::-1] for p in pairs]
    assert n == 25000 and len({frozenset(p) for p in pairs}) == 162500
    assert Counter(Counter(x for p in pairs for x in p).values()) == {13: n}
    stage = OUT.with_name(OUT.name + ".preparing")
    stage.mkdir(parents=True)
    (stage / "images").mkdir()
    for row in selected:
        (stage / "images" / row["image_id"]).symlink_to(row["path"])
    write(stage / "sample.csv", list(selected[0]), selected)
    write(stage / "pairs.csv", ["image_a", "image_b"],
          (dict(zip(("image_a", "image_b"), p)) for p in pairs))
    (stage / "cities.csv").write_bytes((HERE / "cities.csv").read_bytes())
    stage.rename(OUT)
    print("Frozen 100 cities, 25,000 images and 162,500 pairs", flush=True)

if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit(f"Cohort already exists: {OUT}")
    prepare()
