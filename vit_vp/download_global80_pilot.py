"""Download provisional Mapillary images for testing the global-city workflow."""
import argparse
import csv
import math
import sqlite3
import random
import shutil
from collections import defaultdict, deque
from pathlib import Path

import requests

from download_cn_us_sample import digest
from download_oecd_50city_mapillary import download_one, load_token
from prepare_oecd_50city_mapillary_sample import haversine_km

MOUNT = Path('/media/colin/白')
ARCHIVE = MOUNT / 'GUVP_archive'
OUT = ARCHIVE / 'mapillary_global80_pilot'
with Path(__file__).with_name('global80_city_roster.csv').open(encoding='utf-8', newline='') as source:
    CITIES = {row['city']: (float(row['lat']), float(row['lon'])) for row in csv.DictReader(source)}
SEED = 20261124


ROAD_TYPES = 'trunk|primary|secondary|tertiary|unclassified|residential'


def road_windows(city, lat, lon, directory):
    """Index eligible OSM way segments in local 100 m cells."""
    source = directory / f'{city}_roads.json'
    if source.exists():
        import json
        payload = json.loads(source.read_text())
    else:
        delta_lat = 10.05 / 110.574
        delta_lon = 10.05 / (111.320 * math.cos(math.radians(lat)))
        bounds = f'{lat-delta_lat:.6f},{lon-delta_lon:.6f},{lat+delta_lat:.6f},{lon+delta_lon:.6f}'
        query = f'[out:json][timeout:90];way({bounds})["highway"~"^({ROAD_TYPES})$"];out geom;'
        response = requests.get('https://overpass.kumi.systems/api/interpreter',
                                params={'data': query}, timeout=(10, 110))
        response.raise_for_status()
        payload = response.json()
        if payload.get('remark'):
            raise ValueError('Incomplete Overpass response')
        source.write_text(response.text, encoding='utf-8')
    scale = 111320 * math.cos(math.radians(lat))

    def project(y, x):
        return (x-lon)*scale, (y-lat)*110574

    windows = defaultdict(list)
    for way in payload['elements']:
        road_id, road_type = way['id'], way['tags']['highway']
        points = [project(node['lat'], node['lon']) for node in way['geometry']]
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            for gx in range(math.floor((min(ax,bx)-25)/100), math.floor((max(ax,bx)+25)/100)+1):
                for gy in range(math.floor((min(ay,by)-25)/100), math.floor((max(ay,by)+25)/100)+1):
                    windows[gx, gy].append((ax, ay, bx, by, road_id, road_type))
    return windows, project


def match_road(x, y, windows):
    nearest = None
    for ax, ay, bx, by, road_id, road_type in windows[math.floor(x/100), math.floor(y/100)]:
        dx, dy = bx-ax, by-ay
        if dx == dy == 0:
            continue
        fraction = max(0, min(1, ((x-ax)*dx+(y-ay)*dy)/(dx*dx+dy*dy)))
        distance = math.hypot(x-ax-fraction*dx, y-ay-fraction*dy)
        if distance <= 25 and (nearest is None or distance < nearest[0]):
            nearest = distance, road_id, road_type
    return nearest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cities', nargs='+', choices=CITIES, default=list(CITIES))
    parser.add_argument('--target', type=int, choices=(12, 250), default=12)
    parser.add_argument('--staging-archive', type=Path)
    args = parser.parse_args()

    stage = args.staging_archive
    archive = stage if stage else ARCHIVE
    coverage_root = archive / 'mapillary_global80_pilot'
    formal = args.target == 250
    destination = archive / 'mapillary_global80' if formal else coverage_root
    if not stage and not MOUNT.is_mount():
        raise RuntimeError('Archive disk is not mounted')
    integrity = archive / 'oecd_europe_50city_10000/image_integrity_expanded_1000.csv'
    with integrity.open(encoding='utf-8-sig', newline='') as source:
        old = list(csv.DictReader(source))
    ids = {row['mapillary_id'] for row in old}
    hashes = {row['sha256'] for row in old}
    for catalog in ('mapillary_cn_us_202611', 'mapillary_tokyo_202611'):
        database = archive / catalog / 'download_audit.sqlite3'
        if database.is_file():
            with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as connection:
                for image_id, sha in connection.execute(
                    "SELECT image_id, sha256 FROM attempts WHERE status='downloaded'"
                ):
                    ids.add(image_id)
                    hashes.add(sha)
    destination.mkdir(parents=True, exist_ok=True)
    roads = destination / 'roads' if formal else coverage_root / 'coverage'
    roads.mkdir(exist_ok=True)
    token, _ = load_token()
    audit = destination / ('download_audit.csv' if formal else 'pilot_street_download_audit.csv')
    prior = []
    if audit.exists():
        with audit.open(newline='', encoding='utf-8') as source:
            prior = list(csv.DictReader(source))
    accepted_status = 'downloaded' if formal else 'pilot_downloaded'
    ids.update(row['image_id'] for row in prior if row['status'] == accepted_status)
    hashes.update(row['sha256'] for row in prior if row['status'] == accepted_status)
    fields = ['city', 'image_id', 'sequence_id', 'lat', 'lon', 'grid',
              'road_id', 'road_type', 'road_distance_m', 'source_url', 'seed', 'status', 'bytes', 'sha256', 'path']
    with audit.open('a', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fields)
        if target.tell() == 0:
            writer.writeheader()
        for city in args.cities:
            lat, lon = CITIES[city]
            city_slug = city.replace(' ', '_')
            coverage = coverage_root / 'coverage' / city / f'{city_slug}_candidates.csv'
            if city == 'Beijing' and not coverage.is_file():
                coverage = coverage_root / 'coverage' / 'Beijing_cached_candidates.csv'
            if not coverage.is_file():
                print(f'{city}: coverage pending', flush=True)
                continue
            try:
                windows, project = road_windows(city, lat, lon, roads)
            except (requests.RequestException, ValueError) as error:
                status = error.response.status_code if isinstance(error, requests.HTTPError) else type(error).__name__
                print(f'{city}: road query failed ({status})', flush=True)
                continue
            folder = destination / ('images' if formal else 'pilot_images') / city
            folder.mkdir(parents=True, exist_ok=True)
            with coverage.open(newline='', encoding='utf-8') as source:
                rows = sorted(csv.DictReader(source), key=lambda row: row['image_id'])
            rng = random.Random(SEED)
            rng.shuffle(rows)
            buckets = defaultdict(deque)
            for row in rows:
                y, x = float(row['lat']), float(row['lon'])
                grid = (math.floor((y-lat)*110.574),
                        math.floor((x-lon)*111.320*math.cos(math.radians(lat))))
                buckets[grid].append((row, y, x))
            grids = sorted(buckets)
            rng.shuffle(grids)
            queue = deque(grids)
            surveyed = {row['image_id'] for row in prior if row['city'] == city and row['status'] != 'failed'}
            accepted = [row for row in prior if row['city'] == city and row['status'] == accepted_status]
            hashes.update(row['sha256'] for row in accepted)
            positions = [(float(row['lat']), float(row['lon'])) for row in accepted]
            primary = {'trunk', 'primary'}
            main_count = sum(row['road_type'] in primary for row in accepted)
            local_count = len(accepted) - main_count
            local_limit = {'Abidjan': 194, 'Tunis': 169}.get(city, 150)
            if formal and local_limit != 150:
                print(f'{city}: local-road cap raised to {local_limit} after primary-road candidate exhaustion', flush=True)
            attempts = 0
            while queue and len(positions) < args.target and attempts < args.target * 3:
                grid = queue.popleft()
                row, y, x = buckets[grid].popleft()
                if buckets[grid]:
                    queue.append(grid)
                image_id = row['image_id']
                if image_id in ids or image_id in surveyed:
                    continue
                if any(haversine_km(y, x, a, b) < 0.05 for a, b in positions):
                    continue
                road = match_road(*project(y, x), windows)
                if road is None:
                    continue
                is_primary = road[2] in primary
                if formal and ((is_primary and main_count >= 100) or (not is_primary and local_count >= local_limit)):
                    continue
                if (not stage and not MOUNT.is_mount()) or shutil.disk_usage(destination).free < 1024**3:
                    raise RuntimeError('Archive unavailable or below 1 GiB free')
                attempts += 1
                path = folder / f'{image_id}.jpg'
                result = download_one({'uuid': image_id, 'city': city, 'orig_id': image_id}, folder, token)
                status, sha = result['status'], ''
                if status in ('downloaded', 'skipped_existing'):
                    sha = digest(path)
                    if sha in hashes:
                        path.unlink()
                        status = 'duplicate_content'
                    else:
                        status = accepted_status
                        main_count += is_primary
                        local_count += not is_primary
                        ids.add(image_id)
                        positions.append((y, x))
                        hashes.add(sha)
                writer.writerow(dict(city=city, image_id=image_id, sequence_id=row['sequence_id'],
                                     lat=y, lon=x, grid=str(grid), seed=SEED, status=status,
                                     road_id=road[1], road_type=road[2], road_distance_m=round(road[0], 2),
                                     source_url=f'https://www.mapillary.com/app/?pKey={image_id}',
                                     bytes=result.get('bytes', 0), sha256=sha,
                                     path=str(path.relative_to(destination)) if status == accepted_status else ''))
                target.flush()
            print(f'{city}: {len(positions)}/{args.target} downloaded, main={main_count}, local={local_count}', flush=True)


if __name__ == '__main__':
    main()
