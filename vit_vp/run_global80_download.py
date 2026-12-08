"""Resume live coverage and road-filtered downloads for the 80-city roster."""
import csv
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from download_global80_pilot import ARCHIVE, CITIES, MOUNT, OUT

FORMAL = ARCHIVE / 'mapillary_global80'
CODE = Path(__file__).resolve().parent
PRIORITY = ['Abidjan', 'Tunis', 'Prague', 'Beijing', 'Shanghai', 'Hong Kong', 'Seoul', 'Yogyakarta', 'New Delhi', 'Thane', 'Nha Trang',
            'Riyadh', 'Tashkent', 'Kigali', 'Suva']
EXTRACTS = {
    'Taipei': 'asia/taiwan',
    'Casablanca': 'africa/morocco',
    'Dakar': 'africa/senegal-and-gambia',
    'Accra': 'africa/ghana',
    'Abidjan': 'africa/ivory-coast',
    'Kampala': 'africa/uganda',
    'Dhaka': 'asia/bangladesh',
    'Amman': 'asia/jordan',
    'San José': 'central-america/costa-rica',
    'Guatemala City': 'central-america/guatemala',
    'Panama City': 'central-america/panama',
    'Montevideo': 'south-america/uruguay',
    'Seoul': 'asia/south-korea',
    'Yogyakarta': 'asia/indonesia/java',
    'Singapore': 'asia/malaysia-singapore-brunei',
    'London': 'europe/united-kingdom/england/greater-london',
    'Paris': 'europe/france/ile-de-france',
    'Prague': 'europe/czech-republic',
    'Tunis': 'africa/tunisia',
    'Kigali': 'africa/rwanda',
    'Suva': 'australia-oceania/fiji',
}
EXTRACTS.update({'Beijing': 'https://download.geofabrik.de/asia/china/beijing/beijing-latest.osm.pbf',
 'Shanghai': 'https://download.geofabrik.de/asia/china/shanghai/shanghai-latest.osm.pbf',
 'Hong Kong': 'https://download.geofabrik.de/asia/china/hong-kong/hong-kong-latest.osm.pbf',
 'Tokyo': 'https://download.geofabrik.de/asia/japan/kanto/kanto-latest.osm.pbf',
 'Yokohama': 'https://download.geofabrik.de/asia/japan/kanto/kanto-latest.osm.pbf',
 'Bangkok': 'https://download.geofabrik.de/asia/thailand/thailand-latest.osm.pbf',
 'Chiang Mai': 'https://download.geofabrik.de/asia/thailand/thailand-latest.osm.pbf',
 'Hanoi': 'https://download.geofabrik.de/asia/vietnam/vietnam-latest.osm.pbf',
 'Nha Trang': 'https://download.geofabrik.de/asia/vietnam/vietnam-latest.osm.pbf',
 'Jakarta': 'https://download.geofabrik.de/asia/indonesia/java/java-latest.osm.pbf',
 'Yogyakarta': 'https://download.geofabrik.de/asia/indonesia/java/java-latest.osm.pbf',
 'Kuala Lumpur': 'https://download.geofabrik.de/asia/malaysia-singapore-brunei/malaysia-singapore-brunei-latest.osm.pbf',
 'Manila': 'https://download.geofabrik.de/asia/philippines/philippines-latest.osm.pbf',
 'New Delhi': 'https://download.geofabrik.de/asia/india/northern-zone/northern-zone-latest.osm.pbf',
 'Thane': 'https://download.geofabrik.de/asia/india/western-zone/western-zone-latest.osm.pbf',
 'Tashkent': 'https://download.geofabrik.de/asia/uzbekistan/uzbekistan-latest.osm.pbf',
 'Astana': 'https://download.geofabrik.de/asia/kazakhstan/kazakhstan-latest.osm.pbf',
 'Istanbul': 'https://download.geofabrik.de/europe/turkey/turkey-latest.osm.pbf',
 'Cairo': 'https://download.geofabrik.de/africa/egypt/egypt-latest.osm.pbf',
 'Nairobi': 'https://download.geofabrik.de/africa/kenya/kenya-latest.osm.pbf',
 'Dar es Salaam': 'https://download.geofabrik.de/africa/tanzania/tanzania-latest.osm.pbf',
 'Manchester': 'https://download.geofabrik.de/europe/united-kingdom/england/greater-manchester/greater-manchester-latest.osm.pbf',
 'Amsterdam': 'https://download.geofabrik.de/europe/netherlands/noord-holland/noord-holland-latest.osm.pbf',
 'Barcelona': 'https://download.geofabrik.de/europe/spain/cataluna/cataluna-latest.osm.pbf',
 'Lisbon': 'https://download.geofabrik.de/europe/portugal/portugal-latest.osm.pbf',
 'Rome': 'https://download.geofabrik.de/europe/italy/centro/centro-latest.osm.pbf',
 'Stockholm': 'https://download.geofabrik.de/europe/sweden/sweden-latest.osm.pbf',
 'Warsaw': 'https://download.geofabrik.de/europe/poland/mazowieckie/mazowieckie-latest.osm.pbf',
 'Prague': 'https://download.geofabrik.de/europe/czech-republic/praha/praha-latest.osm.pbf',
 'Bucharest': 'https://download.geofabrik.de/europe/romania/romania-latest.osm.pbf',
 'Athens': 'https://download.geofabrik.de/europe/greece/greece-latest.osm.pbf',
 'New York': 'https://download.geofabrik.de/north-america/us/new-york/new-york-latest.osm.pbf',
 'Los Angeles': 'https://download.geofabrik.de/north-america/us/california/socal/socal-latest.osm.pbf',
 'Chicago': 'https://download.geofabrik.de/north-america/us/illinois/illinois-latest.osm.pbf',
 'San Francisco': 'https://download.geofabrik.de/north-america/us/california/norcal/norcal-latest.osm.pbf',
 'Toronto': 'https://download.geofabrik.de/north-america/canada/ontario/ontario-latest.osm.pbf',
 'Vancouver': 'https://download.geofabrik.de/north-america/canada/british-columbia/southcoast-admreg/southcoast-admreg-latest.osm.pbf',
 'Mexico City': 'https://download.geofabrik.de/north-america/mexico/mexico-latest.osm.pbf',
 'Monterrey': 'https://download.geofabrik.de/north-america/mexico/mexico-latest.osm.pbf',
 'Santo Domingo': 'https://download.geofabrik.de/central-america/haiti-and-domrep/haiti-and-domrep-latest.osm.pbf',
 'São Paulo': 'https://download.geofabrik.de/south-america/brazil/sudeste/sudeste-latest.osm.pbf',
 'Rio de Janeiro': 'https://download.geofabrik.de/south-america/brazil/sudeste/sudeste-latest.osm.pbf',
 'Brasília': 'https://download.geofabrik.de/south-america/brazil/centro-oeste/centro-oeste-latest.osm.pbf',
 'Buenos Aires': 'https://download.geofabrik.de/south-america/argentina/argentina-latest.osm.pbf',
 'Santiago': 'https://download.geofabrik.de/south-america/chile/chile-latest.osm.pbf',
 'Lima': 'https://download.geofabrik.de/south-america/peru/peru-latest.osm.pbf',
 'Bogotá': 'https://download.geofabrik.de/south-america/colombia/colombia-latest.osm.pbf',
 'Bucaramanga': 'https://download.geofabrik.de/south-america/colombia/colombia-latest.osm.pbf',
 'Quito': 'https://download.geofabrik.de/south-america/ecuador/ecuador-latest.osm.pbf',
 'Sydney': 'https://download.geofabrik.de/australia-oceania/australia/new-south-wales/new-south-wales-latest.osm.pbf',
 'Melbourne': 'https://download.geofabrik.de/australia-oceania/australia/victoria/victoria-latest.osm.pbf',
 'Perth': 'https://download.geofabrik.de/australia-oceania/australia/western-australia/western-australia-latest.osm.pbf',
 'Canberra': 'https://download.geofabrik.de/australia-oceania/australia/new-south-wales/new-south-wales-latest.osm.pbf',
 'Wellington': 'https://download.geofabrik.de/australia-oceania/new-zealand/new-zealand-latest.osm.pbf'})


def survey(city):
    coverage = OUT / 'coverage' / city
    summary = coverage / 'city_candidate_counts.csv'
    if summary.is_file():
        return summary
    if not MOUNT.is_mount() or shutil.disk_usage(MOUNT).free < 1024**3:
        return None
    lat, lon = CITIES[city]
    code = ('import survey_mapillary_cn_us as survey; '
            f'survey.CITIES = {[(city, '', lat, lon)]!r}; survey.main()')
    try:
        result = subprocess.run([sys.executable, '-u', '-c', code, '--radius', '10',
                                 '--output-dir', str(coverage)], cwd=CODE, timeout=1800)
    except subprocess.TimeoutExpired:
        return None
    return summary if result.returncode == 0 and summary.is_file() else None


def prepare_extract(city):
    extract = EXTRACTS.get(city)
    road_file = FORMAL / 'roads' / f'{city}_roads.json'
    if not extract or road_file.is_file():
        return
    if not MOUNT.is_mount() or shutil.disk_usage(MOUNT).free < 3 * 1024**3:
        return
    pbf = road_file.with_suffix('.part.osm.pbf')
    try:
        subprocess.run(['curl', '-fLsS', '--retry', '1', '--max-time', '1200',
                        '--max-filesize', str(1536 * 1024**2),
                        extract if extract.startswith('https://') else f'https://download.geofabrik.de/{extract}-latest.osm.pbf',
                        '-o', str(pbf)], check=True)
        subprocess.run(['/tmp/guvp-road-venv/bin/python', str(CODE/'extract_global80_roads.py'),
                        str(pbf), str(road_file), *map(str, CITIES[city])], check=True,
                       timeout=300)
    except (subprocess.SubprocessError, OSError):
        print(f'{city}: regional road extract unavailable', flush=True)
    finally:
        pbf.unlink(missing_ok=True)


def main():
    if not MOUNT.is_mount():
        raise SystemExit('Archive disk is not mounted')
    completed = Counter()
    with (FORMAL / 'download_audit.csv').open(newline='', encoding='utf-8') as source:
        for row in csv.DictReader(source):
            if row['status'] == 'downloaded' and (FORMAL / row['path']).is_file():
                completed[row['city']] += 1
    order = PRIORITY + [city for city in CITIES if city not in PRIORITY]
    cities = [city for city in order if completed[city] < 250]
    shutil.copyfile(CODE/'global80_city_roster.csv', FORMAL/'city_roster.csv')
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {city: pool.submit(survey, city) for city in cities}
        report = FORMAL/'coverage_preflight.csv'
        fields = ['city', 'source', 'status', 'radius_km', 'candidate_sequences', 'occupied_grids', 'failed_tiles']
        with report.open(newline='', encoding='utf-8') as source:
            known = {row['city']: row for row in csv.DictReader(source)}
        for city in cities:
            summary = futures[city].result()
            if summary:
                with summary.open(newline='', encoding='utf-8') as source:
                    row = next(csv.DictReader(source))
                known[city] = dict(city=city, source='Mapillary',
                    status='live_partial' if int(row['tiles_failed']) else 'live_complete',
                    radius_km=10, candidate_sequences=row['unique_sequences'],
                    occupied_grids=row['occupied_grid_cells'], failed_tiles=row['tiles_failed'])
            else:
                known[city] = dict(city=city, source='Mapillary', status='query_failed', radius_km=10)
            temp = report.with_suffix('.tmp')
            with temp.open('w', newline='', encoding='utf-8') as target:
                writer = csv.DictWriter(target, fields)
                writer.writeheader()
                writer.writerows(known.values())
            temp.replace(report)
            if not summary and city != 'Beijing':
                continue
            if summary and int(row['unique_sequences']) < 250:
                print(f'{city}: fewer than 250 Mapillary candidate sequences; alternate source needed', flush=True)
                continue
            prepare_extract(city)
            road_file = FORMAL / 'roads' / f'{city}_roads.json'
            if not road_file.is_file():
                print(f'{city}: road snapshot unavailable; deferred during Overpass throttling', flush=True)
                continue
            print(f'{city}: starting formal download pass', flush=True)
            result = subprocess.run([sys.executable, '-u', str(CODE/'download_global80_pilot.py'),
                                     '--target', '250', '--cities', city])
            if result.returncode:
                print(f'{city}: download exited with status {result.returncode}', flush=True)


if __name__ == '__main__':
    main()
