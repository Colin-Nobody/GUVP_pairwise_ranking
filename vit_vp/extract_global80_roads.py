"""Extract local road geometries from an OpenStreetMap PBF snapshot."""
import argparse
import json
import math
from pathlib import Path

import osmium

ROAD_TYPES = {'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pbf', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('lat', type=float)
    parser.add_argument('lon', type=float)
    args = parser.parse_args()
    dy = 10.05 / 110.574
    dx = 10.05 / (111.320 * math.cos(math.radians(args.lat)))
    elements = []
    for way in osmium.FileProcessor(args.pbf).with_locations().with_filter(osmium.filter.EntityFilter(osmium.osm.WAY)):
        road = way.tags.get('highway')
        if road not in ROAD_TYPES:
            continue
        points = [{'lat': node.lat, 'lon': node.lon} for node in way.nodes if node.location.valid()]
        if len(points) != len(way.nodes) or not points:
            continue
        if not any(abs(p['lat'] - args.lat) <= dy and abs(p['lon'] - args.lon) <= dx for p in points):
            continue
        elements.append({'id': way.id, 'tags': {'highway': road}, 'geometry': points})
    if not elements:
        raise SystemExit('No usable road geometry')
    temp = args.output.with_suffix('.tmp')
    temp.write_text(json.dumps({'source': 'Geofabrik OSM regional extract', 'pbf': args.pbf.name,
                                'elements': elements}))
    temp.replace(args.output)
    print(f'{args.output.name}: {len(elements)} ways', flush=True)


if __name__ == '__main__':
    main()
