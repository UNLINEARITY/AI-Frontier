"""Rehearse the reader image split offline without changing Pages or any repository.

Read local packages and built TFDs. Only the ignored .cache/asset-rehearsal tree
receives copies. No network, publishing, deletion or license decisions.
"""
import gzip
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile(rb'\.\./\.\./(assets/textfold-images/[\w.-]+/[\w.-]+/[\w.-]+\.webp)')


def simulate(root, site, output):
    records = json.loads((root / 'reader-content/index.json').read_text())['reports']
    routes, objects, referenced = {}, {}, set()
    for record in records:
        for asset in record['images']:
            path = (root / asset['path']).resolve()
            if not path.is_relative_to((root / 'reader-content').resolve()):
                raise ValueError(asset['path'])
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if asset['sha256'] != digest:
                raise ValueError(f'Checksum mismatch: {path}')
            key = f'objects/sha256/{digest[:2]}/{digest}.webp'
            route = asset['site_path']
            if routes.setdefault(route, key) != key:
                raise ValueError(f'Conflicting image route: {route}')
            if key not in objects:
                dest = output / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                    raise ValueError(f'Failed copy: {key}')
                objects[key] = len(data)
    total = 0
    for record in records:
        vendor, slug = record['id'].split(':')
        if not re.fullmatch(r'[a-z0-9_-]+:[a-z0-9_-]+', record['id']):
            raise ValueError(record['id'])
        rel = Path('fold') / vendor / (slug + '.tfd')
        raw = gzip.decompress((site / rel).read_bytes())
        def route_image(match):
            route = match[1].decode()
            referenced.add(route)
            return b'../../' + routes[route].encode()
        updated = PATTERN.sub(route_image, raw)
        if b'../../assets/textfold-images/' in updated:
            raise ValueError(f'Unresolved image: {rel}')
        json.loads(updated)
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(gzip.compress(updated, mtime=0))
        total += target.stat().st_size
    result = dict(readers=len(records), routes=len(routes), referenced=len(referenced),
                  unreferenced=sorted(routes.keys() - referenced), objects=len(objects),
                  object_bytes=sum(objects.values()), payload_bytes=total)
    (output / 'routes.json').write_text(json.dumps(routes, indent=2))
    (output / 'summary.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    summary = simulate(ROOT, ROOT / '.cache/pages', ROOT / '.cache/asset-rehearsal')
    print({k: len(v) if isinstance(v, list) else v for k, v in summary.items()})
