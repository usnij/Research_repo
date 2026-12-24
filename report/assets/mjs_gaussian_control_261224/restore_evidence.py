"""Verify or restore the exact original files from the compact JSON bundles.

Python standard library only. No GPU, checkpoint, or external package required.
"""
from pathlib import Path
import argparse
import hashlib
import json


def decode(obj):
    if 'text' in obj:
        return obj['text'].encode('utf-8')
    f = obj['format']
    return (json.dumps(obj['json'], indent=f['indent'],
                       ensure_ascii=f['ensure_ascii'], sort_keys=f['sort_keys'])
            + f['newline']).encode('utf-8')


def iter_files(directory):
    index = json.loads((directory / 'evidence_index.json').read_text())
    for name in sorted({v['bundle'] for v in index['files'].values()}):
        bundle = json.loads((directory / name).read_text())
        for digest, obj in bundle['objects'].items():
            raw = decode(obj)
            assert hashlib.sha256(raw).hexdigest() == digest, (name, digest)
            assert len(raw) == obj['bytes'], (name, digest)
        for key, digest in bundle['files'].items():
            record = index['files'][key]
            assert record['bundle'] == name and record['sha256'] == digest, key
            raw = decode(bundle['objects'][digest])
            assert len(raw) == record['bytes'], key
            yield key, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Restore into this directory; omitted = verify only')
    parser.add_argument('--prefix', default='', help='Only restore paths starting with this prefix')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    count = selected = size = 0
    for key, raw in iter_files(root):
        count += 1
        if not key.startswith(args.prefix):
            continue
        selected += 1
        size += len(raw)
        if args.out:
            target = (args.out / key).resolve()
            assert target.is_relative_to(args.out.resolve()), key
            if target.exists() and target.read_bytes() != raw:
                raise FileExistsError(f'Refusing to replace different file: {target}')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
    print(json.dumps({'verified_paths': count, 'selected_paths': selected,
                      'selected_original_bytes': size, 'restored': bool(args.out)}, indent=2))


if __name__ == '__main__':
    main()
