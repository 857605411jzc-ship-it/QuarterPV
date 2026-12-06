"""Check released files against the SHA-256 values in the review manifest."""
import argparse
import hashlib
import re
from pathlib import Path


def records(manifest):
    known = set()
    releaseCount = 0
    for number, line in enumerate(manifest.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not re.match(r'^\s*SHA256(?:\s|$)', line):
            continue
        match = re.fullmatch(r'SHA256  ([0-9A-Fa-f]{64}|SELF)  (release|review|owner)/(.+)', line)
        if not match:
            raise ValueError(f'Invalid checksum record at line {number}.')
        digest, group, name = match.groups()
        if digest == 'SELF' and (group, name) != ('review', 'Audit_Manifest_And_Purity_Check.txt'):
            raise ValueError(f'Invalid checksum record at line {number}.')
        pieces = name.split('/')
        for part in pieces:
            if (part in ('', '.', '..') or part != part.strip() or part.endswith('.')
                    or re.search(r'[\x00-\x1f<>:"\\|?*]', part)
                    or re.fullmatch(r'(?i:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]|CONIN\$|CONOUT\$)(?:\..*)?', part)):
                raise ValueError(f'Invalid relative path at line {number}.')
        if group != 'release' and len(pieces) != 1:
            raise ValueError(f'Expected a single filename at line {number}.')
        key = (group, name.casefold())
        if key in known:
            raise ValueError(f'Duplicate checksum record at line {number}.')
        known.add(key)
        if group == 'release':
            releaseCount += 1
        yield group, name, digest.lower()
    if not releaseCount:
        raise ValueError('The manifest contains no release records.')


def digestOf(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(manifest, release, review=None):
    groups = {'release': release.resolve()}
    if review is not None:
        if not review.is_dir():
            raise ValueError('The review directory does not exist.')
        groups.update(review=review.resolve(), owner=review.resolve())
    count = 0
    for group, name, expected in records(manifest):
        if group not in groups or (group == 'review' and name == 'Audit_Manifest_And_Purity_Check.txt'):
            continue
        base = groups[group]
        path = base / name
        if not path.resolve().is_relative_to(base):
            raise ValueError(f'Path outside the selected directory: {group}/{name}')
        if group == 'owner' and not path.exists() and not path.is_symlink():
            continue
        if not path.is_file():
            raise ValueError(f'Missing file: {group}/{name}')
        if digestOf(path) != expected:
            raise ValueError(f'Checksum differs: {group}/{name}')
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='Path to the review manifest.')
    parser.add_argument('--review', type=Path, help='Directory holding the review files and optional archive.')
    options = parser.parse_args()
    try:
        count = verify(options.manifest, Path(__file__).resolve().parent, options.review)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')
    print(f'Files verified: {count}')


if __name__ == '__main__':
    main()
