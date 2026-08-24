"""Shared paths + tiny IO helpers. Deliberately small — domain helpers live in their domain
module, NOT here (a growing grab-bag util/ is how scripts/ became unmaintainable)."""
import json
import os
import sys

# repo root = two levels above src/mtsql/
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def bootstrap_paths():
    """Make both the package (src/) and the legacy repo root importable."""
    for p in (REPO_ROOT, os.path.join(REPO_ROOT, 'src')):
        if p not in sys.path:
            sys.path.insert(0, p)


def dataset_dir(dataset):
    return os.path.join(REPO_ROOT, 'data', dataset)


def db_path(dataset, db_id, testsuite=False):
    sub = 'database-testsuite' if testsuite else 'database'
    return os.path.join(dataset_dir(dataset), sub, db_id, db_id + '.sqlite')


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write_json(path, obj, indent=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
