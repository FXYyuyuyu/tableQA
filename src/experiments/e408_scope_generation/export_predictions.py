"""Keep one benchmark prediction per line without changing literal values."""
from pathlib import Path

from run_generate import tree


def single_line(sql):
    if '\n' not in sql:
        return sql
    flat = ' '.join(sql.splitlines())
    assert tree(sql) is not None and tree(sql) == tree(flat), sql
    return flat


def write_submissions(folder, dataset, rows, submissions):
    for arm, queries in submissions.items():
        if not any('\n' in query for query in queries):
            continue
        parts = []
        previous = None
        for row, query in zip(rows, queries):
            if previous is not None and previous != row['did']:
                parts.append('')
            parts.append(single_line(query))
            previous = row['did']
        (folder / f'pred_{dataset}_{arm}.sql').write_text('\n'.join(parts) + '\n')
