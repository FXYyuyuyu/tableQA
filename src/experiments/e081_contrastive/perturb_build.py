#!/usr/bin/env python3
"""e081 step 24a: build SELF-GENERATED perturbed database instances.

The execution signature comes from running on ONE database. The A-class (28 turns, 2.33pp) is
exactly the set where candidates agree on the dev DB but differ under the test-suite - i.e. only
more DATA INSTANCES can separate them. Building our own perturbations is legitimate: a deterministic
transform of the database the system already has at deploy time; no gold, and NOT the evaluator's
test-suite DBs.

  P_dup : every row duplicated      -> exposes DISTINCT / multiplicity / spurious-join sensitivity
  P_sub : deterministic 50% subsample -> exposes filter / join-path sensitivity
Large tables are capped first so both instances stay fast.
"""
import os, sqlite3, shutil, sys

SRC = 'data/sparc/database'
OUT = os.environ.get('POUT', '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/'
                             'a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/perturb')
CAP = 1500
DBS = ['battle_death', 'car_1', 'concert_singer', 'course_teach', 'cre_Doc_Template_Mgt',
       'dog_kennels', 'employee_hire_evaluation', 'flight_2', 'museum_visit', 'network_1',
       'orchestra', 'pets_1', 'poker_player', 'real_estate_properties', 'singer',
       'student_transcripts_tracking', 'tvshow', 'voter_1', 'world_1', 'wta_1']


def tables(con):
    return [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]


def build(db, mode):
    d = os.path.join(OUT, mode, db)
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, db + '.sqlite')
    shutil.copyfile(os.path.join(SRC, db, db + '.sqlite'), dst)
    con = sqlite3.connect(dst)
    con.text_factory = lambda b: b.decode(errors='ignore') if isinstance(b, bytes) else b
    try:
        con.execute('PRAGMA foreign_keys=OFF')
        for t in tables(con):
            q = f'"{t}"'
            try:
                n = con.execute(f'SELECT COUNT(*) FROM {q}').fetchone()[0]
            except Exception:
                continue
            if n > CAP:                       # cap first so both instances stay fast
                try:
                    con.execute(f'DELETE FROM {q} WHERE rowid NOT IN '
                                f'(SELECT rowid FROM {q} LIMIT {CAP})')
                except Exception:
                    pass
            try:
                if mode == 'dup':
                    # a plain INSERT..SELECT violates PK/UNIQUE, so rebuild the table WITHOUT
                    # constraints first (CREATE TABLE AS SELECT drops them), then duplicate.
                    con.execute(f'CREATE TABLE "__tmp" AS SELECT * FROM {q}')
                    con.execute(f'INSERT INTO "__tmp" SELECT * FROM "__tmp"')
                    con.execute(f'DROP TABLE {q}')
                    con.execute(f'ALTER TABLE "__tmp" RENAME TO {q}')
                elif mode == 'sub':            # deterministic half A (odd rowids kept)
                    con.execute(f'DELETE FROM {q} WHERE rowid % 2 = 0')
                else:                          # 'subb': complementary half B (even rowids kept)
                    con.execute(f'DELETE FROM {q} WHERE rowid % 2 = 1')
            except Exception:
                try: con.execute('DROP TABLE IF EXISTS "__tmp"')
                except Exception: pass
        con.commit()
    finally:
        con.close()
    return dst


if __name__ == '__main__':
    for mode in ('dup', 'sub', 'subb'):
        for db in DBS:
            p = build(db, mode)
            print(f'  {mode:4s} {db:30s} {os.path.getsize(p)/1024:8.0f} KB', flush=True)
    print('PERTURB_BUILD_DONE')
