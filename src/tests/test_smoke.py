"""Import + unit smoke (no API). Run:  python src/tests/test_smoke.py"""
import os
import sys

# src/tests/ -> add src/ so `import mtsql` works; repo-root paths come from mtsql.common.REPO_ROOT
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mtsql.common import db_path
from mtsql.data.loader import load_dialogues
from mtsql.execution import executor
from mtsql.gen.parser import coe_postprocess
from mtsql.state import sql_state


def test_loader():
    dev = load_dialogues('sparc', 'dev')
    assert len(dev) == 422 and dev[0]['interaction'][0]['utterance']
    print(f'loader ok: {len(dev)} dialogs')


def test_executor():
    p = db_path('sparc', 'flight_2')
    r = executor.run('SELECT * FROM airlines', p)
    assert r.status == 'ok' and r.n_rows > 0
    r2 = executor.run('SELECT nonexistent FROM airlines', p)
    assert r2.status == 'error'
    print(f'executor ok: {r.n_rows} rows, error path ok')


def test_parser():
    resp = ("Let's think step by step.\n\nSQL 17-1 can be written directly.\n\n"
            "So SQL 17-1 is:\n\nSELECT * FROM airlines```")
    sql = coe_postprocess(resp, 16, db_path('sparc', 'flight_2', testsuite=True))
    assert sql == 'SELECT * FROM airlines', sql
    print(f'parser ok: {sql!r}')


def test_sql_state():
    st = sql_state.extract("SELECT COUNT(*) FROM flights JOIN airlines ON flights.Airline = "
                           "airlines.uid WHERE airlines.Airline = 'JetBlue Airways' LIMIT 1")
    assert st.parsed and st.agg == 'COUNT' and 'flights' in st.tables and st.limit
    assert ('airline', 'eq', 'JetBlue Airways') in st.predicates
    print(f'sql_state ok: {st.tables} agg={st.agg}')


if __name__ == '__main__':
    test_loader(); test_executor(); test_parser(); test_sql_state()
    print('ALL SMOKE TESTS PASSED')
