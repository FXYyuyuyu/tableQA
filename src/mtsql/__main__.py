"""Entry point:  python -m mtsql --config configs/e001_m0_parity.yaml [--max_dialogs 3]"""
import argparse

from mtsql.common import bootstrap_paths
from mtsql.config import RunConfig


def main():
    bootstrap_paths()
    ap = argparse.ArgumentParser(prog='mtsql')
    ap.add_argument('--config', required=True, help='yaml config path')
    ap.add_argument('--max_dialogs', type=int, default=None, help='override: limit dev dialogs')
    ap.add_argument('--run_name', default=None, help='override: run output name')
    ap.add_argument('--history_source', default=None, choices=['predicted', 'gold'],
                    help='override: gold = teacher-forcing history (MTSQL-R1 default-table口径)')
    a = ap.parse_args()
    cfg = RunConfig.from_yaml(a.config, max_dialogs=a.max_dialogs, run_name=a.run_name,
                              history_source=a.history_source)
    from mtsql.pipeline.runner import run
    run(cfg)


if __name__ == '__main__':
    main()
