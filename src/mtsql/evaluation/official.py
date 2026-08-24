"""Official scoring via the frozen legacy evaluator (eval/), reported in BOTH口径 from day 1:
TS (testsuite multi-db — the paper-comparable number) and EX (single db). The EX-vs-TS mixup
cost us a week; never report one without labelling it."""
import os
import re

from mtsql.common import bootstrap_paths, dataset_dir


def _parse_im(dev_txt_path):
    """joint_all (IM) EM/EX = last column of the first exact-match/execution lines."""
    im_ex = im_em = None
    lines = open(dev_txt_path, encoding='utf-8').read().splitlines()
    for k, ln in enumerate(lines):
        s = ln.strip()
        if im_ex is None and s.startswith('execution') and 'EXECUTION' in ''.join(lines[max(0, k - 3):k]):
            toks = re.findall(r'[\d.]+', s)
            if toks:
                im_ex = float(toks[-1])
        if im_em is None and s.startswith('exact match'):
            toks = re.findall(r'[\d.]+', s)
            if toks:
                im_em = float(toks[-1])
    return im_em, im_ex


def evaluate(cfg, dev, pred_path):
    bootstrap_paths()
    from util.example import Example                     # legacy (frozen)
    Example.configuration(cfg.dataset)
    out = {}
    for tag, db_dir in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir(cfg.dataset), db_dir))
        rpt = os.path.join(cfg.run_dir, f'dev_{tag}.txt')
        qm_em, qm_exec = Example.evaluator.accuracy(pred_path, dev, rpt, etype='all')
        im_em, im_exec = _parse_im(rpt)
        out[tag] = {'qm_em': round(qm_em, 4), f'qm_{tag}': round(qm_exec, 4),
                    'im_em': im_em, f'im_{tag}': im_exec}
    return out
