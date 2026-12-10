#!/usr/bin/env python3
"""为新基座模型生成部署池 8 条链的配置:src/runs/<M>_<链>/config.yaml(只改 run_name / model / base_url)。用法:make_cfgs.py <M> <服务名>"""
import os, re, sys
M, NAME = sys.argv[1], sys.argv[2]
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
for i, c in enumerate(CH):
    s = open(f'src/runs/{c}/config.yaml').read()
    s = re.sub(r'(?m)^run_name: .*$', f'run_name: {M}_{c}', s)
    s = re.sub(r'(?m)^model: .*$', f'model: {NAME}', s)
    port = int(os.environ['SINGLE_PORT']) if os.environ.get('SINGLE_PORT') else 8017 + i % 2   # e256:张量并行单实例时全部指向一个端口
    s = re.sub(r'(?m)^base_url: .*$', f'base_url: http://localhost:{port}/v1', s)
    if 'asm_exec_fallback' not in s: s += '\nasm_exec_fallback: true\n'   # e256:新模型部署统一开启
    os.makedirs(f'src/runs/{M}_{c}', exist_ok=True)
    open(f'src/runs/{M}_{c}/config.yaml', 'w').write(s)
    print(f'{M}_{c}')
