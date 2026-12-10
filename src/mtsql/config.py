"""Run configuration: one small yaml per experiment (snapshotted into the run dir)."""
import os
from dataclasses import dataclass, field, asdict

import yaml

from mtsql.common import REPO_ROOT


@dataclass
class RunConfig:
    run_name: str = 'dev'
    dataset: str = 'sparc'                    # sparc | cosql
    split: str = 'dev'                        # dev | train (train: error mining; official eval skipped)
    model: str = 'deepseek-v4-pro'
    base_url: str = 'https://api.deepseek.com'
    api_key_env: str = 'DEEPSEEK_API_KEY'     # env var holding the key (never store keys in yaml)
    prompt_mode: str = 'coe_wrap'             # coe_wrap (legacy parity) | structured (M1)
    proj_conv: bool = False                   # H2 projection-convention rules
    proj_conv_mode: str = 'full'              # full | conservative (H2b, inferior — kept for ablation)
    value_snap: bool = False                  # e003 deterministic literal case-snap backstop
    structured_demos: bool = False            # e004 few-shot format demos for weak models
    bare: bool = False                        # e125: plain 模式下用最朴素系统提示(去掉投影约定等一切自加规则)
    multiplicity_rule: bool = False           # e007 2nd convention family: DEAD (-1.2pp), keep off
    history_mode: str = 'response'            # 'response' | 'state' (SQLState blocks) | 'nl_only'
                                              # (questions only) | 'exec' (SQL + what it returned)
    component_edit: bool = False              # e008b: binding DECISION/EDITS -> assembler realizes SQL
    slot_value: bool = False                  # L1 (e010): execution-grounded value-domain slot repair
    n_candidates: int = 1                     # e011: online within-turn K-candidate oracle probe
    cand_temperature: float = 0.8
    transition_k: int = 0                     # e008c': # train-gold transition examples to retrieve
    transition_iso: bool = False              # Rose-SQL C2: Role-State isomorphism filter on retrieval
    transition_reasoning: bool = False        # C: inject Role-State reasoning trace in retrieved demos
    transition_embed: bool = False            # Rose-SQL B: bge semantic Sim retrieval (vs token overlap)
    transition_hybrid: bool = False           # e059: BM25 lexical recall -> embedding rerank (hybrid)
    transition_bm25: bool = False             # e063: pure BM25 lexical ranking (no rerank)
    transition_derive: bool = False           # e060: render derivation trace (prev-SQL -> cur-SQL)
    transition_skeleton: bool = False         # e062 mechanism A: skeleton-only demos (no lexical)
    transition_turnaware: bool = False        # e065: turn-0 gets single-turn demos (no "Previous SQL")
    transition_prevq: bool = False            # e066: show Previous question in transition demos
    transition_firstop: str = ''                # e072-73: '' | 'hard' (bucket) | 'soft' (op bonus in ranking)
    transition_formbonus: float = 0.0         # e075: question-form bonus (projection-convention analogy)
    history_nothink: bool = False             # e079: strip <think> from carried history (keep structured block)
    history_think_visible: int = 0             # e136: 把历史 think 转成可见 REASONING 文本(-1=全量,N=尾部N字符)
    history_window: int = 0                   # e133: 只把最近 K 轮放进历史(0=全部)
    history_window_keep_q: bool = False        # e134: 窗口外的轮只保留问句(不给回复/SQL)
    history_nothink_keep_last: int = 0        # e130: 只抽掉"距今 > K 轮"的推理链(K=1 保留最近一轮完整回复)
    history_think_chars: int = 0              # e130: 历史里的推理链只保留尾部 N 字符(压缩而非删除)
    soft_shape: bool = False                  # e065: SOFT shape hint (norm not constraint) + retrieval
    rolestate: bool = False                   # Rose-SQL C1: role-based linking + Role-State blueprint
    query_plan: bool = False                  # e043: divide-and-conquer entity/relation/operation plan
    skeleton: bool = False                    # e053: skeleton-first (structure planning before fill)
    think: bool = False                       # Qwen3 long-chain reasoning (attacks 67% interpretation core)
    schema_mode: str = 'ddl'                  # ddl (legacy DDL + 3 scored rows) | mschema (e029: M-Schema)
    online_repair: bool = False               # e030: R1/R2 constraint repair BEFORE history commit
                                              # (post-hoc +0.58pp never touched the cascade, 2.75x)
    history_repair: bool = False              # e030b: ALSO patch the carried response's final SQL
                                              # line -> repairs become visible to downstream turns
    schema_prune: str = ''                     # e042 layer-B: '' off | 'oracle' (gold tables, ceiling) | 'heuristic'
    gen_mode: str = ''                         # e103 第二批生成范式(mtsql/gen/paradigms.py):'' 单次调用 |
    opsfirst_inventory: str = ''              # e175:gen_mode=opsfirst 的 SQL 成分清单(原材料 + 用法示例)文本路径
    chainrw_checklist: bool = False            # e135: 改写步先对上一轮 SQL 的部件逐项 KEEP/DROP
    chainrw_rwdemos: str = ''                  # e141: 改写示例库路径(train 挖掘 + gold 验证)
    chainrw_demos: bool = False                # e133: 链式改写时注入首轮池单轮检索示例
    chainrw_prev_sql: bool = False             # e132: 链式自足改写时是否附上一轮 SQL
                                              # 'evid' 锚定执行反馈 | 'link2' 模式链接前置 | 'plan2' 两步规划→SQL |
                                              # 'rewrite' 问题展开 | 'edit' 编辑式生成
    link_hint: bool = True                     # e103 link2:是否把链接出的列/取值作为提示附给生成步(False = 只剪枝子图)
    history_source: str = 'predicted'         # predicted (causal, deploy口径) | gold (teacher forcing,
                                              # 对标 MTSQL-R1 默认表口径; history = gold SQL rendered as plan)
    max_dialogs: int = 0                      # 0 = all dev dialogs
    dialog_ids: str = ''                      # e147: JSON 文件,划分内的对话下标子集(train 镜像集)
    retrieval_exclude_same_db: bool = False
    allin_one: bool = False                   # e147: 全合一提示(改写+最小编辑+计划指令,并附改写示例)
    allin_bank: str = ''                      # e147: 全合一提示使用的改写示例库   # e147: 检索示例排除与当前对话同库的条目(防 gold 泄漏)
    value_hints: bool = False                 # e160: 当前问句中出现的库内取值 → 表.列(确定性匹配,附在问句前)
    answer_shape: bool = False                # e160: 系统提示要求写 SQL 前先定答案形状(每行是什么/要哪些属性/列表或计数/排序条数)
    answer_shape_scope: str = 'all'           # e161: 'all' | 'followup'(首轮不加形状指令)
    shape_carry: bool = False                 # e171:追问轮在 COREF 后加 CARRY 行(逐维度决定继承上一轮答案形状)
    prev_shape_hint: bool = False             # e171b:追问轮在当前问句前附上一轮答案形状(AST 算出,作输入而非让模型生成)
    prev_shape_source: str = ''                # e172:上一轮形状取自池选答案的 json(键 = 库\x1f问句序列);空 = 用链自己的上一轮 SQL
    opfirst_catalog: str = 'src/experiments/e176_op_first/catalog.json'   # e176:gen_mode=opfirst 的 SQL 成分目录
    opfirst_cue: bool = False                 # e176-A1:OPS 每项后标出触发它的问句措辞(operation(objects) <- "words")
    opfirst_follow_v3: bool = False           # e176-A3:追问轮改为 B 式"确定整条查询"+ A2 追问触发短语(首轮与 A1 相同)
    opfirst_follow_catalog: str = 'src/experiments/e176_op_first/catalog_v2.json'   # e176-A3:追问触发短语来源
    opfirst_follow_v4: bool = False           # e177-A4:追问轮再加答案形状(聚合只用于排序/过滤时不入 SELECT)与继承提醒
    opfirst_fmt_v5: bool = False              # e178-A5:追问轮格式示例改为计数只用于排序、不入 SELECT
    opfirst_nl_follow: bool = False           # e178-A5i:追问轮不给上一轮操作与 SQL,只给此前问句
    chain_shape_fix: bool = False             # e178:写入历史前删去只用于排序/HAVING 的 SELECT 聚合(AST)
    opfirst_ref_only: bool = False            # e179-A6:继承提醒改为"上一轮 SQL 仅供写法参考,操作矛盾时重推"
    opfirst_prev_objects: bool = False        # e179-A6b:追问只给上一轮的表/连接/条件/列,不给 SQL 与操作序列
    opfirst_gate_pool: str = ''               # e179-A7:池内现役链逐轮答案 json;非空则按上一轮一致数在锚定 / 独立间切换
    opfirst_gate_theta: int = 2               # e179-A7:一致链数 ≥ θ 时给上一轮操作与 SQL(train 离线模拟选定)
    exec_feedback: bool = False              # e190:本链上一轮 报错/空/会被修复 时,本轮问句前加"上一轮 SQL + 执行结果"反馈(锚定时才加)
    value_hints_scope: str = 'all'            # e161: 'all' | 'first'(只在首轮附问句取值)
    lesson_bank: str = ''                   # e208:失败反思经验库(jsonl);非空则当前轮检索他库失败轮的 错误 / 教训 / 正确 SQL 作示例
    lesson_retr: str = 'lex'                  # e219:'lex' | 'own'(沿用链自身检索器)
    lesson_follow_bucket: bool = False        # e221:追问经验按转移类型(classify_op)分桶检索
    lesson_follow_random: bool = False        # e224 P:追问经验随机抽取(安慰剂对照)
    lesson_attach: str = ''                   # e224 B1:把失败反思挂到本链检索到的转移示例上(经验库路径)
    hist_result_preview: bool = False         # e224 H:追问轮给出上一轮 SQL 的执行结果预览(行数 / 列 / 前 3 行)
    edit_anchor: bool = False                # e335:edit 链给出此前每一轮的问句与 SQL,由模型先定锚点(ANCHOR:被修改的那一轮)再改写;默认 False = 只给上一轮 SQL
    schema_shuffle: bool = False             # e339:_flow / plan2 的 schema 视图按库固定种子打乱表序(M-Schema 时列序也打乱,MCS-SQL 式输入多样性)
    think_prefill: str = ''                  # e340:预填首轮 think 开头(只对开 think 的调用;一次调用)
    think_prefill_follow: str = ''           # e340:预填追问轮 think 开头
    flow_demos: int = 0                      # e335:linkfirst / subgoal 的检索示例数(按本范式格式由 gold SQL 反推字段;0 = 不给示例)
    flow_demos_first: bool = True            # e335 11-04:False = 条件化示例(首轮不给示例，只追问给)
    flow_demos_retr: str = 'lex'             # e335 11-04:追问示例检索 lex = 现役词面;ls / es = 词面 / bge 前 30 → 按本链上一轮 SQL 骨架重排(转移结构匹配)
    flow_demos_act: bool = False             # e335 11-04 晚：追问示例标注修改动作(由示例 gold 上一轮→本轮 AST 差分)+ 指令"先判断本轮动作，只参考动作一致的示例"
    flow_demos_maxtab: int = 0               # e335 11-04 晚：>0 时，本链上一轮 SQL 用表数 ≥ 此值则本轮不给示例(复杂 schema 门控);0 = 关
    plan_single_call: bool = False           # e318:gen_mode=plan2 时计划与 SQL 在同一次调用中依次输出(用户要求两步一次调用;默认 False = 原两次调用)
    demo_drop: str = ''                      # e330:检索示例池剔除集 JSON("问句\x1fgold" 规范键列表;首轮池与追问桶都生效)
    qfirst_variant: str = 'anchor'           # e327:gen_mode=qfirst 的程式 —— anchor(先读当前问句→自选承接轮/none→继承条件)| reldrv(关系重推导:行/列/成员规则)| plain(只换历史模板,无锚点步骤)
    exec_check: bool = False                 # e289:执行核对链(初稿确定性核对开火时让模型看报告后修改)
    schema_profile: bool = False             # e304:建表语句后附列画像(不同值数 / 唯一 / 类别取值 / 数值范围)
    synth_bank: str = ''                     # e288:目标库合成示例 jsonl(只用目标库生成)
    synth_k: int = 2                         # e288:每轮替换进的同库合成示例数
    same_db_oracle: str = ''                 # e285:上界 —— '' | 'dialog'(允许同库其他对话示例,去掉本对话问句与 gold)| 'strict'(再去近似重复问句)
    oracle_demos: str = ''                   # e284:上界实验示例表 {对话|轮: [示例]}(用 gold 选,只作上界)
    retrieval_partition: str = ''            # e272:'g/n' = 检索示例 / 经验库 / 改写示例只用 md5(库)%n == g 的 train 库
    first_skel_mode: str = 'jaccard'          # e266:'role' = Rose-SQL 式 Role-State 同构过滤(初版角色向量 = 示例 gold 角色向量)
    first_skel_twostage: bool = False         # e264:首轮 DAIL-SQL 式两阶段(初版 SQL 骨架重排检索示例后重生成)
    first_program: str = ''                   # e260:首轮检索示例附以 gold 为目标反推的六行程式(推理示范)文件
    base_shots: int = 0                       # e257:Rose-SQL 基线协议 —— 固定种子随机抽 k 段 train 对话作示例(纯文本模式)
    base_shots_seed: int = 0
    asm_exec_fallback: bool = False           # e256:组装 SQL 执行失败而模型 SQL 行可执行时,回退到模型 SQL(执行接地;新模型部署开启)
    oracle_op_hint: str = ''                  # e248 上界诊断:追问轮注入 gold 差分的操作类('op7')或成分变化('comp');泄漏 gold,只作上界
    transition_program: str = ''              # e246:追问转移示例附模型从正确 SQL 反推的六行程式(programs.jsonl)
    history_keep_fields: str = ''             # e244:历史中每轮只保留这些程式字段(逗号分隔,如 INTENT,SQL;空 = 全部)
    prev_hint_mode: str = 'note'              # e236:'note' 提示池的理解;'replace' 分歧时把历史中上一轮 SQL 行换成池的 SQL
    prev_hint_pool: str = ''                  # e236:池对上一轮的选中 SQL(jsonl:dialog_id/turn_id/sql);与本链上一轮结果不同时在追问提示中给出
    first_turn_only: bool = False             # e234:只跑每段对话的首轮(推理多样性探针)
    alt_style: str = ''                       # e234:altfirst 范式的推理方式 ra / pandas / manual
    transition_struct: float = 0.0            # e233:追问转移示例按本链上一轮 SQL 与示例上一轮 SQL 的结构形状一致度软重排(权重;0 = 关)
    lesson_ctx_keep: str = ''                 # e230:通过自验证的规则(jsonl,可含修订规则);全库取 top-k 后只注入其中通过者
    lesson_ctx_bank: str = ''                 # e226:追问专用反思库(关系 / 线索 / 规则),按上一问 + 本问 + 线索 + 上一轮 SQL 结构检索
    lesson_intent_follow: str = ''            # e222:追问轮两遍——第一遍的 INTENT 重述当作首轮问句检索该经验库,带教训重生成
    lesson_bank_follow: str = ''             # e218:追问轮专用经验库(lesson_scope=first 时生效)
    lesson_scope: str = 'all'                 # e215:'all' | 'first'(经验只在首轮注入)
    lesson_steps: bool = False               # e211:经验示例中加入 STEPS(正确解题步骤)
    lesson_k: int = 3                         # e208:检索条数
    max_tokens: int = 2000
    # Dialogs are independent (only turns within one are sequential via predicted history), so we
    # generate them concurrently. Serial runs pinned vllm at batch-size 1 = 10.9 s/turn while the
    # GPU idled; 16 workers -> 1.68 s/turn (6.5x) with per-request latency barely moving
    # (10.9->12.7s). Set 1 for bit-comparable reruns of pre-2026-07-14 serial results.
    n_workers: int = 16
    # coe_wrap: reuse a previous run's cached few-shot block (shot.bin) to avoid regenerating
    # edit reasons via API and to keep prompts comparable across runs
    reuse_shots_from: str = ''
    out_root: str = 'src/runs'                # run outputs live under src/ with the new code

    @property
    def run_dir(self):
        return os.path.join(REPO_ROOT, self.out_root, self.run_name)

    @property
    def api_key(self):
        return os.environ.get(self.api_key_env, '') or 'x'   # local vllm accepts any key

    @classmethod
    def from_yaml(cls, path, **overrides):
        with open(path, encoding='utf-8') as f:
            raw = yaml.safe_load(f) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        known = {f_.name for f_ in cls.__dataclass_fields__.values()}
        unknown = set(raw) - {f_ for f_ in known}
        if unknown:
            raise ValueError(f'unknown config keys: {unknown}')
        return cls(**raw)

    def snapshot(self):
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
            yaml.safe_dump(asdict(self), f, allow_unicode=True, sort_keys=False)
