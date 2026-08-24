"""Query-Frame generation (e028): the structured plan upgraded into a complete, typed, diffable
semantic frame — ONE IR for generation, detection, and repair.

Design grounded in measured error mechanisms (e028a):
  * per-condition `source: stated|inherited|assumed` — extra (wrong) predicates have only 25%
    textual support vs 58% for legitimate ones (gap 34pp): tagging forces the model to expose
    unjustified additions, the dominant error direction (over-constraining, ~35% of repairs);
  * explicit SCOPE + INHERIT slots — the inherit-vs-evolve decision (e026b's undecidable case)
    becomes a declared commitment repair demos can target;
  * frame comes AFTER think, as the visible reasoning scaffold (e012 blueprint-first died -5.6;
    e008b deterministic assembly died -13: the frame guides, the model still writes the SQL).
"""
from types import SimpleNamespace

from mtsql.common import bootstrap_paths

FRAME_SYSTEM = """You translate the CURRENT question in a multi-turn conversation into one SQLite query, using the database schema and the previous turns.

Commit your interpretation as a QUERY FRAME, then write the SQL. Emit exactly these labels once each:

ENTITY: what thing the returned rows are (the core table)
SCOPE: new | refine | reset   (refine = this turn narrows/extends the previous request; new = independent question)
NEED: whole-entity | attrs(<columns>) | quantity(count|sum|avg|max|min of <what>)
CONDITIONS: numbered; each as  #<i> <column> <op> <value> [source=stated|inherited|assumed]
  source: stated = said in the CURRENT question; inherited = carried from a previous turn and still applies; assumed = never said by the user. A condition you would mark "assumed" is almost always WRONG — drop it instead of writing it. Do not add conditions the user never asked for.
INHERIT: projection=keep|change ; conditions=keep(#..)/drop(#..)   (on refine turns, what carries over from the previous turn and what is dropped)
ORDER/GROUP: only if the question asks for ordering, top-N, or per-group results; else "none"
SQL: the final SQLite query on one line, starting with SELECT.

Projection convention: a whole-entity question ("what/which X are there?", "list/show the X") selects * ; a refine follow-up keeps the previous projection; a question naming specific attributes selects only those columns; "how many ..." returns a single COUNT."""

FRAME_DEMOS = [
    {'role': 'user', 'content': 'Database schema:\ncreate table singer (Singer_ID number, Name text, Country text, Age number)\nQuestion: What are all the singers?'},
    {'role': 'assistant', 'content': """ENTITY: singer
SCOPE: new
NEED: whole-entity
CONDITIONS: none
INHERIT: none (first turn)
ORDER/GROUP: none
SQL: SELECT * FROM singer"""},
    {'role': 'user', 'content': 'Question: Of these, which are from France?'},
    {'role': 'assistant', 'content': """ENTITY: singer
SCOPE: refine
NEED: whole-entity
CONDITIONS: #1 Country = 'France' [source=stated]
INHERIT: projection=keep ; conditions=none previous
ORDER/GROUP: none
SQL: SELECT * FROM singer WHERE Country = 'France'"""},
    {'role': 'user', 'content': 'Question: How many are there?'},
    {'role': 'assistant', 'content': """ENTITY: singer (count of)
SCOPE: refine
NEED: quantity(count of those singers)
CONDITIONS: #1 Country = 'France' [source=inherited]
INHERIT: projection=change (count) ; conditions=keep(#1)
ORDER/GROUP: none
SQL: SELECT COUNT(*) FROM singer WHERE Country = 'France'"""},
    {'role': 'user', 'content': 'Database schema:\ncreate table employee (Emp_ID number, Name text, Dept_ID number)\ncreate table department (Dept_ID number, Dept_Name text)\nQuestion: Show the names of employees in the Sales department.'},
    {'role': 'assistant', 'content': """ENTITY: employee
SCOPE: new
NEED: attrs(Name)
CONDITIONS: #1 department.Dept_Name = 'Sales' [source=stated]
INHERIT: none (first turn)
ORDER/GROUP: none
SQL: SELECT T1.Name FROM employee AS T1 JOIN department AS T2 ON T1.Dept_ID = T2.Dept_ID WHERE T2.Dept_Name = 'Sales'"""},
]


class FramePrompter:
    def __init__(self, cfg):
        bootstrap_paths()
        self._demos = FRAME_DEMOS if getattr(cfg, 'structured_demos', False) else []
        from util.prompt import PromptMaker
        from util.example import Example
        self._args = SimpleNamespace(
            dataset=cfg.dataset, api_doc=False, pf='eot', content=3, dca=False,
            db=4, shot_per_db=4, static=16, coe=True, seed=42,
            gpt=cfg.model, api_key=cfg.api_key, base_url=cfg.base_url,
            proj_conv=False, proj_conv_mode='full', log_path=cfg.run_dir)
        Example.configuration(cfg.dataset)
        self._pm = PromptMaker(self._args)
        self.static = 0

    def build(self, db_id, interaction):
        schema = self._pm.get_db_prompt(self._args, db_id)
        msgs = [{'role': 'system', 'content': FRAME_SYSTEM}] + list(self._demos) + \
               [{'role': 'user', 'content': 'Database schema:\n' + schema}]
        for k, turn in enumerate(interaction):
            if k < len(interaction) - 1:
                msgs.append({'role': 'user', 'content': f'Question: {turn["utterance"]}'})
                msgs.append({'role': 'assistant', 'content': turn.get('query', '')})
            else:
                msgs.append({'role': 'user', 'content': f'Question: {turn["utterance"]}'})
        return msgs
