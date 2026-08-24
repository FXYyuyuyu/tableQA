"""Plain generation = ablation of the STRUCTURED PLAN only. Keeps few-shot demos + think + snap;
removes the INTENT/OPERATION/LINK/PROJECTION scaffold. Demos are the SAME toy dialogs as the
structured mode but with SQL-only assistant turns, so the only变量 vs e017 is the plan format.
Isolates: is the structured plan output necessary on the think base? (cited: long CoT can propagate
intermediate errors.)"""
from types import SimpleNamespace

from mtsql.common import bootstrap_paths

PLAIN_SYSTEM = """You translate the CURRENT question in a multi-turn conversation into one SQLite query, using the database schema and the previous turns.

Resolve any ellipsis ("of these", "which one", "there") from the dialogue history. Follow this SELECT-projection convention: a whole-entity question ("what/who are (all) the X", "list/show the X") selects * ; a refine follow-up keeps the previous projection; a question naming specific attributes selects only those columns; "how many ..." returns a single COUNT.

Output ONLY the final SQLite query on one line, starting with SELECT. No explanation, no labels."""

# Same toy few-shot dialogs as structured mode, but assistant = SQL only (no plan scaffold).
PLAIN_DEMOS = [
    {'role': 'user', 'content': 'Database schema:\ncreate table singer (Singer_ID number, Name text, Country text, Age number)\nQuestion: What are all the singers?'},
    {'role': 'assistant', 'content': 'SELECT * FROM singer'},
    {'role': 'user', 'content': 'Question: Of these, which are from France?'},
    {'role': 'assistant', 'content': "SELECT * FROM singer WHERE Country = 'France'"},
    {'role': 'user', 'content': 'Question: How many are there?'},
    {'role': 'assistant', 'content': "SELECT COUNT(*) FROM singer WHERE Country = 'France'"},
    {'role': 'user', 'content': 'Database schema:\ncreate table employee (Emp_ID number, Name text, Dept_ID number)\ncreate table department (Dept_ID number, Dept_Name text)\nQuestion: Show the names of employees in the Sales department.'},
    {'role': 'assistant', 'content': "SELECT T1.Name FROM employee AS T1 JOIN department AS T2 ON T1.Dept_ID = T2.Dept_ID WHERE T2.Dept_Name = 'Sales'"},
]


class PlainPrompter:
    def __init__(self, cfg):
        bootstrap_paths()
        self._demos = PLAIN_DEMOS if getattr(cfg, 'structured_demos', False) else []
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
        msgs = [{'role': 'system', 'content': PLAIN_SYSTEM}] + list(self._demos) + \
               [{'role': 'user', 'content': 'Database schema:\n' + schema}]
        for k, turn in enumerate(interaction):
            if k < len(interaction) - 1:
                msgs.append({'role': 'user', 'content': f'Question: {turn["utterance"]}'})
                msgs.append({'role': 'assistant', 'content': turn.get('query', '')})
            else:
                msgs.append({'role': 'user', 'content': f'Question: {turn["utterance"]}'})
        return msgs
