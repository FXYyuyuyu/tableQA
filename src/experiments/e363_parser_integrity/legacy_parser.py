"""Response -> SQL extraction. coe_postprocess is a faithful port of legacy main.postprocess
(same anchor / fence / operator normalisation / '.*' cleanup / validity truncation), with the
implicit globals made explicit so it is testable. structured_postprocess reads the labelled
"SQL:" line from the e002 structured plan, then shares the same normalisation tail."""
import os
import re


def _is_valid(sql, db_path):
    from mtsql.common import bootstrap_paths
    bootstrap_paths()
    from eval.evaluation import isValidSQL       # legacy evaluator's syntax check (frozen)
    try:
        return isValidSQL(sql, db_path)
    except Exception:
        return False


def _normalize_and_truncate(original_sql, valid_db_path):
    """Shared tail: operator/join normalisation, '.*' alias cleanup, trailing-garbage truncation."""
    original_sql = ' '.join(original_sql.replace('==', '=').replace('<>', '!=').strip(';').split())
    original_sql = original_sql.replace('INNER JOIN', 'JOIN').replace('inner join', 'join')
    original_sql = original_sql.replace('LEFT JOIN', 'JOIN').replace('left join', 'join')
    while True:
        i = original_sql.find('.*')
        if i < 0:
            break
        while i >= 0 and original_sql[i] not in [' ', '(']:
            original_sql = original_sql[:i] + original_sql[i + 1:]
            i -= 1
    sql = original_sql
    if os.path.exists(valid_db_path):
        while len(sql) > 0 and not _is_valid(sql, valid_db_path):
            sql = ' '.join(sql.split()[:-1])
    return sql if len(sql) > 0 else original_sql


def parse_decision(response):
    """e008b: extract (decision, edits_block) from the v2 structured output.
    decision: 'inherit' | 'scratch' | None (label missing -> caller treats as scratch).
    edits_block: raw lines between EDITS: and the next label (PROJECTION:/SQL:)."""
    if not response:
        return None, ''
    m = re.search(r'(?im)^\s*DECISION\s*:\s*(inherit|scratch)', response)
    decision = m.group(1).lower() if m else None
    edits = ''
    me = re.search(r'(?ims)^\s*EDITS\s*:\s*\n(.*?)(?=^\s*(?:PROJECTION|SQL)\s*:)', response)
    if me:
        edits = me.group(1)
    return decision, edits


_LABEL = re.compile(r'^\s*[A-Z][A-Z \-]{1,30}:')


def extract_sql_block(text):
    """e256 解析稳健化(模型无关):取最后一个 SQL: 标签(可在行中)之后的 SQL,允许跨多行(到空行或下一个大写标签行为止);
    无标签时取最后一段以 SELECT/WITH 开头的多行块。去 ``` 围栏与末尾分号。找不到返回 ''。"""
    t = (text or '').replace('```sql', '\n').replace('```', '\n')
    lines = t.splitlines()
    start = None
    for i in range(len(lines) - 1, -1, -1):
        ms = list(re.finditer(r'(?i)\bSQL\s*:\s*', lines[i]))
        for m in reversed(ms):
            rest = lines[i][m.end():].strip()
            if re.match(r'(?i)(SELECT|WITH)\b', rest) or (not rest and i + 1 < len(lines) and re.match(r'(?i)\s*(SELECT|WITH)\b', lines[i + 1])):
                start = (i, rest); break
        if start: break
    if start is None:
        for i in range(len(lines) - 1, -1, -1):
            if re.match(r'(?i)\s*(SELECT|WITH)\b', lines[i]):
                start = (i, lines[i].strip()); break
    if start is None: return ''
    i, first = start; parts = [first]
    for l in lines[i + 1:]:
        if not l.strip() or _LABEL.match(l): break
        cont = (re.match(r'(?i)\s*(FROM|WHERE|JOIN|INNER|LEFT|RIGHT|CROSS|NATURAL|ON|AND|OR|NOT|GROUP|ORDER|HAVING|LIMIT|OFFSET|UNION|INTERSECT|EXCEPT|SELECT|WITH|AS|CASE|WHEN|THEN|ELSE|END|IN|EXISTS|BETWEEN|LIKE|IS|DESC|ASC)\b', l)
                or re.match(r'\s*[(),*=<>!+\-/|]', l) or l[:1] in ' \t' or parts[-1].rstrip().endswith((',', '(')))
        if not cont: break
        parts.append(l.strip())
    return ' '.join(' '.join(parts).split()).strip().rstrip(';').strip()


def structured_postprocess(response, valid_db_path):
    """Extract the SQL from the labelled structured plan: prefer the 'SQL:' line, else the last
    line / substring starting with SELECT. Then apply the shared normalisation tail."""
    if not response:
        return ''
    # strip Qwen3 <think>...</think> reasoning (may contain SELECTs) before parsing the final plan
    response = re.sub(r'(?is)<think>.*?</think>', '', response)
    response = re.sub(r'(?is)^.*</think>', '', response)   # unclosed/truncated think -> keep tail
    sql = extract_sql_block(response)                    # e256:多行 SQL / 行内 SQL: / 无标签 SELECT 块
    if not sql.upper().startswith(('SELECT', 'WITH')):
        # fallback: last line starting with SELECT, else last SELECT substring
        for line in reversed(response.splitlines()):
            s = line.strip().strip('`').strip()
            if s.upper().startswith('SELECT'):
                sql = s
                break
        else:
            i = response.upper().rfind('SELECT')
            sql = response[i:] if i >= 0 else ''
    fence = sql.find('```')
    if fence >= 0:
        sql = sql[:fence]
    return _normalize_and_truncate(sql, valid_db_path)


def coe_postprocess(response, static, valid_db_path):
    """static: number of few-shot dialogs (anchor 'So SQL {static+1}-'). valid_db_path: sqlite
    used for the trailing-garbage truncation check (legacy used the TESTSUITE db here)."""
    if not response:
        return ''
    anchor = response.find(f'So SQL {static + 1}-')
    if anchor >= 0:
        response = response[anchor:]
    start = response.find('SELECT')
    if start < 0:
        start = max(response.find('select'), 0)
    original_sql = response[start:]
    fence = original_sql.find('```')
    if fence >= 0:
        original_sql = original_sql[:fence]
    original_sql = ' '.join(original_sql.replace('==', '=').replace('<>', '!=').strip(';').split())
    original_sql = original_sql.replace('INNER JOIN', 'JOIN').replace('inner join', 'join')
    original_sql = original_sql.replace('LEFT JOIN', 'JOIN').replace('left join', 'join')
    while True:                                   # strip alias garbage glued to '.*' (legacy quirk)
        i = original_sql.find('.*')
        if i < 0:
            break
        while i >= 0 and original_sql[i] not in [' ', '(']:
            original_sql = original_sql[:i] + original_sql[i + 1:]
            i -= 1
    sql = original_sql
    if os.path.exists(valid_db_path):
        while len(sql) > 0 and not _is_valid(sql, valid_db_path):
            sql = ' '.join(sql.split()[:-1])      # drop trailing tokens until it parses
    return sql if len(sql) > 0 else original_sql
