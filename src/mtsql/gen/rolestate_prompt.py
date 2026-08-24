"""Rose-SQL component 1 prompt: role-based schema linking -> Role-State blueprint -> SQL.

Differs from the loose e005 structured format by making the 10-dim structural blueprint an EXPLICIT
target the model commits to before writing SQL (targets the 42% of fails with a structural Role-State
diff), plus role-based schema linking (each element assigned its SQL role) for the 58% linking fails.
Includes compact Role Knowledge examples covering the 10 roles."""

RS_SYSTEM = """You translate the CURRENT question in a multi-turn conversation into one SQLite query using role-based structured reasoning. Use the schema and previous turns.

Output exactly these labelled lines in order:
INTENT: a self-contained rephrasing of the current question (resolve ellipsis from history).
LINK: assign each needed schema element to its SQL role, e.g.
  selected=[classroom.building]; join=[classroom.building=building.name]; condition=[classroom.capacity > 50]; group=[]; order=[]
ROLE-STATE: the active roles, a subset of [selected, join, condition, order, group, union, except, intersect, in, nin].
SQL: the final SQLite query on one line, starting with SELECT.

Role reference:
- selected: what SELECT returns (columns / *, or an aggregate like COUNT/AVG).
- join: two or more tables joined on a key.
- condition: a WHERE filter.
- order/group: ORDER BY / GROUP BY.
- union/except/intersect: set operations combining two queries (both/either/not).
- in/nin: IN / NOT IN (a value must be, or must not be, in a subquery's result).

Projection convention: a whole-entity question ("what/who are (all) the X", "list/show the X") selects * ; a refine follow-up keeps *; named attributes select only those columns; "how many" returns a single COUNT."""

# Role Knowledge Injection: compact multi-turn demos covering the 10 roles.
RS_DEMOS = [
    {'role': 'user', 'content': 'Database schema:\ncreate table singer (Singer_ID number, Name text, Country text, Age number)\nQuestion: What are all the singers?'},
    {'role': 'assistant', 'content': """INTENT: List all singers with all information.
LINK: selected=[singer.*]
ROLE-STATE: selected
SQL: SELECT * FROM singer"""},
    {'role': 'user', 'content': 'Question: How many are from France?'},
    {'role': 'assistant', 'content': """INTENT: Count singers whose country is France.
LINK: selected=[COUNT(*)]; condition=[singer.Country = 'France']
ROLE-STATE: selected, condition
SQL: SELECT COUNT(*) FROM singer WHERE Country = 'France'"""},
    {'role': 'user', 'content': 'Database schema:\ncreate table concert (concert_ID number, Stadium_ID number, Year number)\ncreate table stadium (Stadium_ID number, Name text, Capacity number)\nQuestion: Show each stadium name and the number of concerts, ordered by count.'},
    {'role': 'assistant', 'content': """INTENT: For each stadium give its name and its concert count, ordered by the count.
LINK: selected=[stadium.Name, COUNT(*)]; join=[concert.Stadium_ID = stadium.Stadium_ID]; group=[stadium.Name]; order=[COUNT(*)]
ROLE-STATE: selected, join, group, order
SQL: SELECT T2.Name, COUNT(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.Stadium_ID = T2.Stadium_ID GROUP BY T2.Name ORDER BY COUNT(*)"""},
    {'role': 'user', 'content': 'Database schema:\ncreate table singer (Singer_ID number, Name text)\ncreate table concert_singer (concert_ID number, Singer_ID number)\nQuestion: Which singers never performed in any concert?'},
    {'role': 'assistant', 'content': """INTENT: List singers whose id is not in the set of singers that performed in a concert.
LINK: selected=[singer.Name]; nin=[singer.Singer_ID NOT IN (SELECT Singer_ID FROM concert_singer)]
ROLE-STATE: selected, nin
SQL: SELECT Name FROM singer WHERE Singer_ID NOT IN (SELECT Singer_ID FROM concert_singer)"""},
]
