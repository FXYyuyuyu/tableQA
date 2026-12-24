# PRESS-SQL 案例核验

对话编号沿用归档，从 0 开始。轮次从 1 开始。只给出实际可见前缀，整段结果另计。每条 SQL 后标出原库行数，TS 取自 e548b 的正式评分。

## CoSQL 的平票仲裁

cosql · cre_Doc_Template_Mgt · 对话 160 · 第 2 轮

两种解释都把模板编号绑定到 1，差异是只显示生效起点，还是同时显示起止日期。P1–P3 只返回起点，P4–P6 返回两列。公共链把两列写进自足问句并生成对应 SQL，打破 3∶3 平局。六链漏掉终止日期，加入仲裁后四轮全部通过。上一轮只统计模板总数，本例体现输出消歧，不能单独证明历史条件继承。

1. how many templates there

2. what is the date effective of template id 1

六链逐轮 TS 为 [1, 0, 1, 1]，PRESS-SQL 为 [1, 1, 1, 1]。

**前轮公共提交**

```sql
SELECT COUNT(*) FROM Templates
```

原库 1 行，前两行为 `[(20,)]`。

**竞争解释 1（3 票）**

```sql
SELECT Date_Effective_From FROM Templates WHERE Template_ID = 1
```

原库 1 行，前两行为 `[('2010-09-24 01:15:11',)]`。

**竞争解释 2（3 票）**

```sql
SELECT Date_Effective_From, Date_Effective_To FROM Templates WHERE Template_ID = 1
```

原库 1 行，前两行为 `[('2010-09-24 01:15:11', '1999-07-08 03:31:04')]`。

**公共链原始输出**

```text
SELF-CONTAINED: What are the Date_Effective_From and Date_Effective_To for template ID 1?
SQL: SELECT Date_Effective_From, Date_Effective_To FROM Templates WHERE Template_ID = 1
```

**六链提交**

```sql
SELECT Date_Effective_From FROM Templates WHERE Template_ID = 1
```

原库 1 行，前两行为 `[('2010-09-24 01:15:11',)]`。

**PRESS-SQL 提交**

```sql
SELECT Date_Effective_From, Date_Effective_To FROM Templates WHERE Template_ID = 1
```

原库 1 行，前两行为 `[('2010-09-24 01:15:11', '1999-07-08 03:31:04')]`。

**Gold SQL**

```sql
SELECT Date_Effective_From, Date_Effective_To FROM Templates where Template_ID = 1
```

原库 1 行，前两行为 `[('2010-09-24 01:15:11', '1999-07-08 03:31:04')]`。

## SParC 的字面量修复与扰动验证

sparc · battle_death · 对话 160 · 第 3 轮

第三轮要求对前两个战役集合取交集。P1、P2、P3、P5、P6 将原话 HMS Atlanta 对齐到库中 HMS Atalanta，结果从空集变成一行。P4 的交集两边重复同一条船，恰好在原库也得到相同战役。扰动实例能区分两种写法。这里验证了候选的可区分性，五个已修复槽本身已形成优势，不能归因为扰动单独改对。此轮未调用公共链。第二轮参考仍用 Atlanta，第三轮参考改用 Atalanta，所以只能作为单轮成功案例。

1. List the name and date of the battle that has lost the ship named 'Lettice'

2. Same for 'HMS Atlanta', please.

3. Can you intersect those?

六链逐轮 TS 为 [1, 0, 1]，PRESS-SQL 为 [1, 0, 1]。

**前轮公共提交**

```sql
SELECT T2.name, T2.date FROM ship AS T1 JOIN battle AS T2 ON T1.lost_in_battle = T2.id WHERE T1.name = 'HMS Atalanta'
```

原库 1 行，前两行为 `[('Siege of Constantinople', '1235')]`。

**P1 修复前**

```sql
SELECT T2.name, T2.date FROM ship AS T1 JOIN battle AS T2 ON T1.lost_in_battle = T2.id WHERE T1.name = 'Lettice' INTERSECT SELECT T2.name, T2.date FROM ship AS T1 JOIN battle AS T2 ON T1.lost_in_battle = T2.id WHERE T1.name = 'HMS Atlanta'
```

原库 0 行，前两行为 `[]`。

**P1 修复后**

```sql
SELECT T2.name, T2.date FROM ship AS T1 JOIN battle AS T2 ON T1.lost_in_battle = T2.id WHERE T1.name = 'Lettice' INTERSECT SELECT T2.name, T2.date FROM ship AS T1 JOIN battle AS T2 ON T1.lost_in_battle = T2.id WHERE T1.name = 'HMS Atalanta'
```

原库 1 行，前两行为 `[('Siege of Constantinople', '1235')]`。

**P4 的错误交集**

```sql
SELECT battle.name, battle.date FROM ship JOIN battle ON ship.lost_in_battle = battle.id WHERE ship.name = 'HMS Atalanta' INTERSECT SELECT battle.name, battle.date FROM ship JOIN battle ON ship.lost_in_battle = battle.id WHERE ship.name = 'HMS Atalanta'
```

原库 1 行，前两行为 `[('Siege of Constantinople', '1235')]`。

P4 与保留代表的执行签名不同的扰动实例编号（从 0 开始）为 [0, 1, 2, 3, 4, 5]。

**六链提交**

```sql
SELECT T2.name, T2.date FROM ship AS T1 JOIN battle AS T2 ON T1.lost_in_battle = T2.id WHERE T1.name = 'Lettice' INTERSECT SELECT T2.name, T2.date FROM ship AS T1 JOIN battle AS T2 ON T1.lost_in_battle = T2.id WHERE T1.name = 'HMS Atalanta'
```

原库 1 行，前两行为 `[('Siege of Constantinople', '1235')]`。

**PRESS-SQL 提交**

```sql
SELECT T2.name, T2.date FROM ship AS T1 JOIN battle AS T2 ON T1.lost_in_battle = T2.id WHERE T1.name = 'Lettice' INTERSECT SELECT T2.name, T2.date FROM ship AS T1 JOIN battle AS T2 ON T1.lost_in_battle = T2.id WHERE T1.name = 'HMS Atalanta'
```

原库 1 行，前两行为 `[('Siege of Constantinople', '1235')]`。

**Gold SQL**

```sql
SELECT T1.name , T1.date FROM battle AS T1 JOIN ship AS T2 ON T1.id = T2.lost_in_battle WHERE T2.name = 'Lettice' INTERSECT SELECT T1.name , T1.date FROM battle AS T1 JOIN ship AS T2 ON T1.id = T2.lost_in_battle WHERE T2.name = 'HMS Atalanta'
```

原库 1 行，前两行为 `[('Siege of Constantinople', '1235')]`。

## CoSQL 的仲裁误伤

cosql · course_teach · 对话 39 · 第 2 轮

P5 已经保留排课关系。公共链把 those courses 简化成数学课本身，去掉 course_arrange 后，两个排课记录被压成一个课程记录。原库中参考答案返回两行相同的 6 May，系统只返回一行。六链整段正确，仲裁后丢掉这一段。

1. Show the name of the teacher for the math course please?

2. What grades do they teach? | The   grades  of courses that the teachers for the math teach are 1 and 3 | What dates do those courses start?

六链逐轮 TS 为 [1, 1]，PRESS-SQL 为 [1, 0]。

**前轮公共提交**

```sql
SELECT T3.Name FROM course AS T1 JOIN course_arrange AS T2 ON T1.Course_ID = T2.Course_ID JOIN teacher AS T3 ON T2.Teacher_ID = T3.Teacher_ID WHERE T1.Course = 'Math'
```

原库 2 行，前两行为 `[('Kearsley Brown',), ('Vicente Carretero',)]`。

**竞争解释 1（2 票）**

```sql
SELECT course.Staring_Date FROM course JOIN course_arrange ON course.Course_ID = course_arrange.Course_ID WHERE course_arrange.Teacher_ID IN (SELECT Teacher_ID FROM course_arrange WHERE Course_ID = (SELECT Course_ID FROM course WHERE Course = 'Math'))
```

原库 2 行，前两行为 `[('6 May',), ('6 May',)]`。

**竞争解释 2（2 票）**

```sql
SELECT T2.Grade, T1.Staring_Date FROM course AS T1 JOIN course_arrange AS T2 ON T1.Course_ID = T2.Course_ID JOIN teacher AS T3 ON T2.Teacher_ID = T3.Teacher_ID WHERE T1.Course = 'Math'
```

原库 2 行，前两行为 `[(1, '6 May'), (3, '6 May')]`。

**公共链原始输出**

```text
SELF-CONTAINED: What is the starting date of the math course?
SQL: SELECT Staring_Date FROM course WHERE Course = 'Math'
```

**六链提交**

```sql
SELECT course.Staring_Date FROM course JOIN course_arrange ON course.Course_ID = course_arrange.Course_ID JOIN teacher ON course_arrange.Teacher_ID = teacher.Teacher_ID WHERE course.Course = 'Math'
```

原库 2 行，前两行为 `[('6 May',), ('6 May',)]`。

**PRESS-SQL 提交**

```sql
SELECT Staring_Date FROM course WHERE Course = 'Math'
```

原库 1 行，前两行为 `[('6 May',)]`。

**Gold SQL**

```sql
SELECT T2.Staring_Date FROM course_arrange AS T1 JOIN course AS T2 ON T1.Course_ID = T2.Course_ID where T2.Course = "Math"
```

原库 2 行，前两行为 `[('6 May',), ('6 May',)]`。

## SParC 的多轮仲裁备选

sparc · wta_1 · 对话 200 · 第 4 轮

第四轮的 also 要求交集，同时继承第三轮改为名字和国家代码的输出要求。自连接按两场赛事的胜场配对，产生 11 行。公共链采用两个成员条件，最终选择器提交与其结果一致的 INTERSECT，只有两行。公共链 SQL 与最终提交不同，四轮均通过。

1. How many players are there?

2. Which ones won in the tourney WTA Championships? Give their last name and birth date.

3. Give first name and country code instead.

4. Which ones also won in the Australian Open?

六链逐轮 TS 为 [1, 1, 1, 0]，PRESS-SQL 为 [1, 1, 1, 1]。

**前轮公共提交**

```sql
SELECT T2.first_name, T2.country_code FROM matches AS T1 JOIN players AS T2 ON T1.winner_id = T2.player_id WHERE T1.tourney_name = 'WTA Championships'
```

原库 12 行，前两行为 `[('Serena', 'USA'), ('Serena', 'USA')]`。

**竞争解释 1（2 票）**

```sql
SELECT T2.first_name, T2.country_code FROM matches AS T1 JOIN players AS T2 ON T1.winner_id = T2.player_id JOIN matches AS T3 ON T2.player_id = T3.winner_id WHERE T1.tourney_name = 'WTA Championships' AND T3.tourney_name = 'Australian Open'
```

原库 11 行，前两行为 `[('Serena', 'USA'), ('Serena', 'USA')]`。

**竞争解释 2（2 票）**

```sql
SELECT players.first_name, players.country_code FROM players JOIN matches ON players.player_id = matches.winner_id WHERE matches.tourney_name = 'WTA Championships' GROUP BY players.player_id INTERSECT SELECT players.first_name, players.country_code FROM players JOIN matches ON players.player_id = matches.winner_id WHERE matches.tourney_name = 'Australian Open' GROUP BY players.player_id
```

原库 2 行，前两行为 `[('Angelique', 'GER'), ('Serena', 'USA')]`。

**公共链原始输出**

```text
SELF-CONTAINED: Give the first name and country code of the players who won in both the WTA Championships and the Australian Open.
SQL: SELECT T2.first_name, T2.country_code FROM players AS T2 WHERE T2.player_id IN (SELECT winner_id FROM matches WHERE tourney_name = 'WTA Championships') AND T2.player_id IN (SELECT winner_id FROM matches WHERE tourney_name = 'Australian Open')
```

**六链提交**

```sql
SELECT T2.first_name, T2.country_code FROM matches AS T1 JOIN players AS T2 ON T1.winner_id = T2.player_id JOIN matches AS T3 ON T2.player_id = T3.winner_id WHERE T1.tourney_name = 'WTA Championships' AND T3.tourney_name = 'Australian Open'
```

原库 11 行，前两行为 `[('Serena', 'USA'), ('Serena', 'USA')]`。

**PRESS-SQL 提交**

```sql
SELECT T2.first_name, T2.country_code FROM matches AS T1 JOIN players AS T2 ON T1.winner_id = T2.player_id WHERE T1.tourney_name = 'WTA Championships' INTERSECT SELECT T2.first_name, T2.country_code FROM matches AS T1 JOIN players AS T2 ON T1.winner_id = T2.player_id WHERE T1.tourney_name = 'Australian Open'
```

原库 2 行，前两行为 `[('Angelique', 'GER'), ('Serena', 'USA')]`。

**Gold SQL**

```sql
SELECT T1.country_code , T1.first_name FROM players AS T1 JOIN matches AS T2 ON T1.player_id = T2.winner_id WHERE T2.tourney_name = 'WTA Championships' INTERSECT SELECT T1.country_code , T1.first_name FROM players AS T1 JOIN matches AS T2 ON T1.player_id = T2.winner_id WHERE T2.tourney_name = 'Australian Open'
```

原库 2 行，前两行为 `[('GER', 'Angelique'), ('USA', 'Serena')]`。
