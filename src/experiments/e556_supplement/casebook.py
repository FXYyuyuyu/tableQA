from devrows import *
notes={
'PAC':('CoSQL 的平票仲裁','两种解释都把模板编号绑定到 1，差异是只显示生效起点，还是同时显示起止日期。P1–P3 只返回起点，P4–P6 返回两列。公共链把两列写进自足问句并生成对应 SQL，打破 3∶3 平局。六链漏掉终止日期，加入仲裁后四轮全部通过。上一轮只统计模板总数，本例体现输出消歧，不能单独证明历史条件继承。'),
'repair':('SParC 的字面量修复与扰动验证','第三轮要求对前两个战役集合取交集。P1、P2、P3、P5、P6 将原话 HMS Atlanta 对齐到库中 HMS Atalanta，结果从空集变成一行。P4 的交集两边重复同一条船，恰好在原库也得到相同战役。扰动实例能区分两种写法。这里验证了候选的可区分性，五个已修复槽本身已形成优势，不能归因为扰动单独改对。此轮未调用公共链。第二轮参考仍用 Atlanta，第三轮参考改用 Atalanta，所以只能作为单轮成功案例。'),
'failure':('CoSQL 的仲裁误伤','P5 已经保留排课关系。公共链把 those courses 简化成数学课本身，去掉 course_arrange 后，两个排课记录被压成一个课程记录。原库中参考答案返回两行相同的 6 May，系统只返回一行。六链整段正确，仲裁后丢掉这一段。'),
'PAC-extra':('SParC 的多轮仲裁备选','第四轮的 also 要求交集，同时继承第三轮改为名字和国家代码的输出要求。自连接按两场赛事的胜场配对，产生 11 行。公共链采用两个成员条件，最终选择器提交与其结果一致的 INTERSECT，只有两行。公共链 SQL 与最终提交不同，四轮均通过。')}
text=['# PRESS-SQL 案例核验','对话编号沿用归档，从 0 开始。轮次从 1 开始。只给出实际可见前缀，整段结果另计。每条 SQL 后标出原库行数，TS 取自 e548b 的正式评分。']
for r in read(H/'cases.json'):
    title,note=notes[r['case']]
    text+=['## '+title,f"{r['dataset']} · {r['db_id']} · 对话 {r['did']} · 第 {r['turn']} 轮",note]
    for i,q in enumerate(r['dialogue'][:r['turn']]):text.append(f'{i+1}. {q}')
    text+=['六链逐轮 TS 为 '+str(list(map(int,r['six_turns'])))+'，PRESS-SQL 为 '+str(list(map(int,r['press_turns'])))+'。']
    def show(name,s):
        c=con(r['dataset'],r['db_id'])
        try:v=c.execute(s).fetchall();info=f'原库 {len(v)} 行，前两行为 `{v[:2]}`。'
        except sqlite3.Error as e:info=str(e)
        text.extend(['**'+name+'**','```sql\n'+s+'\n```',info])
    show('前轮公共提交',r['previous'])
    if 'options' in r:
        for j,s in enumerate(r['options']):show('竞争解释 '+str(j+1)+'（'+str(r['sizes'][j])+' 票）',s)
        text.extend(['**公共链原始输出**','```text\n'+r['PAC']+'\n```'])
    if 'changes' in r:
        show('P1 修复前',r['changes'][0]['before']);show('P1 修复后',r['changes'][0]['after']);show('P4 的错误交集',r['candidates'][3])
        if 'probe' in r:text.append('P4 与保留代表的执行签名不同的扰动实例编号（从 0 开始）为 '+str(r['probe']['different']['3'])+'。')
    show('六链提交',r['six']);show('PRESS-SQL 提交',r['submitted']);show('Gold SQL',r['gold'])
(H/'CASES.md').write_text('\n\n'.join(text)+'\n')
