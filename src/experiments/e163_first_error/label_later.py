#!/usr/bin/env python3
"""把 noans_later.txt(首错之后、池内无正解的 76 轮)的人工审读标签写成 labels_noans_later.json。
cls:G gold 错 / E 测试库语义差(原库同结果,测试库不同)/ C 标注习惯 / A 问句歧义 / M 模型误读。
cascade:'gold' = 本轮 gold 继承前轮 gold 的错误;'own' = 本轮错源自系统自己前轮的误读;'' = 本轮独立。
borderline:判 G 但可商榷。每条 evidence 写具体理由。"""
import json, re
L = {
 0: ('G', 'gold', 0, 'Q0 gold 对"United Airlines flights"只查 AIRLINES 表一行;本轮"How many are there"gold=count(airlines)=1,问的是航班数(100)'),
 1: ('M', '', 0, '追问"How many land in ASY"应继承 United 条件(gold 保留),8 票全丢了 United 过滤;原库两者都=0,测试库暴露'),
 2: ('A', '', 0, '各航空公司航班数并列(均 100),fewest+LIMIT 1 平票,取哪条取决于分组列(gold 按名称 / 我们按 uid)'),
 3: ('E', '', 0, '原库同 12 行集合;gold GROUP BY Airline 名称,我们 GROUP BY uid,测试库有重名时不同'),
 4: ('E', '', 0, '同 [3]:GROUP BY 名称 vs uid,原库同结果'),
 5: ('G', 'gold', 0, 'Q0"Which students have a cat"gold 写成 NOT IN(没养猫的学生);本轮继承该反向条件'),
 6: ('G', 'gold', 0, '同 [5],gold 继承 NOT IN 反向条件'),
 7: ('E', '', 0, 'gold 用 EXCEPT(集合去重)得 1 行;我们 JOIN 有重复 2 行;唯一去重候选用 DISTINCT,但官方评测 keep_distinct=False 会剥掉 DISTINCT,仍判 2 行'),
 8: ('M', '', 0, '问句拼写 Anguila,库值 Anguilla;8 票都写成 Name=\'Ila\'(取值落地失败)'),
 9: ('M', '', 0, '"Which countries are also republics"应继承 Africa(gold 保留);多数派丢了 Africa;唯一保留的候选投影 Code,Name 而 gold 是 SELECT *'),
 10: ('C', '', 0, 'gold 额外投影 Population(问句只问哪个城市);另外我们多加了问句没有的 IsOfficial=\'T\'(次要 M),原库都返回 New York'),
 11: ('E', '', 0, '2 票候选原库值相同 65.48;gold 用 Name NOT IN,我们用 Code NOT IN,测试库重名国家时不同'),
 12: ('E', '', 0, '4 票原库值相同;Name NOT IN vs Code NOT IN'),
 13: ('G', 'gold', 0, '前轮"founded after 1930"gold 写 IndepYear < 1930(方向反);本轮 gold 继承 < 1930'),
 14: ('G', 'gold', 1, 'Q0"country codes of all the countries"gold 从 countrylanguage 取(漏掉无语言记录的 6 国);本轮 EXCEPT 也基于 countrylanguage;可商榷:也可视为表选择习惯'),
 15: ('C', '', 0, 'gold SELECT *(country×countrylanguage 全列),我们只投影 Name;条件完全一致'),
 16: ('E', '', 0, '原库同 149 行(列序不敏感);GROUP BY Name vs Code'),
 17: ('G', 'gold', 1, '前轮"Sort them in the decreasing order"(them=money rank)gold 按 Earnings 排序;本轮 top one 继承按 Earnings;可商榷:按收入排也可能是标注者本意'),
 18: ('G', '', 1, '问句"at least ten deaths"gold 写 sum(killed) > 10(应 >=);且"Only show the deaths"gold 不投影死亡数;可商榷:deaths 是否含 injured 本身有歧义'),
 19: ('G', '', 0, '问句"Sort it by decreasing number of injuries",gold ORDER BY sum(injured) 无 DESC(升序)'),
 20: ('E', '', 0, 'gold EXCEPT (name,result,commander) 三元组集合;我们 id NOT IN;原库同 3 行,测试库重复元组时不同'),
 21: ('C', '', 0, 'gold 累积前轮投影(Country id, FullName, ID);我们只给 CountryName;国家用 id 还是名称也是习惯'),
 22: ('C', '', 0, 'gold 累积投影 count, Country, FullName, Id;我们给 Maker+count 等,名称列 Maker vs FullName'),
 23: ('C', '', 0, '"name"gold 取 FullName,我们取 Maker(car_makers 两列都是名称);其余一致'),
 24: ('C', '', 0, '"car information"gold SELECT * 覆盖 car_names×cars_data,我们只 SELECT * FROM cars_data;条件一致,行数一致 230'),
 25: ('M', 'own', 0, '多余连接 model_list/car_makers 丢掉 2 行(404 vs 406);另一簇把 make 链到 car_makers.Maker'),
 26: ('M', 'own', 0, '同 [25] 多余连接丢 1 行(34 vs 35),make 列链错'),
 27: ('M', 'own', 0, 'make 链到 car_makers.Maker(\'gm\')而非 car_names.Make;列对的簇丢了 earliest year 条件'),
 28: ('C', '', 0, 'gold 经 model_list 连接丢 1 条孤儿行(405),我们直接连 car_names 得 406;DISTINCT 候选在评测时被剥 DISTINCT'),
 29: ('E', '', 0, '6 票原库同结果 italy;GROUP BY car_makers.Country vs countries.CountryId + ORDER BY count LIMIT 1,测试库平票时取值不同'),
 30: ('E', '', 0, '同 [29],MOST 方向,原库同结果 japan'),
 31: ('M', 'own', 0, '问句拼写 sporabout,库值 \'amc hornet sportabout (sw)\';多数派截成 \'amc hornet\'(取值落地失败,前轮同错)'),
 32: ('M', 'own', 0, '同 [31] 取值截断延续'),
 33: ('M', 'own', 0, '同 [31] 取值截断延续'),
 34: ('M', '', 0, '"the car with the least accelerate"应继承 volvo(gold 保留);多数派丢了 volvo 条件'),
 35: ('M', 'own', 0, '继承自己前轮丢 volvo 的错误'),
 36: ('M', 'own', 0, '同 [35]'),
 37: ('G', '', 0, '问句"max horsepower for this group",gold 投影并排序 accelerate'),
 38: ('M', '', 0, '问句原文"Ford Motor Company"(= FullName 值),模型过滤 Maker=\'ford\';原库同结果,测试库不同'),
 39: ('G', '', 0, 'gold 多出问句没有的 weight < 3500 条件'),
 40: ('M', '', 0, '"more than 3 car makes"多数派数的是 model_list 行(型号)不是 car_names 行,且丢了前轮 >=2 条件'),
 41: ('C', '', 0, '"their names"gold 取 matches.winner_name 单列,我们取 players.first_name,last_name 两列'),
 42: ('A', '', 0, '"rank points"gold 用 GROUP BY 下的裸列 loser_rank_points(取任意一场),我们取 rankings.ranking_points(也是任意一条);时间点未定义'),
 43: ('M', '', 0, '先 JOIN rankings 再计数,胜场被排名记录放大(14145),选错人(Serena vs Kerber)'),
 44: ('C', '', 0, 'gold GROUP BY first_name(同名选手合并),我们 GROUP BY player_id;可商榷为 gold 语义不当'),
 45: ('G', '', 0, '问句"average rank points",gold 算 avg(ranking)(名次)而非 ranking_points'),
 46: ('M', 'own', 0, '"For each of them"(them=templates)我们按 Template_Type_Code 分组,应按 template_id'),
 47: ('E', '', 0, '原库同结果 CV;gold 从 Templates 取类型码,我们从 Ref_Template_Types 取'),
 48: ('E', '', 0, '原库同 2 行;GROUP BY Name vs Singer_ID'),
 49: ('C', '', 0, 'gold DISTINCT name(按名去重 12 行),我们按学生 ID 分组 14 行(同名学生)'),
 50: ('M', '', 0, '多数派 JOIN 后 HAVING COUNT=0(逻辑上不可能,0 行);少数派 NOT IN 原库与 gold 同结果(E)'),
 51: ('C', '', 0, '"have friends"gold 只看 Friend.student_id 一侧,我们两侧都算;朋友关系方向是标注约定'),
 52: ('E', '', 0, '8 票原库同结果 Jessica;标量子查询 = (SELECT ID WHERE name=Kyle) vs gold JOIN,测试库重名时不同'),
 53: ('G', '', 0, 'gold 字面值 "Little Lever Urban Distric"(少 t),与问句不符,过滤失效返回全部 7 行'),
 54: ('G', 'gold', 0, '同 [53] gold 字面值拼错延续'),
 55: ('G', 'gold', 0, 'Q0"Show all info about votes"gold 只取 state;本轮 gold 累积 vote_id,state'),
 56: ('G', 'gold', 0, '同 [55] 累积'),
 57: ('G', '', 0, '问句"2 degree programs in one semester",gold GROUP BY student_id HAVING count(*)=2 忽略学期;还多投影 student_id'),
 58: ('E', '', 0, '5 票原库同结果 Bachelor;GROUP BY degree_summary_name vs degree_program_id'),
 59: ('C', '', 0, 'gold 投影 id, first, middle, last, count, id(问句只要 id、first、last);我们按问句投影'),
 60: ('E', '', 0, '7 票原库同结果 2;GROUP BY course_name vs course_id'),
 61: ('A', '', 0, '最多选课的课程并列(pl 与 rs 均 2 次),LIMIT 1 平票取值依分组列'),
 62: ('E', '', 0, '5 票原库同 2 行;gold EXCEPT 按 last_name 剔除,我们按 student_id NOT IN,测试库同姓时不同'),
 63: ('G', '', 1, '"all the lines"gold 只取 line_1,line_2,漏 line_3;可商榷:line_3 原库为空,也可视为投影习惯'),
 64: ('G', 'gold', 0, 'Q0"professionals who are Employees"gold 有 role_code=Employee;Q1"How many of them"gold 丢该条件,本轮继承;我们保留'),
 65: ('G', '', 0, '问句"more than 1000",gold 写 NOT IN (sum>1000),即 <=1000'),
 66: ('C', '', 0, 'gold 累积投影 owner_id,first_name,last_name(Q0 只说 keep owner id),我们 owner_id(+count)'),
 67: ('G', '', 0, '"most common 1"gold 无 ORDER BY count DESC,只取第一组;原库碰巧同 BUL'),
 68: ('E', '', 0, '5 票原库同结果 Bulldog;GROUP BY breed_name vs breed_code'),
 69: ('C', '', 0, 'gold GROUP BY professional 下裸列 treatment_type_code(每人任取一种类型);我们用类型描述且按人×类型展开;可商榷为 gold 语义不当'),
 70: ('G', '', 0, 'gold JOIN Treatments 无 ON 条件(笛卡尔积),返回所有专业人员'),
 71: ('G', 'gold', 0, '同 [70] 缺 ON 延续'),
 72: ('M', '', 0, '多数派丢了"least popular breed"条件;保留条件的少数派投影 breed_code,dog_id 而非 dogs name'),
 73: ('M', '', 0, '"the oldest dogs"(复数,并列 3 只)多数派 LIMIT 1;列选 date_of_birth vs gold age'),
 74: ('A', '', 0, 'youngest 按 age(gold)与按 date_of_birth(我们)在库里指向不同狗,两列都合理'),
 75: ('C', 'own', 0, 'gold 只投影 cost_of_treatment,我们 SELECT *(前轮"treatment details"起延续)'),
}
keys = {}
for l in open('src/experiments/e163_first_error/noans_later.txt', encoding='utf-8'):
    m = re.match(r"##### \[(\d+)\] \('(\d+)', (\d+)\)", l)
    if m: keys[int(m[1])] = [m[2], int(m[3])]
assert set(keys) == set(L) and len(L) == 76
out = {str(i): dict(key=keys[i], cls=c, cascade=cs, borderline=bool(b), evidence=e) for i, (c, cs, b, e) in L.items()}
json.dump(out, open('src/experiments/e163_first_error/labels_noans_later.json', 'w'), ensure_ascii=False, indent=1)
from collections import Counter
print('类别', Counter(v['cls'] for v in out.values()))
print('G 中 继承 gold 错', sum(v['cls'] == 'G' and v['cascade'] == 'gold' for v in out.values()), ' 可商榷', sum(v['cls'] == 'G' and v['borderline'] for v in out.values()))
print('M 中 源自自己前轮', sum(v['cls'] == 'M' and v['cascade'] == 'own' for v in out.values()))
