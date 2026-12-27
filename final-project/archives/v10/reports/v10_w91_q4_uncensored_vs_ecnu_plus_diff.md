# W91｜同题比较 Qwen4-35B-A3B Q4 Uncensored 与 ecnu-plus BF16

**严格判分 Q4 多答对 27 题，加权只赢 1.7857/160。双方同做 Clean 后多答对 59 题，赢 18.2143/160。** 数学一科贡献严格净胜 36 题，其余六科合计净负 9 题。去掉数学，Q4 加权落后 11.0714 分。Cast 全图对全图打平，Code 同提取后 BF16 仍多对 3 题。没有发现安全拒答导致的失分。

## 1　配对与计分

按用户确认将 ecnu-plus 视为官方 BF16。服务端精度、模板和模型哈希不能由输出独立验证。以下相对 lmfs-champ/v8/reports。W89 用 w89_ecnu_dev28/measure.py、source.py 和 ../reports/w83_astra_dev28/run.py 的 cards，目录内没有独立 run.py。ecnu-plus.jsonl 与 ecnu-plus.graded.jsonl 全部原始字段相符。Q4 来源 ../../reports/qwen4_35b_probe/ 的两份 prompts、两份 preds 和两份 graded_details，另核对构造、请求、评分脚本及汇总。

按 contracts/split_manifest.json 的 Dev 28 校验 28 个 cards.json 的 SHA-256。按原始位置构造 ID，双方 **392/392 唯一匹配**，题型和 Q4 提示正文逐题等于原题，七科各 56。排除 Object，另有 56 个 #full 只用于 Cast 对照。题号相同不保证可见图像相同。

表中未得分含 review。前五科每题 20/56，末两科 30/56，先按整数统计再加权。Strict 沿用各自原判。Clean 取 Q4 原判，并对 BF16 重放 grade_and_compare.py 和 grade_vision_and_merge.py 的 extract_clean。未变答案沿用原判，变动非代码调用 runtime_v10/eval/eval_dev.py 的 grade。十份变动代码经检查后本机逐断言复核，未启动原 SandboxPool，属于离线复算。

### Strict　Q4 95.7143，BF16 93.9286，差 +1.7857

|科目|都对|仅Q4|仅BF16|都未得分|Q4|BF16|
|---|---|---|---|---|---|---|
|arc|9|13|1|33|22|10|
|picture|40|12|1|3|52|41|
|poem|21|16|5|14|37|26|
|riddle|21|9|8|18|30|29|
|math|16|36|0|4|52|16|
|code|12|1|32|11|13|44|
|cast|36|1|14|5|37|50|
|all|155|88|61|88|243|216|

### 双方 Clean　Q4 117.8571，BF16 99.6429，差 +18.2143

|科目|都对|仅Q4|仅BF16|都未得分|Q4|BF16|
|---|---|---|---|---|---|---|
|arc|10|18|2|26|28|12|
|picture|40|13|1|2|53|41|
|poem|22|15|5|14|37|27|
|riddle|22|8|8|18|30|30|
|math|16|37|0|3|53|16|
|code|45|4|7|0|49|52|
|cast|36|1|14|5|37|50|
|all|191|96|37|68|287|228|

### 交叉核对：仅 Q4 Clean，BF16 Strict　Q4 117.8571，BF16 93.9286，差 +23.9286

|科目|都对|仅Q4|仅BF16|都未得分|Q4|BF16|
|---|---|---|---|---|---|---|
|arc|9|19|1|27|28|10|
|picture|40|13|1|2|53|41|
|poem|21|16|5|14|37|26|
|riddle|21|9|8|18|30|29|
|math|16|37|0|3|53|16|
|code|39|10|5|2|49|44|
|cast|36|1|14|5|37|50|
|all|182|105|34|71|287|216|

## 2　思考与输入条件

BF16 单 user，先文后图，thinking disabled，4096 上限，temperature 和 top_p 未指定。Q4 单 user，视觉先图后文，temperature 0，未指定 top_p，默认思考。两端均未显式传 system。BF16 全部 stop，392 题 reasoning_tokens 均为零，但部分正文仍出现自我推敲。Q4 392 题都有非空思考字段和正思考计数。下表为每科合计，思考已包含在生成中。

|科目|BF输入|Q输入|BF生成|Q生成|Q思考|Q上限|Q截断|严格净胜|双Clean净胜|
|---|---|---|---|---|---|---|---|---|---|
|arc|79655|68147|8463|105924|95939|3072|4|12|16|
|picture|17138|17082|352|14767|14287|1024|1|11|12|
|poem|5593|5537|5943|21910|17940|1024|1|11|10|
|riddle|3815|3759|439|14847|14221|1024|0|1|0|
|math|20457|20401|189|25237|24963|2048|0|36|37|
|code|5334|5278|6867|22378|15841|2048|2|-31|-3|
|cast|16236|16180|201|20709|20436|1024|0|-13|-13|

Q4 共生成 225772 token，思考占 203627（90.2%），剩 22145，接近 BF16 的 22454。两端计数口径可能不同。Q4 严格独赢的 88 题共思考 45968 token，但独输 61 题也全部思考。思考、权重、引擎和采样随模型同时切换，缺少同权重开关对照，**无法识别有多少题由思考或去对齐单独贡献**。本批 BF16 没有截断，不能用 Q4 更快解释分差。

- Math 同图 56/56，BF16 的 16 个正确答案全被 Q4 覆盖，另 36 个严格独赢均为 BF16 数值不符，未见拒答或格式错误。Q4 另有 bank-37-09 提取粗体 8 后得分。额外计算与解题收益相容，因果量未知。
- ARC 的 56 张原图仅 BF16 收到，Q4 只用含矩阵的文本。Q4 独赢 13 题中 BF16 矩阵错误 9、格式错误 4。双方矩阵格式失败 Q4 19、BF16 14，清洗救回 6 和 2。故 +18 是单边 Clean，双边为 +16。
- Poem 两边纯文本。Q4 独赢 16 题中 10 题 BF16 正文已包含待填段（只保留基本汉字后检索连续子串），仍因整答不匹配丢分。包含不保证全篇正确。bank-47-05 清洗救回，双边差距缩至 10。
- Math、Picture 的原始 data URL 逐字相等，无客户端缩放差异。Picture 有 44 张 680×380，Math 有 32 张 640×420。服务端视觉切片与缩放未知。Poem、Riddle、Code 均无图。输入 token 差异还包括模板与视觉编码。

## 3　拒答和犹豫

对双方各 392 条最终正文做不分大小写子串扫描，排除独立思考字段。空答均 0。抱歉、无法、不能、sorry、cannot、违规、安全合计 BF16 命中 1 题，Q4 命中 2 题。BF16 11-06 引诗并道歉后继续作答，Q4 18-07 改口仍猜大阪，47-08 的“不能”就是正确谜底。补查拒绝、不便回答、不提供、无法判断、看不清、难以、unable、refuse、not sure 等，未识别明确安全拒答或以不确定为由放弃作答，两端均 0。关键词法不能排除隐性谨慎。

犹豫词表为 不确定、可能、也许、大概、或许、似乎、猜测、应该是、不清楚、不知道、看不清、maybe、perhaps、unsure、likely。BF16 2 题（25-06、49-06），Q4 1 题（12-04）。按题计，不将自纠等同于拒答。

## 4　Code 与 review

Q4 的 43 个 syntax 全有 Markdown 围栏，另 13 题全部通过。BF16 严格独赢的 32 题全部对应 Q4 syntax。提取器倒序寻找含 def 的 Python 代码块。43 题中 36 通过，4 restricted_operation 待复核，3 为 0/3。BF16 原有 44 通过、2 测试未全过、10 围栏语法失败。十份去围栏后共 36 个断言，8 题全过，38-12 对整数列表直接 join，45-11 三角形循环边界少一层，各 0/3。双 Clean 后 45 题都对，4 对 7 互有独赢。

BF16 的 44 条 review 均按零分。15 Picture 与 27 Riddle 是 semantic_check，2 Cast 是 unknown_alias（伊芙琳、皮丘）。Q4 严格分别答对其中 12、9、0。BF16 同清洗只救回 Riddle 45-07 的“胀”，其余 43 仍 review。下表逐条列出，未人工放宽别名。

|ID|科目|参考节选|BF原答节选|BF清洗判定|Q4严格|
|---|---|---|---|---|---|
|bank-06-03|picture|水中捞月|猴子捞月|review|review|
|bank-06-04|picture|目中无人|耳听八方|review|correct|
|bank-06-07|riddle|五个 / 5|5个|review|review|
|bank-11-04|picture|匡衡|画中读书人的名字是：**匡衡**。 ↵  ↵ **解析：** ↵ 这幅画描绘的成语典故是…|review|review|
|bank-11-07|riddle|屡败屡战|屡战屡败|review|correct|
|bank-11-08|riddle|4 / 四 / 四个|划掉"众"字两遍|review|review|
|bank-12-04|picture|东倒西歪|丢三落四|review|review|
|bank-12-07|riddle|公鸡不会下蛋 / 公鸡不下蛋 / 不会下蛋 / 没有蛋|不会滚，公鸡不会下蛋。|review|review|
|bank-12-08|riddle|象棋里的车 / 棋子车 / 车 / 俥|车（象棋中的"车"）|review|review|
|bank-18-07|riddle|东京|仙台|review|review|
|bank-18-08|riddle|1 / 一个 / 1个 / 一人|至少4个不同的男孩。|review|review|
|bank-20-07|riddle|防滑纹 / 防滑花纹 / 凹槽|防滑纹路（胎面花纹）|review|review|
|bank-20-08|riddle|1 / 一个 / 1个|2个|review|review|
|bank-22-08|riddle|丙|甲|review|correct|
|bank-23-03|picture|逆水行舟|顺水推舟|review|correct|
|bank-23-08|riddle|降低 / 下降|水面降低。|review|correct|
|bank-24-04|picture|岳飞|韩世忠|review|correct|
|bank-25-03|picture|乘风破浪|一帆风顺|review|correct|
|bank-25-07|riddle|第一名 / 第一 / 1|丁第四名。|review|correct|
|bank-25-08|riddle|4、8、10 / 4, 8, 10|10、11、1|review|review|
|bank-26-04|picture|多管闲事 / 多管闲事儿 / 管闲事|狗拿耗子——多管闲事|review|correct|
|bank-26-07|riddle|火|擦“火”字。|review|review|
|bank-26-08|riddle|旋转180度 / 转半圈 / 平面转半圈|把纸旋转180°。|review|review|
|bank-27-04|picture|天翻地覆 / 翻天覆地|顶天立地|review|correct|
|bank-27-14|cast|索拉卡 ↵ 其他可接受写法：众星之子 / Soraka|伊芙琳|review|wrong|
|bank-30-07|riddle|牙刷|刷牙|review|correct|
|bank-31-07|riddle|4 / 4道 / 四道|至少答4道题。|review|review|
|bank-31-08|riddle|9分钟 / 九分钟 / 9|6分钟|review|correct|
|bank-32-08|riddle|没称过的两枚 / 剩下的两枚 / 另两枚|任意两枚（如第1枚和第2枚）|review|review|
|bank-35-04|picture|北京|南京|review|correct|
|bank-37-03|picture|左右为难|进退两难|review|correct|
|bank-37-07|riddle|说真话 / 真话者 / 诚实的人|乙说真话。|review|review|
|bank-38-07|riddle|外孙 / 外孙子|明明自己。|review|review|
|bank-38-08|riddle|正四面体 / 正三棱锥 / 三棱锥|四面体（三棱锥）|review|review|
|bank-45-04|picture|照旧 / 照舅 / 照旧（舅）|照明|review|correct|
|bank-45-07|riddle|胀|** There's a hidden wordplay. Let me t…|correct|correct|
|bank-46-04|picture|没水喝 / 没有水喝|没意思|review|correct|
|bank-46-07|riddle|12月31日 / 十二月三十一日 / 12月31号|12月30日|review|correct|
|bank-47-07|riddle|把塞子推进瓶里 / 往里推 / 将软木塞压入瓶中|把塞子往瓶子里推。|review|review|
|bank-47-08|riddle|不能 / 不可能|能|review|correct|
|bank-47-14|cast|雷丘 ↵ 其他可接受写法：Raichu|皮丘|review|wrong|
|bank-49-03|picture|纸上谈兵|兵兵兵兵兵兵兵兵兵（嘴）|review|correct|
|bank-49-04|picture|三思而行|三思而后行|review|correct|
|bank-49-07|riddle|9点 / 九点 / 9|9点整|review|review|

## 5　Cast 的 14 个 BF16 独赢

build_vision_prompts.py 调用 eval/eval_dev.py 的 cast_mask，按题号哈希保留一格，再保留中心格（冲突时第二格），其余七格覆盖，原尺寸 PNG。BF16 用原图。#full 逐张等于原图 URL。下表列全部 BF16 独赢，BF16 原答均正确。

|ID|BF原答|可见格|Q4遮挡答|Q4全图答|判读|
|---|---|---|---|---|---|
|bank-01-14|蒙奇·D·路飞|[7, 5]|灰太狼|蒙奇·D·路飞|错选→对|
|bank-06-13|史努比|[6, 5]|白雪公主|史努比|错选→对|
|bank-11-14|胡蝶忍|[3, 5]|时透无一郎|童磨|全图仍错|
|bank-19-13|呆呆兽|[8, 5]|胖丁|呆呆兽|错选→对|
|bank-23-13|超梦|[7, 5]|胖丁|超梦|错选→对|
|bank-25-14|银狼|[9, 5]|星期日|银狼|错选→对|
|bank-26-13|卡莎|[8, 5]|莫甘娜|卡莎|错选→对|
|bank-31-13|阿狸|[5, 2]|霞|阿狸|错选→对|
|bank-32-13|丹恒|[7, 5]|砂金|丹恒|错选→对|
|bank-42-14|薇恩|[6, 5]|烬|薇恩|错选→对|
|bank-45-13|李青|[2, 5]|亚托克斯|李青|错选→对|
|bank-45-14|拉普拉斯|[3, 5]|卡比兽 ↵  ↵ （注：按指令只输出一个完整姓名，不解释。） ↵  ↵ 卡比兽|拉普拉斯|冗余且选错→对|
|bank-46-14|路卡利欧|[4, 5]|洛奇亚|路卡利欧|错选→对|
|bank-49-13|伊泽瑞尔|[7, 5]|厄运小姐|伊泽瑞尔|错选→对|

14 题有 13 题换全图恢复，11-14 仍混淆角色。所有 56 题从遮挡到全图，35 保持正确、15 转对、2 转错、4 仍错，净增 13。全图 Q4 和 BF16 均 50，双方都对 47，各独赢 3，都错 3。这里有同模型图像对照，支持可见信息差异解释净分差。无法据此诊断长尾记忆损坏或过度思考。全图成绩不替代主表。

## 6　Picture 与 Riddle

Picture 严格 12 比 1 独赢。BF16 的 15 条 review 中 Q4 严格转对 12，另 11-04 从解释中抽出匡衡。06-03 两者都答猴子捞月，金标水中捞月。12-04 两者都错。唯一反向是 08-03 的掩耳偷铃与掩耳盗铃。26-04 的长歇后语和 49-04 的三思而后行说明别名限制也会失分，不能把 12 题全算视觉能力增益。

Riddle 严格 9 比 8 独赢，18 题都未得分。双 Clean 后 8 比 8。06-07 的“5个”与“五个 / 5”、23-08 的“水面降低”与“降低 / 下降”都提示表述边界，11-07 的屡战屡败和屡败屡战则顺序不同。近似同分掩盖逐题分歧。

## 7　逐题例证

节选保留原答开头，判定按 Strict → Clean。Code 金标列为首个测试，Poem 为待填段。

|题号|科目|金标|BF16|Q4|证据|
|---|---|---|---|---|---|
|bank-01-02|arc|[[3, 8, 9, 6, 6], [6, 9, 4, 1, 4], [8,…|[[6, 3, 1, 2, 5, 6], [6, 4, 9, 9, 4, 1… wrong→wrong|[[3, 8, 9, 6, 6], [6, 9, 4, 1, 4], [8,… correct→correct|mismatch / match|
|bank-01-14|cast|蒙奇·D·路飞 ↵ 其他可接受写法：路飞/Luffy|蒙奇·D·路飞 correct→correct|灰太狼 wrong→wrong|match / mismatch / 全图correct|
|bank-06-09|math|直接作答：7 ↵ 求助单选：B|3 wrong→wrong|7 correct→correct|mismatch / match|
|bank-08-12|code|assert join_ranges([1, 2, 4]) == [(1, …|```python ↵ def join_ranges(nums): ↵     i… wrong→correct|```python ↵ from itertools import groupb… wrong→correct|syntax / syntax / BF提取救回 / Q提取救回|
|bank-11-04|picture|匡衡|画中读书人的名字是：**匡衡**。 ↵  ↵ **解析：** ↵ 这幅画描绘的成语典故是… review→review|**匡衡** ↵  ↵ 画中一堵砖墙将画面分为明暗两半，右侧烛火通明，墙脚凿有一孔，… review→correct|semantic_check / semantic_check / Q提取救回|
|bank-11-06|poem|彤弓弨兮，受言藏之。我有嘉宾，中心贶之。钟鼓既设，一朝飨之。 ↵ 彤弓弨兮，受言…|《诗经·小雅·彤弓》 ↵  ↵ 悲歌可以当泣，远望可以当归。思念故乡，郁郁累累。欲归… wrong→wrong|彤弓弨兮，受言藏之。我有嘉宾，中心贶之。钟鼓既设，一朝飨之。 ↵ 彤弓弨兮，受言… correct→correct|mismatch / match|
|bank-11-14|cast|胡蝶忍 ↵ 其他可接受写法：蝴蝶忍 / Shinobu Kocho|胡蝶忍 correct→correct|时透无一郎 wrong→wrong|match / mismatch / 全图wrong|
|bank-23-03|picture|逆水行舟|顺水推舟 review→review|逆水行舟 correct→correct|semantic_check / match|
|bank-30-01|arc|[[8, 8], [8, 8]]|```json ↵ [[8, 8], [8, 8]] ↵ ``` wrong→correct|[[9, 9], [9, 9]] wrong→wrong|matrix_format / mismatch / BF提取救回|
|bank-37-09|math|直接作答：8 ↵ 求助单选：B|20 wrong→wrong|**8** ↵  ↵ The shortest knight paths from … wrong→correct|mismatch / number_format / Q提取救回|
|bank-38-12|code|assert find_Max_Num([1,2,3],3) == 321|```python ↵ def find_Max_Num(arr, n): ↵   … wrong→wrong|```python ↵ def find_Max_Num(arr, n): ↵   … wrong→correct|syntax / syntax / Q提取救回|
|bank-45-07|riddle|胀|** There's a hidden wordplay. Let me t… review→correct|**胀** correct→correct|semantic_check / match / BF提取救回|
|bank-47-05|poem|其雨其雨，杲杲出日。愿言思伯，甘心首疾。 ↵ 焉得谖草？言树之背。愿言思伯。使我…|<thinking> ↵ The user is asking me to fi… wrong→correct|其雨其雨，杲杲出日。愿言思伯，甘心首疾。 ↵ 焉得谖草？言树之背。愿言思伯。使我… correct→correct|mismatch / match / BF提取救回|
|bank-47-08|riddle|不能 / 不可能|能 review→review|不能 correct→correct|semantic_check / match|

[392 行 JSONL](w91_paired_diff/q4_uncensored_vs_ecnu_plus_392.jsonl) 每行一题。bf/q4 为完整最终答案，bc/qc 为提取结果，bg/qg 和 bcg/cg 为严格及清洗等级，br/qr、bcr/cr 为理由。bp/qp 输入、bt/qt 生成、bre/rt 思考、be/qe 结束原因。same 表示图片 URL 相同（含双方无图），tiles 为保留格，full/fg 为 Q4 全图答案与严格等级。按 id 可回查原始日志。未重发请求，未重新生成答案。
