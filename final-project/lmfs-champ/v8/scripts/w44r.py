from w44lib import *
A=[];B=[];seen=set()
def add(k,q,h,v):
 p=pp.build_riddle_prompt(q)
 t=f'思路：{h}\n答案：{v}'
 if p in seen or length(t)>25 or not safe('riddle',p,v) or not safe('riddle',p,t):return
 seen.add(p)
 A.append(row('riddle',k,p,v));B.append(row('riddle',k,p,t))
for x in refs('riddle'):
 k=x['family'];q=x['input']['prompt'][9:].strip();s=x['solution'];v=x['final']
 h={'ink_rank':'按实付金额排字','chain_mail':'沿起点逐单接龙取字','rare_letters':'筛指定频次，按首次出现读','blocked_text':'按标记定位再移位','echo_ledger':'逐箱计票取胜者','key_strip':'按各自序号取字','street_map':'沿指定路线依次取字','solo_truth':'枚举拿钥匙者，筛唯一真话','two_boxes':'末次等量交换不改数量','word_overlap':'逐位试起点，允许重叠','gate_order':'每步在新顺序上反转','price_tag':'按题意还原实际价格'}.get(k)
 if k=='paired_sound':h='、'.join(re.findall('应是“(.*?)”',s)[:2])
 if k=='graft_parts':h=''.join(re.findall('提供[^，。]*?([一-鿿氵扌忄讠])(?=[，。])',s[:40]))+'左右合写'
 if k in 'old_wars old_myths west_tales old_philosophy shield_spear mountain_fables old_reading three_tales swap_side stack remove_side twin_copy side_by_side full_sound first_sound second_sound'.split():h=re.split('[。，]',s)[0]
 if k=='street_map':h='十位定列，个位定行'
 if k=='rare_letters':h='只留出现两次的字，依首次读'
 if k=='blocked_text':h='每签取◆右邻'
 if k=='ink_rank':h='按付款减找零升序排列'
 if k=='solo_truth':h='逐人假设，真话数须为一'
 if k=='gate_order':h='依次逆转每段，含两端'
 if k=='echo_ledger':h='各箱取出现最多的字'
 if k=='two_boxes':h='最后等量对换不改总数'
 if k=='key_strip':h='各屉按对应数字从左数'
 if k=='swap_side':h=dict(清='日换氵留青',桐='钅换木留同',吗='左换口留马',炮='扌换火留包',技='木换扌留支')[v]
 if k in ('side_by_side','stack','twin_copy'):h={'休':'亻靠木','明':'左日右月','好':'左女右子','信':'亻右接言','雷':'雨下田','闻':'门内耳','空':'穴下工','男':'田下力','岩':'山下石','林':'双木并排','炎':'双火叠放','品':'一口在双口上','晶':'三日堆叠'}[v]
 if h and k!='price_tag':add('train_'+k,q,h,v)
print(len(A),Counter(x['meta']['family'] for x in A))
for p in sorted((V/'scripts').glob('w44r*.txt')):
 k=p.stem[4:]
 for line in p.read_text(encoding='utf-8-sig').splitlines():
  if not line:continue
  q,h,v=line.split('/')
  add(k,{'idiom':'猜四字成语：','zi':'打一汉字：','hou':'补全歇后语：','fun':'','sound':'','word':'猜词：'}[k]+q,h,v)
print(len(A))
if len(A)>=800:
 save44('riddle',A);save44('riddle_compact',B)
