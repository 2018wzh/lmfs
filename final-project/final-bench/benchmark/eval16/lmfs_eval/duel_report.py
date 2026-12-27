"""Offline reporting for completed two-player object games."""
import unicodedata
from statistics import mean
from .report import write_csv


def ratio(n,d):
    return round(n/d,5) if d else ''


def avg(items):
    return round(mean(items),3) if items else ''


def question_key(text):
    text=unicodedata.normalize('NFKC',text).casefold()
    return ''.join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith('P'))


def summarize_games(rows):
    valid=[r for r in rows if r['status']=='complete']
    solved=[r for r in valid if r['outcome'] in ('A','B')]
    n=len(valid)
    base=dict(completed=n,failed=len(rows)-n,solved=len(solved),unresolved=n-len(solved),
              unresolved_rate=ratio(n-len(solved),n),
              mean_solved_turns=avg([len(g['turns']) for g in solved]),
              first_wins=sum(g['first']==g['outcome'] for g in solved))
    base['second_wins']=len(solved)-base['first_wins']
    base['first_win_rate']=ratio(base['first_wins'],n)
    base['second_win_rate']=ratio(base['second_wins'],n)
    teams=[]
    for team in ('A','B'):
        count=won=first=fw=sw=asks=repeat=invalid=guesses=wrong=late=helped=0
        elapsed=[]
        for r in valid:
            won+=r['outcome']==team
            if r['first']==team:
                first+=1
                fw+=r['outcome']==team
            else:
                sw+=r['outcome']==team
            seen=set()
            for turn in r['turns']:
                own=turn['team']==team
                if own:
                    count+=1
                    elapsed.append(turn['seconds'])
                    late+=turn['effective']=='timeout'
                    helped+=turn['helped']
                if turn['effective']=='ask':
                    key=question_key(turn['value'])
                    if own:
                        asks+=1
                        repeat+=bool(key) and key in seen
                        invalid+=turn['verdict']=='inappropriate'
                    seen.add(key)
                elif turn['effective']=='answer' and own:
                    guesses+=1
                    wrong+=turn['verdict']=='wrong'
        teams.append(dict(team=team,games=n,wins=won,win_rate=ratio(won,n),
                      first_games=first,first_wins=fw,first_win_rate=ratio(fw,first),
                      second_games=n-first,second_wins=sw,second_win_rate=ratio(sw,n-first),
                      net=sum(g['score'][team] for g in valid),turns=count,mean_seconds=avg(elapsed),
                      asks=asks,repeats=repeat,repeat_rate=ratio(repeat,asks),
                      inappropriate=invalid,inappropriate_rate=ratio(invalid,asks),
                      guesses=guesses,wrong_guesses=wrong,guess_accuracy=ratio(guesses-wrong,guesses),
                      timeouts=late,help=helped))
    return base,teams


def save_reports(out,rows,meta):
    base,teams=summarize_games(rows)
    write_csv(out/'summary.csv',[base])
    write_csv(out/'teams.csv',teams)
    usage=[]
    for role in meta['endpoints']:
        calls=[c for g in rows for c in g['calls'][role]]
        usage.append(dict(role=role,requests=len(calls),
             errors=sum('error' in c for c in calls),
             usage_missing=sum('total_tokens' not in c.get('usage',{}) for c in calls),
             reported_tokens=sum(c.get('usage',{}).get('total_tokens',0) for c in calls)))
    write_csv(out/'usage.csv',usage)
    review=[dict(game=g['id'],turn=t['turn'],team=t['team'],submitted_as=t['submitted_as'],
                 verdict=t['verdict'],flags='|'.join(t.get('flags',[])))
            for g in rows for t in g['turns'] if t.get('flags')]
    write_csv(out/'review_flags.csv',review,['game','turn','team','submitted_as','verdict','flags'])
    lines=['# 20 问双智能体评测','',
        f"裁判模式 {meta['judge']}，计划 {meta['planned']} 局，完成 {base['completed']} 局，"
        f"中止 {base['failed']} 局，未开始 {meta['planned']-len(rows)} 局。",
        f"运行状态 {meta['status']}，发起 {meta['requests']} 次请求，上限 {meta['cap']}。",
        '',f"先手胜 {base['first_wins']} 局，后手胜 {base['second_wins']} 局，"
        f"20 轮未解 {base['unresolved']} 局。猜中局平均用时 {base['mean_solved_turns'] or '—'} 轮。",
        f"需检查 {len(review)} 个回合，详见 review_flags.csv。",'',
        '| 选手 | 胜场 | 净分 | 问题 | 重复 | 不合适 | 猜错 | 超时 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for t in teams:
        lines.append('| '+' | '.join(str(t[k]) for k in
            ('team','wins','net','asks','repeats','inappropriate','wrong_guesses','timeouts'))+' |')
    lines+=['','| 题库与槽位 | 先手 | 结果 | 轮数 | A 分 | B 分 |',
            '|---|---|---|---:|---:|---:|']
    for g in rows:
        s=g['score'] or {'A':'—','B':'—'}
        outcome=g['outcome'] or '中止'
        lines.append(f"| {g['bank']} {g['slot']} | {g['first']} | {outcome} | {len(g['turns'])} | {s['A']} | {s['B']} |")
    lines+=['','只统计已完成局。未解包含在胜率分母中。重复指本题双方之前问过的相同文字，忽略标点、空格和大小写。',
            '每题独立指定先手，不模拟抢答或整局资源分配。AI 的裁判结论需要人工抽查。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
