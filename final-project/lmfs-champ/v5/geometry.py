from pool import *
from data_factory import synth_v4_visual_math as geom
from harness.sandbox import SandboxPool
geom.FONT_PATH='C:/Windows/Fonts/msyh.ttc'
rng=random.Random(73124)
g=Gate(HERE/'geometry')
def recipe(arch,s):
    p=s['params']
    mode=p.get('sub')
    a=p.get('a')
    if arch=='triangle_angle':
        if mode=='interior':return 'Find the missing interior angle x of this triangle.',f"180 - {p['a1']} - {p['a2']}"
        if mode=='exterior':return 'What is the exterior angle x of the triangle at the extension?',f"{p['a1']} + {p['a3']}"
        if '求顶角' in s['raw_prompt']:return 'The marked sides are equal. Find the vertex angle x.',f"180 - 2 * {p['base']}"
        return 'Two sides have equal lengths as indicated. Find the base angle x.',f"(180 - {p['apex']}) / 2"
    if arch=='lines_angles':
        if mode=='parallel' and not p['same_side']:return 'Two parallel lines are crossed by a transversal. Find the alternate interior angle marked x.',str(a)
        if mode=='right_vertex':return 'A ray divides a right angle. Find the angle labeled x.',f'90 - {a}'
        if mode=='straight':return 'Two adjacent angles form a straight line. What is x?',f'180 - {a}'
        return 'The horizontal lines are parallel. Find the same-side interior angle marked x.',f'180 - {a}'
    if arch=='circle_angles':
        if 'ang' in p:return 'The blue line is tangent at T and O is the center. Find central angle x subtending the chord.',f"2 * {p['ang']}"
        if '求同弧所对圆周角' in s['raw_prompt']:return 'O is the center. What is the inscribed angle x intercepting the marked arc?',f"{p['central']} / 2"
        return 'O is the center. Find the central angle x subtending the same arc as the marked inscribed angle.',f"2 * {p['inscribed']}"
    if arch=='polyomino_grid':
        cells=p['cells']
        if p['ask']=='area':return 'Each small square has unit area. What is the area of the blue figure?',f"sum({list(Counter(x for x,y in cells).values())})"
        shared=sum(abs(x-z)+abs(y-w)==1 for ix,(x,y) in enumerate(cells) for z,w in cells[:ix])
        return 'Each grid cell has side length one. Find the perimeter of the blue shape.',f"4 * {len(cells)} - 2 * {shared}"
    if arch=='concentric_ring_area':return 'What is the shaded area of this annulus divided by pi? Both labels are radii.',f"{p['R']}**2 - {p['r']}**2"
    if arch=='nested_rect_shaded':return 'Find the remaining area after the small rectangle is removed from the large rectangle.',f"{p['ow']} * {p['oh']} - {p['iw']} * {p['ih']}"
    raise ValueError(arch)
seen=set()
with SandboxPool(1) as pool:
    for arch in ['triangle_angle','lines_angles','circle_angles','polyomino_grid','nested_rect_shaded','concentric_ring_area']:
        for j in range(60):
            path=f'images/geometry/{arch}_{j:03d}.png'
            s=geom.render_archetype(arch,rng,g.out/path)
            q,expr=recipe(arch,s)
            key=(q,expr)
            if key in seen:continue
            seen.add(key)
            if 'angle' in arch:q+=' Give the measure in degrees.'
            q+=' Diagram not to scale. Output only the number.'
            code='result = '+expr
            res=pool.eval_math_calc(code)
            assert res['status']=='done' and float(res['result'])==s['ans_float'],(s,expr)
            label=s['correct_letter']
            assert s['options'][ord(label)-65]==s['ans'] and len(set(s['options']))==4
            choices=' '.join(f"{chr(65+i)}. {o}" for i,o in enumerate(s['options']))
            for prompt,t in [('[MATH]\n'+q,s['ans']),(pp.build_math_calc_prompt(q),code),(pp.build_math_choice_prompt(q.removesuffix(' Output only the number.'),choices),label)]:
                g.add(row('math','geometry:'+arch+':'+s['params'].get('sub',s['params'].get('ask','')),prompt,t,path,source='v5_render',archetype=arch,question_id=digest(path),params=s['params'],answer=s['ans']),part='train')
g.save()
