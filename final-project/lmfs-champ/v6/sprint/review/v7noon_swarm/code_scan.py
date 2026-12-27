"""Code-only static audit appended to remote_review.py. Stdout is redacted by construction."""
import ast
import warnings
import zipfile

warnings.simplefilter("ignore", SyntaxWarning)


def tree(text):
    if not isinstance(text, str) or len(text) > 16000:
        return None
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None


def topic(prompt):
    # A fixed translated vocabulary rather than excerpts, free text or identifiers.
    terms = {
        '矩阵': 'matrix matrices grid perimeter', '路径': 'path paths route', '旋转': 'rotate rotation clockwise',
        '行': 'row rows', '列': 'column columns', '边界': 'border boundary', '对角': 'diagonal diagonals',
        '相邻': 'adjacent consecutive neighboring neighbours', '区间': 'interval intervals range ranges',
        '字符串': 'string strings str', '空值': 'empty', '数字': 'digit digits decimal', '大小写': 'case upper uppercase lower lowercase',
        '字母': 'alphabet letter letters alphabetical', '字符': 'character characters chars char', '空白': 'space whitespace spaces',
        '符号': 'punctuation symbols punctuation', '括号': 'brackets balanced balance parentheses', '转换': 'convert conversion',
        '判定': 'true false boolean iff check determine whether', '比较': 'compare comparison equal same',
        '拼接': 'concatenate concatenation concat join', '字典序': 'lexical lexicographic lexicographically',
        '回文': 'palindrome palindromic palindromes', '子串': 'substring substrings', '前缀': 'prefix prefixes',
        '后缀': 'suffix suffixes', '替换': 'replace substitution', '词': 'word words', '元音': 'vowel vowels',
        '反转': 'reverse reversed', '交换': 'swap swaps exchanges', '原序': 'preserve ordering order',
        '排序': 'sort sorted ascending descending', '稳定': 'stable stably', '去重': 'unique distinct',
        '重复': 'duplicate repeated repetition duplicates', '集合': 'set sets union intersection',
        '字符编码': 'ascii unicode ordinal', '位置': 'position positions index indices', '重排': 'permutation permutations rearranging',
        '计数': 'count counts many frequency frequencies times', '组合': 'combination combinations',
        '求和': 'sum sums total', '乘积': 'product multiply multiplication', '小数': 'floating float rounded',
        '数位': 'binary hexadecimal octal', '进制': 'base bases', '素数': 'primes prime primality',
        '偶奇': 'odd even parity', '整数': 'integer integers', '分解': 'factors factor prime factorial divisor divisors',
        '绝对值': 'absolute abs', '平方': 'square squares squared', '幂': 'powers power exponent', '根': 'root roots',
        '余数': 'remainder modular modulo modulus', '整除': 'divisible divide divides', '公因数': 'gcd lcm',
        '正数': 'positive nonnegative', '负数': 'negative', '最大': 'max maximum largest greatest',
        '最小': 'min minimum smallest least', '次序': 'first last second kth', '最长': 'longest shortest',
        '连续': 'contiguous consecutive', '子序列': 'subsequence subsequences subarray subarrays',
        '一维序列': 'list lists array arrays sequence sequences', '映射': 'dict dictionary mapping key keys',
        '配对': 'pairs pair', '元组': 'tuple tuples', '下降': 'descents descent decreasing', '上升': 'increasing',
        '二元': 'zeros ones binary', '缺失': 'missing absent', '模式': 'pattern patterns', '分组': 'group groups',
        '对称': 'symmetry symmetric', '三角': 'triangle triangular', '面积': 'area volume', '斐波那契': 'fibonacci',
        '布尔运算': 'xor bitwise bits bit', '递归': 'recursion recursive', '日期': 'day days date month year years',
        '时间': 'hour hours minute seconds minutes time', '阶数': 'nth sequence', '乘方': 'cube cubic',
        '距离': 'distance', '公差': 'arithmetic progression', '比例': 'ratio percentage', '长度': 'length lengths',
        '子集': 'subset subsets', '嵌套': 'nested sublists sublist inner outer', '和差': 'difference minus',
        '位置约束': 'exactly', '累计': 'cumulative running', '哈希': 'hash counter', '平均': 'mean average',
        '浮点': 'precision', '细分': 'split separated separate', '选择': 'choose remove select delete',
        '加': 'addition adding add plus', '减': 'minus subtraction subtract subtracting', '乘': 'times multiply', '除': 'quotient division',
        '运算符': 'operator operations', '位移': 'shift shifted', '取反': 'negate opposite inverse',
        '不超过': 'exceeding exceed greater', '指定值': 'value given', '单独元素': 'single element elements',
        '等差': 'arithmetic', '交替': 'alternating alternate', '等比': 'geometric', '缺口': 'gap missing',
        '包围': 'inside between bounds', '排列恢复': 'reconstruct original recover', '坐标': 'coordinates point points',
        '中间': 'middle median', '删除': 'eliminate drop removing remove', '标点': 'commas hyphen underscores',
        '分数': 'fraction fractions quotient', '成分': 'components component', '出现次数': 'occurrence occurrences occur occurs appears',
        '模式匹配': 'matches match', '整齐': 'monotone monotonic increasing decreasing ascending descending nondecreasing nonincreasing',
        '至多': 'most', '转置': 'transpose transposed', '交换位': 'flip flipping toggle swaps',
        '对称性': 'mirror reverse palindrome', '左右': 'left right', '高度': 'height volume water', '子列表': 'sublist sublists',
        '下标和': 'indices indexes', '非负': 'nonnegative', '递推': 'term terms tribonacci series recurrence previous sum',
        '重复次数': 'repeated repeats repetition', '权重': 'weights weighted', '众数': 'mode frequent frequently common',
        '复制': 'copy copies clone repeat replicated', '替代': 'replace replacement replacing replaced modified substitute',
        '排除': 'excluding except exclude ignored ignore', '正负号': 'sign signs negative signed', '整除倍数': 'multiple multiples',
        '数对和': 'pairwise combinations pairs', '插入': 'insert insertions insertion', '空白处理': 'tabs whitespace spaces',
        '三': 'three third triple', '两': 'two second double', '递减': 'descending decreasing nonincreasing',
        '限制': 'without nonempty', '布尔列表': 'true false', '数列': 'sequence series terms', '集合运算': 'intersection union difference',
        '展开': 'flatten flattened flattening', '头尾': 'head tail ending beginning', '相同元素': 'identical same',
        '进位': 'carry binary', '集合并': 'combine merge concatenate flattened', '最大最小': 'min max',
        '条目': 'entry entries objects', '抽取': 'take extract', '字典表': 'mapping map dictionary',
        '取值': 'element elements items values', '纵向': 'columns column', '零': 'zero zeros',
        '连续性': 'sequence run runs streak', '单调': 'monotonic strictly trend', '容器乘积': 'cartesian',
        '数独立': 'different distinct', '索引起止': 'inclusive exclusive endpoints', '方向': 'decreasing increasing',
        '替换优先': 'fizz buzz fizzbuzz', '网格布局': 'spiral diagonal magic', '表示': 'represented represent representation',
        '余弦': 'cosine', '平行': 'parallel', '单词替代': 'instead output print prints', '三角约束': 'triangle',
        '项数': 'nth member number terms', '分隔': 'separator separated splitting', '逆序对': 'inversion inversions',
        '原地': 'inplace mutate modifying', '元音约束': 'vowels consonants', '相异': 'distinct unique unequal',
        '全选': 'every each all', '索引点': 'position positions indexed index indexes indices', '空间划分': 'dimension dimensions',
        '二次三次': 'squares cubes powers', '连续块': 'segment contiguous window subarray', '值替换': 'replaced replacement',
        '形状': 'shape row rows dimension', '拼接文本': 'joined joining separated', '特定项': 'multiples divisible',
        '最值': 'highest lowest largest biggest smallest', '递推更新': 'prior previous next', '平方和': 'squared squares',
        '去空': 'empty nonempty', '字母序': 'alphabetical lexicographical', '平铺': 'flat flatten', '差值': 'difference differences',
    }
    terms.update({
        '奇': 'odd', '偶': 'even', '佩尔': 'pell', '卡塔兰': 'catalan', '帕多瓦': 'padovan',
        '卢卡斯': 'lucas', '斐波变体': 'fibo fibbonacci fib tribonacci', '雅各布': 'jacobsthal',
        '错排': 'derangement derangements', '戈洛姆': 'golomb', '贝尔': 'bell', '佩林':'perrin',
        '欧拉数': 'eulerian', '组合数': 'binomial ncr coefficient', '计数因数': 'divisors divisor factors',
        '严格小于': 'less smaller strictly below', '除法': 'divide div division quotient floor modulo mod divmod remainder',
        '求差': 'sub subtract subtraction', '移位':'shift rightshift leftshift', '按位异或':'xor',
        '最小公倍数':'lcm', '索引替换':'update replacing replace', '幂运算':'pow exponent exponential powers power',
        '相乘':'mul multiplication repeated', '重复展开':'expand expanded decode decoding encoded encoding runlength',
        '自然数':'natural', '末项':'final last end', '数字串拼接':'concatenation concatenate largest',
        '原地修改':'place overwrite', '变化':'change modify', '选择顺序':'kth smallest rank position',
        '取绝对值':'absolute abs', '二进制':'binary', '按位':'bitwise', '除数':'factor divisor',
        '替换全体':'whole entire contents modifies elements items', '别名':'reference identity references',
        '切片':'slice slicing', '重复填充':'fill filled reinitialize initialise', '列表操作':'list extend append pop clear',
        '按位互换':'swapping bits positions shift shifted', '循环位移':'cyclic circular rotations rotate',
        '合并区间':'consecutive consecutive_ranges', '优序':'shortlex shortlexicographic',
        '排序排列':'permutations permutation arrangement rearrangement permutations',
        '频数和':'frequency frequencies counts occurrence count', '按键值':'key keys', '选取两次':'twice',
        '总计负':'negative negatives', '等值边界':'strictly smaller lesser little', '取第几':'nth kth term member',
        '最短序列':'minimum shortest', '序数':'sequence sums sequence fibonacci',
        '拼接数':'form formed possible arrangement largest', '序列求和':'series sequence numbers',
        '相同次序':'ascending nondecreasing sorted unique', '互换':'swap interchange',
        '前几项和':'initial starts previous following terms begins next', '等差递增':'increment incremental increasing',
        '非零':'nonzero', '倍数和':'factor multiple divisor', '计算个数':'count many frequency total',
        '斜边':'hypotenuse','几何':'volume rectangle triangle', '多边形':'hexagonal pentagonal polygonal',
        '子数列':'subset subsequence subsequences', '拆分计数':'partition partitions',
        '翻倍':'double doubled twice', '当前值替换':'replaced copies repeats clone', '和分解':'summands represent',
        '字典映射':'mapping frequency occurrence key', '平方判别':'perfect square', '极小负数':'negative',
        '缺号':'missing excluded', '展开嵌套':'nested concatenated flat', '整数除数':'divisor factors factor',
    })
    tokens = set(re.findall('[a-z]+', re.sub('([a-z])([A-Z])',r'\1 \2',prompt).lower()))
    return [tag for tag, words in terms.items() if tokens.intersection(words.split())]


def features(text):
    t = tree(text)
    if not t or not t.body:
        return ["不可解析"]
    pts = list(ast.walk(t))
    result = []
    for cls, label in ((ast.For, '遍历'), (ast.While, '条件循环'), (ast.If, '判断'),
                       (ast.IfExp, '条件表达式'), (ast.comprehension, '推导式'), (ast.Subscript, '下标'),
                       (ast.Slice, '切片'), (ast.Dict, '映射表'), (ast.Set, '集合'), (ast.Mod, '取余'),
                       (ast.BitAnd, '按位与'), (ast.LShift, '左移'), (ast.Mult, '乘法'),
                       (ast.Pow, '乘方'), (ast.FloorDiv, '整除'), (ast.Break, '中断循环')):
        n = sum(isinstance(x,cls) for x in pts)
        if n:
            result.append(label+str(n))
    funcs = {'max':'取最大','min':'取最小','sum':'求和','sorted':'排序','sort':'原位排序','abs':'绝对值',
             'upper':'转大写','lower':'转小写','isupper':'判大写','islower':'判小写','isdigit':'判数字',
             'isascii':'限字符集','isalpha':'判字母','reversed':'反转','ord':'字符编码','chr':'转字符',
             'split':'拆词','join':'合并文本','int':'转整数','set':'集合','map':'逐项映射','zip':'并列遍历',
             'str':'转字符串','enumerate':'带序号遍历','all':'全称判定','any':'存在判定','append':'追加元素',
             'pop':'弹出','reverse':'原位反转','replace':'替换','len':'取长度','count':'计数','index':'取位置',
             'sqrt':'平方根','factorial':'阶乘','prod':'求积','Counter':'频次表','defaultdict':'默认字典',
             'gcd':'公因数','lcm':'公倍数','findall':'正则匹配','combinations':'组合','permutations':'排列',
             'filter':'过滤','dict':'字典','tuple':'元组','bin':'转二进制','round':'舍入','reduce':'归约',
             'floor':'向下取整','ceil':'向上取整','find':'查找','get':'字典查找','values':'取值','keys':'取键',
             'items':'键值对','startswith':'检查前缀','endswith':'检查后缀','add':'集合加入','isqrt':'整数根'}
    for n in pts:
        if isinstance(n,ast.Call):
            key = getattr(n.func,'id',getattr(n.func,'attr',''))
            if key in funcs and funcs[key] not in result:
                result.append(funcs[key])
    for cls, label in ((ast.Add, '加'), (ast.Sub, '减'), (ast.Div, '除'), (ast.BitXor,'异或'),
                       (ast.USub,'取负'), (ast.Eq,'等值'), (ast.NotEq,'异值'), (ast.Gt,'大于'),
                       (ast.Lt,'小于'), (ast.GtE,'大于等于'),(ast.LtE,'小于等于'), (ast.NotIn,'非成员'),
                       (ast.In,'成员'), (ast.ListComp,'列表推导'), (ast.BoolOp,'逻辑'),(ast.Lambda,'匿名函数')):
        if any(isinstance(n,cls) for n in pts):
            result.append(label)
    root=next((x for x in t.body if isinstance(x,ast.FunctionDef)),None)
    if root:
        result.append('参数'+str(len(root.args.args)))
        if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==root.name for n in pts):
            result.append('递归调用')
        if any(isinstance(n,ast.Return) and isinstance(n.value,ast.Tuple) for n in pts):
            result.append('返回元组')
        for z in pts:
            if isinstance(z,ast.BinOp) and isinstance(z.op,ast.Mult):
                if isinstance(z.left,ast.List) or isinstance(z.right,ast.List):
                    result.append('列表复用')
                if isinstance(z.left,ast.Name) and isinstance(z.right,ast.Name):
                    result.append('变量相乘')
            if isinstance(z,ast.Call):
                op=getattr(z.func,'id',getattr(z.func,'attr',''))
                if op in ('clear','extend','insert','pop','append','setdefault','format','find','partition','cumsum','bisect_left','bisect_right'):
                    result.append('操作'+op)
                if op in ('pow','divmod','comb','sum','and_','or_','mul','min','max','le','lt','gt','eq','getitem','xor','replace','reduce','isinstance','all','map','permutations','product'):
                    result.append('操作'+op)
                if op=='sort' and not z.keywords and isinstance(z.func,ast.Attribute) and isinstance(z.func.value,ast.Name):
                    result.append('整列排序')
            if isinstance(z,ast.Compare) and len(z.ops)>1:
                result.append('链比较')
            if isinstance(z,ast.Return) and z.value:
                result.append('输出'+type(z.value).__name__)
            if isinstance(z,ast.For) and isinstance(z.iter,ast.Call) and getattr(z.iter.func,'id','')=='range':
                result.append('索引遍历')
            if isinstance(z,ast.arg):
                refs=sum(isinstance(m,ast.Name) and m.id==z.arg for m in pts)
                if not refs:result.append('有未用参数')
            if isinstance(z,ast.Subscript) and isinstance(z.value,ast.Subscript) and isinstance(z.slice,ast.Name):
                result.append('二维访问')
            if isinstance(z,ast.Subscript) and isinstance(z.ctx,ast.Load) and isinstance(z.slice,ast.BinOp) and isinstance(z.slice.left,ast.Name):
                if isinstance(z.slice.op,ast.Add):result.append('正偏移下标')
                if isinstance(z.slice.op,ast.Sub):result.append('负偏移下标')
            if isinstance(z,ast.BinOp) and isinstance(z.op,ast.Mult) and isinstance(z.left,ast.List):
                if z.left.elts and isinstance(z.left.elts[0],ast.Constant) and z.left.elts[0].value==0:result.append('零初值')
            if isinstance(z,ast.AugAssign) and isinstance(z.op,ast.Add):
                if isinstance(z.value,ast.Constant) and z.value.value==1:result.append('单位计数')
                if isinstance(z.value,ast.Name): result.append('累加变量')
            if isinstance(z,ast.Compare) and len(z.ops)==1 and isinstance(z.ops[0],ast.Eq) and isinstance(z.left,ast.BinOp) and isinstance(z.left.op,ast.Mod) and isinstance(z.comparators[0],ast.Constant):
                result.append('余数为零' if z.comparators[0].value==0 else '余数非零')
            if isinstance(z,ast.Call) and getattr(z.func,'id','')=='permutations':
                result.append('排列迭代')
            if isinstance(z,ast.Subscript) and isinstance(z.slice,ast.Slice) and z.slice.lower and z.slice.upper and ast.dump(z.slice.lower)==ast.dump(z.slice.upper):
                result.append('起止同位空切片')
            if isinstance(z,ast.Assign) and isinstance(z.value,ast.BinOp) and isinstance(z.value.op,ast.Add):
                if sum(isinstance(m,ast.Subscript) for m in ast.walk(z.value))==4:
                    result.append('二维前驱直接相加')
            if isinstance(z,ast.Return) and isinstance(z.value,ast.UnaryOp):
                result.append('返回一元运算')
            if isinstance(z,ast.Return) and isinstance(z.value,ast.Constant):
                result.append('返回常量分支')
    result=list(dict.fromkeys(result))
    if any(isinstance(t,ast.FunctionDef) and all(isinstance(z,ast.If) and not z.orelse for z in t.body)
           for t in t.body):
        result.append('末尾可能落空')
    return result


def read_atom(node):
    if isinstance(node,ast.Constant) and type(node.value) in (str,int,bool,type(None)):
        return node.value
    if isinstance(node,(ast.List,ast.Tuple)):
        return tuple(read_atom(x) for x in node.elts)
    if (isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub)
            and isinstance(node.operand,ast.Constant) and type(node.operand.value) is int):
        return -node.operand.value
    raise ValueError('nonliteral')


def static_tests(r, uid, n):
    first=tree(r['fast'])
    if first is None:
        return {}
    f=next((x for x in first.body if isinstance(x,ast.FunctionDef)),None)
    if f is None:
        return {}
    seen={}; conflicts=set(); source={}; nt=0
    for req in r['requests']:
        if req['max_tokens']!=256:continue
        nt+=1
        for l in req['text'].splitlines():
            if not l.strip().startswith("assert "):continue
            stmt=tree(l.strip())
            if not stmt or len(stmt.body)!=1 or not isinstance(stmt.body[0],ast.Assert):continue
            e=stmt.body[0].test
            if not isinstance(e,ast.Compare) or len(e.ops)!=1 or not isinstance(e.ops[0],ast.Eq):continue
            c,v=e.left,e.comparators[0]
            if isinstance(v,ast.Call):c,v=v,c
            if not isinstance(c,ast.Call) or not isinstance(c.func,ast.Name) or c.func.id!=f.name:continue
            if len(c.args)!=len(f.args.args) or c.keywords:continue
            try:
                pair=([read_atom(x) for x in c.args],read_atom(v))
            except ValueError:continue
            k=ast.dump(c)
            source.setdefault(k,nt)
            if seen.setdefault(k,pair)!=pair:conflicts.add(k)
    batch=[v for k,v in seen.items() if k not in conflicts]
    if n!=len(batch):return {}
    out=Counter(kept=n)
    origins=[source[k] for k in seen if k not in conflicts]
    legal=[]
    for args,y in batch:
        try:
            first=args[0]
            ok=True
            out['empty_arg']+=any(isinstance(z,(str,tuple)) and len(z)==0 for z in args)
            out['neg_arg']+=any(type(z)==int and z<0 for z in args)
            out['repeat_arg']+=isinstance(first,(str,tuple)) and len(set(first))<len(first)
            if uid=='6b636c7e280d':
                out['outside_fast']+=abs(args[1])>14
                out['outside_second']+=abs(args[1])>20
            elif uid=='829c1f2450b8':
                out['two_dims']+=bool(first and len(first)>1 and min(map(len,first))>1)
            elif uid=='84570e58dec1':
                out['unbalanced']+=first.count('[')!=first.count(']')
                ok=first.count('[')==first.count(']')
            elif uid=='898ea0a94f2c':
                out['discriminator']+=any(not x.isascii() and (x.isupper() or x.islower() or x.isdigit()) for x in first)
            elif uid=='dd89e3ddc624':
                v=args[1]
                same=len(v)==len(first) and len(set(v))==len(set(first))==len(set(zip(*args)))
                out['renamed']+=v!=first and same
                out['wrong_rename']+=v!=first and same and y is False
                out['literal_agreement']+=((v==first)==y)
            elif uid=='e4543f1d80e7':
                out['negative_expected']+=y<0
                ok=y>=0
            elif uid=='131a426ae685':
                out['range_failure']+=not 0<=args[1]<first
                ok=0<=args[1]<first
            elif uid=='c05023b0b83e':
                out['compatible_shape']+=0<=args[1]<len(first) and all(len(z)==len(first) for z in first)
                ok=0<=args[1]<len(first) and all(len(z)==len(first) for z in first)
            elif uid=='a6cb6d6214cc':
                out['outside_domain']+=len(set(first))!=len(first) or not all(0<=z<=len(first)for z in first)
                ok=len(set(first))==len(first) and all(0<=z<=len(first)for z in first)
            legal.append(ok)
        except (IndexError,TypeError,AttributeError):
            return {}
    V=r['diagnostics']['verify']['meta']
    if V['clusters'] and nt==3:
        base=next(c['pass_mask'] for c in V['clusters'] if c['contains_c0'])
        out['preserved_T2']=origins.count(3)
        for c in V['clusters']:
            m=c['pass_mask']
            out['legal_'+c['source']]=sum(x and y for x,y in zip(m,legal))
            out['wins_T2_'+c['source']]=sum(x and not y and j==3 for x,y,j in zip(m,base,origins))
    return dict(out)


def inspect_row(r, graded, uid):
    d = r["diagnostics"]
    meta = d["verify"]["meta"]
    diag = meta["diagnostics"]
    clusters = meta["clusters"]
    first = r["fast"]
    final = r["final"]
    requests = r["requests"]
    branches = [t for t in requests if t["stage"] == "branch" and t["max_tokens"] in (512,640)]
    assert len(branches) == 6 and not meta["tests_used"]["gold"] and not meta["tests_used"]["silver"]
    slots={"FAST":first, **{"C"+str(i):s["text"] for i,s in enumerate(branches)}}
    assert diag["protected_source"] in slots
    assert all(c["source"] in slots and set(c["members"])<=slots.keys() for c in clusters)
    assert r["final_grade"] in ("correct","wrong") and r["fast_grade"] in ("correct","wrong")
    out = dict(f=r["fast_grade"]=="correct", g=r["final_grade"]=="correct",
               v=meta["valid_candidates"], n=meta["tests_used"]["bronze"],
               d=diag["duplicate_asts"], b=diag["protected_source"], m=round(diag["elapsed_s"]*1000),
               cut=[s["max_tokens"] for s in requests if s["finish_reason"]=="length"],
               seen=[k for k,z in slots.items() if z in graded], fs=features(first), cs=[])
    out["q"]=sum(req['max_tokens']==256 for req in requests)
    out["reject"]=sum(diag["dropped_counts"].values())
    out["none"]=diag["dropped_counts"].get("all_candidates_failed_bronze",0)
    out["conf"]=diag["dropped_counts"].get("conflicting_expected",0)
    out["dup"]=diag["dropped_counts"].get("duplicate_input",0)
    out["tests"]=static_tests(r,uid,out["n"])
    out["c"]="FAST"
    if clusters:
        base, = [c for c in clusters if c["contains_c0"]]
        accept=[]
        for c in clusters:
            before,after = base['pass_mask'],c['pass_mask']
            assert len(before)==len(after)==out['n'] and sum(after)==c['bronze_pass']
            up = sum(not x and y for x,y in zip(before,after))
            down = sum(x and not y for x,y in zip(before,after))
            if up>=2 and not down:
                accept.append(c)
            out['cs'].append([c["source"],c["members"],c["bronze_pass"],up,down,c["score"]])
        if accept:
            out['c']=max(accept,key=lambda c:(c['bronze_pass'],c['score']))['source']
    assert slots[out['c']]==final
    if not out['g'] or out['c']!='FAST' or uid=='898ea0a94f2c':
        out["alt"]=[features(z["text"]) for z in branches]
    return out


items = {}
with zipfile.ZipFile("../gen2_dev_only.zip") as z:
    for key, left, right in pairs("code"):
        _, bank, index = left["id"].split("-")
        prompt = json.loads(z.read(f"dev/{bank}/cards.json"))[int(index)-1]["prompt"]
        known={r[stage] for r in (left,right) for stage in ("fast","final") if r[stage+"_grade"]=="correct"}
        items[key]=[topic(prompt),inspect_row(left,known,key),inspect_row(right,known,key),
                    left["fast"]==right["fast"],left["final"]==right["final"]]
assert len(items)==56
print(json.dumps(items,ensure_ascii=False,separators=(",",":")))
