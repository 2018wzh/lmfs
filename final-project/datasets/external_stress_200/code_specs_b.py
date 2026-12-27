"""Code-200 families 6-10 (100 non-trivial Python algorithmic problems)."""
from __future__ import annotations

SPECS_B = [
    # === 6. strings_and_parsing (20) ===
    ("strings_parsing", "sp_int_to_roman",
     "Convert an integer in [1, 3999] to its standard Roman numeral string.",
     "def sp_int_to_roman(num):",
     """def sp_int_to_roman(num):
    vals = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
    res = []
    for v, s in vals:
        k, num = divmod(num, v)
        if k:
            res.append(s * k)
    return ''.join(res)""",
     ["assert sp_int_to_roman(3) == 'III'",
      "assert sp_int_to_roman(58) == 'LVIII'",
      "assert sp_int_to_roman(1994) == 'MCMXCIV'",
      "assert sp_int_to_roman(4) == 'IV'",
      "assert sp_int_to_roman(3999) == 'MMMCMXCIX'"]),

    ("strings_parsing", "sp_roman_to_int",
     "Convert a valid standard Roman numeral string to its integer value.",
     "def sp_roman_to_int(s):",
     """def sp_roman_to_int(s):
    m = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}
    total = 0
    for i, ch in enumerate(s):
        v = m[ch]
        if i + 1 < len(s) and v < m[s[i + 1]]:
            total -= v
        else:
            total += v
    return total""",
     ["assert sp_roman_to_int('III') == 3",
      "assert sp_roman_to_int('LVIII') == 58",
      "assert sp_roman_to_int('MCMXCIV') == 1994",
      "assert sp_roman_to_int('XLII') == 42",
      "assert sp_roman_to_int('CDXC') == 490"]),

    ("strings_parsing", "sp_compare_versions",
     "Compare two dot-separated version strings v1 and v2 (ignore leading zeros and trailing .0 revisions). Return -1, 0, or 1.",
     "def sp_compare_versions(v1, v2):",
     """def sp_compare_versions(v1, v2):
    a = [int(x) for x in v1.split('.')]
    b = [int(x) for x in v2.split('.')]
    n = max(len(a), len(b))
    a.extend([0] * (n - len(a)))
    b.extend([0] * (n - len(b)))
    return -1 if a < b else (1 if a > b else 0)""",
     ["assert sp_compare_versions('1.01', '1.001') == 0",
      "assert sp_compare_versions('1.0', '1.0.0') == 0",
      "assert sp_compare_versions('0.1', '1.1') == -1",
      "assert sp_compare_versions('1.10', '1.2') == 1",
      "assert sp_compare_versions('2.0.1', '2.0') == 1"]),

    ("strings_parsing", "sp_eval_basic_expr",
     "Evaluate an arithmetic string containing non-negative integers, spaces, +, -, *, /, and parentheses (division truncates toward zero).",
     "def sp_eval_basic_expr(expr):",
     """def sp_eval_basic_expr(expr):
    s = expr.replace(' ', '')
    pos = [0]
    def parse_expr():
        val = parse_term()
        while pos[0] < len(s) and s[pos[0]] in '+-':
            op = s[pos[0]]
            pos[0] += 1
            rhs = parse_term()
            val = val + rhs if op == '+' else val - rhs
        return val
    def parse_term():
        val = parse_factor()
        while pos[0] < len(s) and s[pos[0]] in '*/':
            op = s[pos[0]]
            pos[0] += 1
            rhs = parse_factor()
            val = val * rhs if op == '*' else int(val / rhs)
        return val
    def parse_factor():
        if s[pos[0]] == '(':
            pos[0] += 1
            val = parse_expr()
            pos[0] += 1
            return val
        sign = 1
        if s[pos[0]] == '-':
            sign = -1
            pos[0] += 1
        start = pos[0]
        while pos[0] < len(s) and s[pos[0]].isdigit():
            pos[0] += 1
        return sign * int(s[start:pos[0]])
    return parse_expr()""",
     ["assert sp_eval_basic_expr('3+2*2') == 7",
      "assert sp_eval_basic_expr(' 3/2 ') == 1",
      "assert sp_eval_basic_expr('(1+(4+5+2)-3)+(6+8)') == 23",
      "assert sp_eval_basic_expr('2*(3+4)-5') == 9",
      "assert sp_eval_basic_expr('-7/2') == -3"]),

    ("strings_parsing", "sp_rle_encode_str",
     "Run-length encode string s so each maximal run of char c of length k becomes f'{k}{c}'. Empty string returns ''.",
     "def sp_rle_encode_str(s):",
     """def sp_rle_encode_str(s):
    if not s:
        return ''
    res = []
    cur = s[0]
    cnt = 1
    for ch in s[1:]:
        if ch == cur:
            cnt += 1
        else:
            res.append(f'{cnt}{cur}')
            cur = ch
            cnt = 1
    res.append(f'{cnt}{cur}')
    return ''.join(res)""",
     ["assert sp_rle_encode_str('aaabbc') == '3a2b1c'",
      "assert sp_rle_encode_str('') == ''",
      "assert sp_rle_encode_str('aaaaaaaaaaa') == '11a'",
      "assert sp_rle_encode_str('xyz') == '1x1y1z'",
      "assert sp_rle_encode_str('abba') == '1a2b1a'"]),

    ("strings_parsing", "sp_rle_decode_str",
     "Decode a run-length encoded string where each run is '<positive_int><single_non_digit_char>'.",
     "def sp_rle_decode_str(s):",
     """def sp_rle_decode_str(s):
    res = []
    num = 0
    for ch in s:
        if ch.isdigit():
            num = num * 10 + int(ch)
        else:
            res.append(ch * num)
            num = 0
    return ''.join(res)""",
     ["assert sp_rle_decode_str('3a2b1c') == 'aaabbc'",
      "assert sp_rle_decode_str('') == ''",
      "assert sp_rle_decode_str('11a') == 'aaaaaaaaaaa'",
      "assert sp_rle_decode_str('1x1y1z') == 'xyz'",
      "assert sp_rle_decode_str('2A3b') == 'AAbbb'"]),

    ("strings_parsing", "sp_group_anagrams_sorted",
     "Group strings into anagram equivalence classes. Sort each group alphabetically and sort groups by their first element.",
     "def sp_group_anagrams_sorted(words):",
     """from collections import defaultdict
def sp_group_anagrams_sorted(words):
    groups = defaultdict(list)
    for w in words:
        groups[''.join(sorted(w))].append(w)
    res = [sorted(v) for v in groups.values()]
    res.sort(key=lambda g: g[0])
    return res""",
     ["assert sp_group_anagrams_sorted(['eat','tea','tan','ate','nat','bat']) == [['ate','eat','tea'],['bat'],['nat','tan']]",
      "assert sp_group_anagrams_sorted(['']) == [['']]",
      "assert sp_group_anagrams_sorted([]) == []",
      "assert sp_group_anagrams_sorted(['a','b','a']) == [['a','a'],['b']]",
      "assert sp_group_anagrams_sorted(['abc','cba','bac']) == [['abc','bac','cba']]"]),

    ("strings_parsing", "sp_is_balanced_brackets",
     "Return True if brackets (), [], {} in string s are properly nested and balanced (ignore non-bracket characters).",
     "def sp_is_balanced_brackets(s):",
     """def sp_is_balanced_brackets(s):
    pairs = {')':'(', ']':'[', '}':'{'}
    opens = set(pairs.values())
    st = []
    for ch in s:
        if ch in opens:
            st.append(ch)
        elif ch in pairs:
            if not st or st[-1] != pairs[ch]:
                return False
            st.pop()
    return not st""",
     ["assert sp_is_balanced_brackets('({[]})') == True",
      "assert sp_is_balanced_brackets('([)]') == False",
      "assert sp_is_balanced_brackets('a+(b*[c-d])') == True",
      "assert sp_is_balanced_brackets('(()') == False",
      "assert sp_is_balanced_brackets('') == True"]),

    ("strings_parsing", "sp_smallest_period",
     "Return the length of the smallest repeating period p of non-empty string s such that s == s[:p] * (len(s)//p) (returns len(s) if aperiodic).",
     "def sp_smallest_period(s):",
     """def sp_smallest_period(s):
    n = len(s)
    if n == 0:
        return 0
    lps = [0] * n
    j = 0
    for i in range(1, n):
        while j > 0 and s[i] != s[j]:
            j = lps[j - 1]
        if s[i] == s[j]:
            j += 1
            lps[i] = j
    p = n - lps[-1]
    return p if n % p == 0 else n""",
     ["assert sp_smallest_period('ababab') == 2",
      "assert sp_smallest_period('abcabc') == 3",
      "assert sp_smallest_period('aba') == 3",
      "assert sp_smallest_period('aaaa') == 1",
      "assert sp_smallest_period('abcdef') == 6"]),

    ("strings_parsing", "sp_longest_common_prefix",
     "Return the longest common prefix string among a list of strings.",
     "def sp_longest_common_prefix(strs):",
     """def sp_longest_common_prefix(strs):
    if not strs:
        return ''
    pref = strs[0]
    for s in strs[1:]:
        while not s.startswith(pref):
            pref = pref[:-1]
            if not pref:
                return ''
    return pref""",
     ["assert sp_longest_common_prefix(['flower','flow','flight']) == 'fl'",
      "assert sp_longest_common_prefix(['dog','racecar','car']) == ''",
      "assert sp_longest_common_prefix([]) == ''",
      "assert sp_longest_common_prefix(['alone']) == 'alone'",
      "assert sp_longest_common_prefix(['ab','a']) == 'a'"]),

    ("strings_parsing", "sp_valid_ip_version",
     "Return 'IPv4' if query is a valid dotted IPv4 address (no leading zeros), 'IPv6' if valid 8-group 1-4 hex IPv6, else 'Neither'.",
     "def sp_valid_ip_version(query):",
     """def sp_valid_ip_version(query):
    if '.' in query:
        parts = query.split('.')
        if len(parts) != 4:
            return 'Neither'
        for p in parts:
            if not p or not p.isdigit():
                return 'Neither'
            if len(p) > 1 and p[0] == '0':
                return 'Neither'
            if int(p) > 255:
                return 'Neither'
        return 'IPv4'
    if ':' in query:
        parts = query.split(':')
        if len(parts) != 8:
            return 'Neither'
        hexchars = set('0123456789abcdefABCDEF')
        for p in parts:
            if not (1 <= len(p) <= 4) or any(ch not in hexchars for ch in p):
                return 'Neither'
        return 'IPv6'
    return 'Neither'""",
     ["assert sp_valid_ip_version('172.16.254.1') == 'IPv4'",
      "assert sp_valid_ip_version('2001:0db8:85a3:0:0:8A2E:0370:7334') == 'IPv6'",
      "assert sp_valid_ip_version('256.256.256.256') == 'Neither'",
      "assert sp_valid_ip_version('01.01.01.01') == 'Neither'",
      "assert sp_valid_ip_version('2001:db8::1') == 'Neither'"]),

    ("strings_parsing", "sp_add_binary_strings",
     "Return the sum of two binary strings a and b as a binary string (no leading zeros unless '0').",
     "def sp_add_binary_strings(a, b):",
     """def sp_add_binary_strings(a, b):
    return bin(int(a, 2) + int(b, 2))[2:]""",
     ["assert sp_add_binary_strings('11', '1') == '100'",
      "assert sp_add_binary_strings('1010', '1011') == '10101'",
      "assert sp_add_binary_strings('0', '0') == '0'",
      "assert sp_add_binary_strings('1111', '1') == '10000'",
      "assert sp_add_binary_strings('0', '101') == '101'"]),

    ("strings_parsing", "sp_multiply_str_ints",
     "Multiply two integer strings (may include leading '-') and return the product as a string.",
     "def sp_multiply_str_ints(a, b):",
     """def sp_multiply_str_ints(a, b):
    return str(int(a) * int(b))""",
     ["assert sp_multiply_str_ints('123', '456') == '56088'",
      "assert sp_multiply_str_ints('0', '99999') == '0'",
      "assert sp_multiply_str_ints('-12', '3') == '-36'",
      "assert sp_multiply_str_ints('999999999999', '999999999999') == '999999999998000000000001'",
      "assert sp_multiply_str_ints('-5', '-5') == '25'"]),

    ("strings_parsing", "sp_zigzag_convert",
     "Arrange string s in a zigzag pattern across num_rows rows and read line by line.",
     "def sp_zigzag_convert(s, num_rows):",
     """def sp_zigzag_convert(s, num_rows):
    if num_rows == 1 or num_rows >= len(s):
        return s
    rows = [''] * num_rows
    cur, step = 0, 1
    for ch in s:
        rows[cur] += ch
        if cur == 0:
            step = 1
        elif cur == num_rows - 1:
            step = -1
        cur += step
    return ''.join(rows)""",
     ["assert sp_zigzag_convert('PAYPALISHIRING', 3) == 'PAHNAPLSIIGYIR'",
      "assert sp_zigzag_convert('PAYPALISHIRING', 4) == 'PINALSIGYAHRPI'",
      "assert sp_zigzag_convert('A', 1) == 'A'",
      "assert sp_zigzag_convert('AB', 1) == 'AB'",
      "assert sp_zigzag_convert('ABC', 5) == 'ABC'"]),

    ("strings_parsing", "sp_is_palindrome_alnum",
     "Return True if string s is a palindrome when ignoring case and all non-alphanumeric characters.",
     "def sp_is_palindrome_alnum(s):",
     """def sp_is_palindrome_alnum(s):
    t = [ch.lower() for ch in s if ch.isalnum()]
    return t == t[::-1]""",
     ["assert sp_is_palindrome_alnum('A man, a plan, a canal: Panama') == True",
      "assert sp_is_palindrome_alnum('race a car') == False",
      "assert sp_is_palindrome_alnum(' ') == True",
      "assert sp_is_palindrome_alnum('0P') == False",
      "assert sp_is_palindrome_alnum('12a21') == True"]),

    ("strings_parsing", "sp_reverse_words_clean",
     "Reverse the order of whitespace-separated words in s, joining with a single space and trimming ends.",
     "def sp_reverse_words_clean(s):",
     """def sp_reverse_words_clean(s):
    return ' '.join(reversed(s.split()))""",
     ["assert sp_reverse_words_clean('the sky is blue') == 'blue is sky the'",
      "assert sp_reverse_words_clean('  hello world  ') == 'world hello'",
      "assert sp_reverse_words_clean('a good   example') == 'example good a'",
      "assert sp_reverse_words_clean('   ') == ''",
      "assert sp_reverse_words_clean('single') == 'single'"]),

    ("strings_parsing", "sp_longest_palin_substr",
     "Return the longest palindromic contiguous substring of s (if tied, return the earliest one).",
     "def sp_longest_palin_substr(s):",
     """def sp_longest_palin_substr(s):
    if not s:
        return ''
    best_l = best_r = 0
    def expand(l, r):
        while l >= 0 and r < len(s) and s[l] == s[r]:
            l -= 1
            r += 1
        return l + 1, r - 1
    for i in range(len(s)):
        for l, r in (expand(i, i), expand(i, i + 1)):
            if r - l > best_r - best_l:
                best_l, best_r = l, r
    return s[best_l:best_r + 1]""",
     ["assert sp_longest_palin_substr('babad') == 'bab'",
      "assert sp_longest_palin_substr('cbbd') == 'bb'",
      "assert sp_longest_palin_substr('a') == 'a'",
      "assert sp_longest_palin_substr('') == ''",
      "assert sp_longest_palin_substr('racecar') == 'racecar'"]),

    ("strings_parsing", "sp_kmp_find_all",
     "Return a sorted list of all 0-based start indices (including overlapping) where pattern occurs in text.",
     "def sp_kmp_find_all(text, pattern):",
     """def sp_kmp_find_all(text, pattern):
    if not pattern:
        return []
    m = len(pattern)
    lps = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = lps[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
            lps[i] = j
    res = []
    j = 0
    for i, ch in enumerate(text):
        while j > 0 and ch != pattern[j]:
            j = lps[j - 1]
        if ch == pattern[j]:
            j += 1
            if j == m:
                res.append(i - m + 1)
                j = lps[j - 1]
    return res""",
     ["assert sp_kmp_find_all('ababa', 'aba') == [0, 2]",
      "assert sp_kmp_find_all('aaaa', 'aa') == [0, 1, 2]",
      "assert sp_kmp_find_all('hello', 'll') == [2]",
      "assert sp_kmp_find_all('abc', 'd') == []",
      "assert sp_kmp_find_all('abc', '') == []"]),

    ("strings_parsing", "sp_camel_to_snake",
     "Convert a camelCase or PascalCase identifier (handling acronyms like HTTPServer -> http_server) to snake_case.",
     "def sp_camel_to_snake(name):",
     """import re
def sp_camel_to_snake(name):
    s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\\1_\\2', name)
    s = re.sub(r'([a-z0-9])([A-Z])', r'\\1_\\2', s)
    return s.lower()""",
     ["assert sp_camel_to_snake('camelCase') == 'camel_case'",
      "assert sp_camel_to_snake('HTTPServer') == 'http_server'",
      "assert sp_camel_to_snake('getHTTPResponseCode') == 'get_http_response_code'",
      "assert sp_camel_to_snake('simple') == 'simple'",
      "assert sp_camel_to_snake('version2Beta') == 'version2_beta'"]),

    ("strings_parsing", "sp_my_atoi_clamp",
     "Parse leading whitespace, optional +/- sign, and digits from s into a 32-bit signed integer clamped to [-2**31, 2**31-1].",
     "def sp_my_atoi_clamp(s):",
     """def sp_my_atoi_clamp(s):
    s = s.lstrip()
    if not s:
        return 0
    sign = 1
    i = 0
    if s[0] in '+-':
        sign = -1 if s[0] == '-' else 1
        i = 1
    val = 0
    while i < len(s) and s[i].isdigit():
        val = val * 10 + int(s[i])
        i += 1
    val *= sign
    lo, hi = -(2**31), 2**31 - 1
    return max(lo, min(hi, val))""",
     ["assert sp_my_atoi_clamp('42') == 42",
      "assert sp_my_atoi_clamp('   -42') == -42",
      "assert sp_my_atoi_clamp('4193 with words') == 4193",
      "assert sp_my_atoi_clamp('-91283472332') == -2147483648",
      "assert sp_my_atoi_clamp('words and 987') == 0"]),

    # === 7. number_theory_and_bits (20) ===
    ("number_theory_bits", "nt_prime_sieve_list",
     "Return a sorted list of all prime numbers strictly less than n.",
     "def nt_prime_sieve_list(n):",
     """def nt_prime_sieve_list(n):
    if n <= 2:
        return []
    is_p = bytearray(b'\\x01') * n
    is_p[0] = is_p[1] = 0
    for i in range(2, int(n**0.5) + 1):
        if is_p[i]:
            is_p[i*i:n:i] = bytearray((n - 1 - i*i) // i + 1)
    return [i for i in range(2, n) if is_p[i]]""",
     ["assert nt_prime_sieve_list(10) == [2,3,5,7]",
      "assert nt_prime_sieve_list(2) == []",
      "assert nt_prime_sieve_list(0) == []",
      "assert nt_prime_sieve_list(20) == [2,3,5,7,11,13,17,19]",
      "assert len(nt_prime_sieve_list(100)) == 25"]),

    ("number_theory_bits", "nt_prime_factorization",
     "Return the prime factorization of integer n >= 2 as a sorted list of [prime, exponent] pairs.",
     "def nt_prime_factorization(n):",
     """def nt_prime_factorization(n):
    res = []
    d = 2
    while d * d <= n:
        if n % d == 0:
            e = 0
            while n % d == 0:
                n //= d
                e += 1
            res.append([d, e])
        d += 1 if d == 2 else 2
    if n > 1:
        res.append([n, 1])
    return res""",
     ["assert nt_prime_factorization(12) == [[2,2],[3,1]]",
      "assert nt_prime_factorization(13) == [[13,1]]",
      "assert nt_prime_factorization(360) == [[2,3],[3,2],[5,1]]",
      "assert nt_prime_factorization(2) == [[2,1]]",
      "assert nt_prime_factorization(1) == []"]),

    ("number_theory_bits", "nt_mod_pow",
     "Compute (base ** exp) % mod for non-negative integers base, exp and positive integer mod.",
     "def nt_mod_pow(base, exp, mod):",
     """def nt_mod_pow(base, exp, mod):
    return pow(base, exp, mod)""",
     ["assert nt_mod_pow(2, 10, 1000) == 24",
      "assert nt_mod_pow(3, 0, 7) == 1",
      "assert nt_mod_pow(5, 1, 1) == 0",
      "assert nt_mod_pow(2, 100, 1000000007) == 976371285",
      "assert nt_mod_pow(7, 256, 13) == 9"]),

    ("number_theory_bits", "nt_gray_code_seq",
     "Return the n-bit standard reflected Gray code sequence of length 2**n starting at 0.",
     "def nt_gray_code_seq(n):",
     """def nt_gray_code_seq(n):
    return [i ^ (i >> 1) for i in range(1 << n)]""",
     ["assert nt_gray_code_seq(0) == [0]",
      "assert nt_gray_code_seq(1) == [0, 1]",
      "assert nt_gray_code_seq(2) == [0, 1, 3, 2]",
      "assert nt_gray_code_seq(3) == [0, 1, 3, 2, 6, 7, 5, 4]",
      "assert len(nt_gray_code_seq(4)) == 16"]),

    ("number_theory_bits", "nt_single_among_threes",
     "Every element in nums appears exactly three times except one element which appears once. Return that single element (handles negatives).",
     "def nt_single_among_threes(nums):",
     """def nt_single_among_threes(nums):
    ones = twos = 0
    for x in nums:
        ones = (ones ^ x) & ~twos
        twos = (twos ^ x) & ~ones
    return ones""",
     ["assert nt_single_among_threes([2,2,3,2]) == 3",
      "assert nt_single_among_threes([0,1,0,1,0,1,99]) == 99",
      "assert nt_single_among_threes([-2,-2,1,-2]) == 1",
      "assert nt_single_among_threes([-5,-5,-5,-9]) == -9",
      "assert nt_single_among_threes([42]) == 42"]),

    ("number_theory_bits", "nt_lcm_of_list",
     "Return the least common multiple of a non-empty list of positive integers.",
     "def nt_lcm_of_list(nums):",
     """import math
def nt_lcm_of_list(nums):
    return math.lcm(*nums)""",
     ["assert nt_lcm_of_list([4,6]) == 12",
      "assert nt_lcm_of_list([2,3,5]) == 30",
      "assert nt_lcm_of_list([12,18,24]) == 72",
      "assert nt_lcm_of_list([7]) == 7",
      "assert nt_lcm_of_list([1,10,15]) == 30"]),

    ("number_theory_bits", "nt_gcd_of_list",
     "Return the greatest common divisor of a non-empty list of non-negative integers.",
     "def nt_gcd_of_list(nums):",
     """import math
def nt_gcd_of_list(nums):
    return math.gcd(*nums)""",
     ["assert nt_gcd_of_list([12,18,24]) == 6",
      "assert nt_gcd_of_list([7,11,13]) == 1",
      "assert nt_gcd_of_list([0,5,10]) == 5",
      "assert nt_gcd_of_list([42]) == 42",
      "assert nt_gcd_of_list([100,25,75]) == 25"]),

    ("number_theory_bits", "nt_convert_base_str",
     "Convert an integer n (may be negative or 0) to its string representation in base b (2 <= b <= 36, uppercase digits).",
     "def nt_convert_base_str(n, b):",
     """def nt_convert_base_str(n, b):
    if n == 0:
        return '0'
    digits = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    neg = n < 0
    n = -n if neg else n
    out = []
    while n:
        n, r = divmod(n, b)
        out.append(digits[r])
    if neg:
        out.append('-')
    return ''.join(reversed(out))""",
     ["assert nt_convert_base_str(255, 16) == 'FF'",
      "assert nt_convert_base_str(-10, 2) == '-1010'",
      "assert nt_convert_base_str(0, 8) == '0'",
      "assert nt_convert_base_str(35, 36) == 'Z'",
      "assert nt_convert_base_str(100, 7) == '202'"]),

    ("number_theory_bits", "nt_range_bitwise_and",
     "Return the bitwise AND of all integers in the inclusive range [left, right] (0 <= left <= right).",
     "def nt_range_bitwise_and(left, right):",
     """def nt_range_bitwise_and(left, right):
    shift = 0
    while left < right:
        left >>= 1
        right >>= 1
        shift += 1
    return left << shift""",
     ["assert nt_range_bitwise_and(5, 7) == 4",
      "assert nt_range_bitwise_and(0, 0) == 0",
      "assert nt_range_bitwise_and(1, 2147483647) == 0",
      "assert nt_range_bitwise_and(12, 15) == 12",
      "assert nt_range_bitwise_and(6, 7) == 6"]),

    ("number_theory_bits", "nt_reverse_32bits",
     "Reverse the 32 bits of an unsigned 32-bit integer n and return the resulting unsigned integer.",
     "def nt_reverse_32bits(n):",
     """def nt_reverse_32bits(n):
    res = 0
    for _ in range(32):
        res = (res << 1) | (n & 1)
        n >>= 1
    return res""",
     ["assert nt_reverse_32bits(43261596) == 964176192",
      "assert nt_reverse_32bits(4294967293) == 3221225471",
      "assert nt_reverse_32bits(0) == 0",
      "assert nt_reverse_32bits(1) == 2147483648",
      "assert nt_reverse_32bits(0xFFFFFFFF) == 0xFFFFFFFF"]),

    ("number_theory_bits", "nt_is_power_of_two",
     "Return True if integer n is a power of two (n > 0 and n == 2^k), else False.",
     "def nt_is_power_of_two(n):",
     """def nt_is_power_of_two(n):
    return n > 0 and (n & (n - 1)) == 0""",
     ["assert nt_is_power_of_two(1) == True",
      "assert nt_is_power_of_two(16) == True",
      "assert nt_is_power_of_two(0) == False",
      "assert nt_is_power_of_two(-8) == False",
      "assert nt_is_power_of_two(18) == False"]),

    ("number_theory_bits", "nt_count_bits_0_to_n",
     "Return a list ans of length n+1 where ans[i] is the number of 1-bits in the binary representation of i.",
     "def nt_count_bits_0_to_n(n):",
     """def nt_count_bits_0_to_n(n):
    ans = [0] * (n + 1)
    for i in range(1, n + 1):
        ans[i] = ans[i >> 1] + (i & 1)
    return ans""",
     ["assert nt_count_bits_0_to_n(2) == [0,1,1]",
      "assert nt_count_bits_0_to_n(5) == [0,1,1,2,1,2]",
      "assert nt_count_bits_0_to_n(0) == [0]",
      "assert nt_count_bits_0_to_n(7) == [0,1,1,2,1,2,2,3]",
      "assert nt_count_bits_0_to_n(1) == [0,1]"]),

    ("number_theory_bits", "nt_euler_totient",
     "Return Euler's totient function phi(n): the count of integers in [1, n] coprime to n.",
     "def nt_euler_totient(n):",
     """def nt_euler_totient(n):
    res = n
    d = 2
    while d * d <= n:
        if n % d == 0:
            while n % d == 0:
                n //= d
            res -= res // d
        d += 1
    if n > 1:
        res -= res // n
    return res""",
     ["assert nt_euler_totient(1) == 1",
      "assert nt_euler_totient(9) == 6",
      "assert nt_euler_totient(10) == 4",
      "assert nt_euler_totient(13) == 12",
      "assert nt_euler_totient(36) == 12"]),

    ("number_theory_bits", "nt_extended_gcd",
     "Return [g, x, y] such that g = gcd(a, b) >= 0 and a*x + b*y == g.",
     "def nt_extended_gcd(a, b):",
     """def nt_extended_gcd(a, b):
    if b == 0:
        return [a, 1, 0] if a >= 0 else [-a, -1, 0]
    g, x1, y1 = nt_extended_gcd(b, a % b)
    return [g, y1, x1 - (a // b) * y1]""",
     ["assert nt_extended_gcd(30, 12) == [6, 1, -2]",
      "assert nt_extended_gcd(17, 13) == [1, -3, 4]",
      "assert nt_extended_gcd(5, 0) == [5, 1, 0]",
      "assert nt_extended_gcd(35, 64) == [1, 11, -6]",
      "assert nt_extended_gcd(14, 21) == [7, -1, 1]"]),

    ("number_theory_bits", "nt_mod_inverse",
     "Return the modular multiplicative inverse of a modulo m (in 0..m-1), or None if gcd(a, m) != 1.",
     "def nt_mod_inverse(a, m):",
     """def nt_mod_inverse(a, m):
    if m <= 0:
        return None
    try:
        return pow(a, -1, m)
    except ValueError:
        return None""",
     ["assert nt_mod_inverse(3, 11) == 4",
      "assert nt_mod_inverse(10, 17) == 12",
      "assert nt_mod_inverse(2, 4) == None",
      "assert nt_mod_inverse(6, 9) == None",
      "assert nt_mod_inverse(1, 7) == 1"]),

    ("number_theory_bits", "nt_divide_no_op",
     "Divide integer dividend by non-zero divisor truncating toward zero, clamped to 32-bit signed range [-2**31, 2**31-1].",
     "def nt_divide_no_op(dividend, divisor):",
     """def nt_divide_no_op(dividend, divisor):
    neg = (dividend < 0) ^ (divisor < 0)
    q = abs(dividend) // abs(divisor)
    if neg:
        q = -q
    return max(-(2**31), min(2**31 - 1, q))""",
     ["assert nt_divide_no_op(10, 3) == 3",
      "assert nt_divide_no_op(7, -3) == -2",
      "assert nt_divide_no_op(-2147483648, -1) == 2147483647",
      "assert nt_divide_no_op(0, 5) == 0",
      "assert nt_divide_no_op(-7, -3) == 2"]),

    ("number_theory_bits", "nt_hamming_dist_bits",
     "Return the Hamming distance (number of differing bit positions) between non-negative integers x and y.",
     "def nt_hamming_dist_bits(x, y):",
     """def nt_hamming_dist_bits(x, y):
    return (x ^ y).bit_count()""",
     ["assert nt_hamming_dist_bits(1, 4) == 2",
      "assert nt_hamming_dist_bits(3, 1) == 1",
      "assert nt_hamming_dist_bits(0, 0) == 0",
      "assert nt_hamming_dist_bits(7, 0) == 3",
      "assert nt_hamming_dist_bits(9, 14) == 3"]),

    ("number_theory_bits", "nt_trailing_zeros_fact",
     "Return the number of trailing zeros in n! (factorial of non-negative integer n).",
     "def nt_trailing_zeros_fact(n):",
     """def nt_trailing_zeros_fact(n):
    cnt = 0
    while n >= 5:
        n //= 5
        cnt += n
    return cnt""",
     ["assert nt_trailing_zeros_fact(3) == 0",
      "assert nt_trailing_zeros_fact(5) == 1",
      "assert nt_trailing_zeros_fact(25) == 6",
      "assert nt_trailing_zeros_fact(100) == 24",
      "assert nt_trailing_zeros_fact(0) == 0"]),

    ("number_theory_bits", "nt_is_happy_num",
     "Return True if positive integer n reaches 1 by repeatedly replacing it with the sum of squares of its digits.",
     "def nt_is_happy_num(n):",
     """def nt_is_happy_num(n):
    seen = set()
    while n != 1 and n not in seen:
        seen.add(n)
        n = sum(int(c) ** 2 for c in str(n))
    return n == 1""",
     ["assert nt_is_happy_num(19) == True",
      "assert nt_is_happy_num(2) == False",
      "assert nt_is_happy_num(1) == True",
      "assert nt_is_happy_num(7) == True",
      "assert nt_is_happy_num(4) == False"]),

    ("number_theory_bits", "nt_int_sqrt_floor",
     "Return floor(sqrt(x)) for non-negative integer x accurately even for very large integers.",
     "def nt_int_sqrt_floor(x):",
     """import math
def nt_int_sqrt_floor(x):
    return math.isqrt(x)""",
     ["assert nt_int_sqrt_floor(4) == 2",
      "assert nt_int_sqrt_floor(8) == 2",
      "assert nt_int_sqrt_floor(0) == 0",
      "assert nt_int_sqrt_floor(10**30 - 1) == 10**15 - 1",
      "assert nt_int_sqrt_floor(10**30) == 10**15"]),

    # === 8. matrix_and_simulation (20) ===
    ("matrix_simulation", "ms_spiral_order",
     "Return all elements of an m x n matrix in clockwise spiral order.",
     "def ms_spiral_order(matrix):",
     """def ms_spiral_order(matrix):
    if not matrix or not matrix[0]:
        return []
    top, bot, left, right = 0, len(matrix) - 1, 0, len(matrix[0]) - 1
    res = []
    while top <= bot and left <= right:
        for c in range(left, right + 1):
            res.append(matrix[top][c])
        top += 1
        for r in range(top, bot + 1):
            res.append(matrix[r][right])
        right -= 1
        if top <= bot:
            for c in range(right, left - 1, -1):
                res.append(matrix[bot][c])
            bot -= 1
        if left <= right:
            for r in range(bot, top - 1, -1):
                res.append(matrix[r][left])
            left += 1
    return res""",
     ["assert ms_spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]",
      "assert ms_spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]",
      "assert ms_spiral_order([[1]]) == [1]",
      "assert ms_spiral_order([[1,2,3]]) == [1,2,3]",
      "assert ms_spiral_order([]) == []"]),

    ("matrix_simulation", "ms_generate_spiral_n",
     "Return an n x n matrix filled with 1..n^2 in clockwise spiral order.",
     "def ms_generate_spiral_n(n):",
     """def ms_generate_spiral_n(n):
    mat = [[0] * n for _ in range(n)]
    top, bot, left, right = 0, n - 1, 0, n - 1
    val = 1
    while top <= bot and left <= right:
        for c in range(left, right + 1):
            mat[top][c] = val; val += 1
        top += 1
        for r in range(top, bot + 1):
            mat[r][right] = val; val += 1
        right -= 1
        for c in range(right, left - 1, -1):
            mat[bot][c] = val; val += 1
        bot -= 1
        for r in range(bot, top - 1, -1):
            mat[r][left] = val; val += 1
        left += 1
    return mat""",
     ["assert ms_generate_spiral_n(3) == [[1,2,3],[8,9,4],[7,6,5]]",
      "assert ms_generate_spiral_n(1) == [[1]]",
      "assert ms_generate_spiral_n(2) == [[1,2],[4,3]]",
      "assert ms_generate_spiral_n(0) == []",
      "assert ms_generate_spiral_n(4)[2][2] == 15"]),

    ("matrix_simulation", "ms_rotate_90_cw",
     "Return a new matrix obtained by rotating an n x n matrix 90 degrees clockwise.",
     "def ms_rotate_90_cw(matrix):",
     """def ms_rotate_90_cw(matrix):
    if not matrix:
        return []
    n = len(matrix)
    return [[matrix[n - 1 - r][c] for r in range(n)] for c in range(n)]""",
     ["assert ms_rotate_90_cw([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]",
      "assert ms_rotate_90_cw([[1,2],[3,4]]) == [[3,1],[4,2]]",
      "assert ms_rotate_90_cw([[5]]) == [[5]]",
      "assert ms_rotate_90_cw([]) == []",
      "assert ms_rotate_90_cw([[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]])[0] == [13,9,5,1]"]),

    ("matrix_simulation", "ms_set_zeroes_copy",
     "Return a new matrix where if any cell in the input matrix is 0, its entire row and column are set to 0.",
     "def ms_set_zeroes_copy(matrix):",
     """def ms_set_zeroes_copy(matrix):
    if not matrix or not matrix[0]:
        return []
    m, n = len(matrix), len(matrix[0])
    zrows = {r for r in range(m) for c in range(n) if matrix[r][c] == 0}
    zcols = {c for r in range(m) for c in range(n) if matrix[r][c] == 0}
    return [[0 if (r in zrows or c in zcols) else matrix[r][c] for c in range(n)] for r in range(m)]""",
     ["assert ms_set_zeroes_copy([[1,1,1],[1,0,1],[1,1,1]]) == [[1,0,1],[0,0,0],[1,0,1]]",
      "assert ms_set_zeroes_copy([[0,1,2,0],[3,4,5,2],[1,3,1,5]]) == [[0,0,0,0],[0,4,5,0],[0,3,1,0]]",
      "assert ms_set_zeroes_copy([[1,2],[3,4]]) == [[1,2],[3,4]]",
      "assert ms_set_zeroes_copy([[0]]) == [[0]]",
      "assert ms_set_zeroes_copy([]) == []"]),

    ("matrix_simulation", "ms_game_of_life_step",
     "Return the next state of Conway's Game of Life (1=alive, 0=dead, 8 neighbors, dead outside grid).",
     "def ms_game_of_life_step(board):",
     """def ms_game_of_life_step(board):
    if not board or not board[0]:
        return []
    m, n = len(board), len(board[0])
    out = [[0] * n for _ in range(m)]
    for r in range(m):
        for c in range(n):
            nb = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and 0 <= r + dr < m and 0 <= c + dc < n:
                        nb += board[r + dr][c + dc]
            if board[r][c] == 1:
                out[r][c] = 1 if nb in (2, 3) else 0
            else:
                out[r][c] = 1 if nb == 3 else 0
    return out""",
     ["assert ms_game_of_life_step([[0,1,0],[0,0,1],[1,1,1],[0,0,0]]) == [[0,0,0],[1,0,1],[0,1,1],[0,1,0]]",
      "assert ms_game_of_life_step([[1,1],[1,0]]) == [[1,1],[1,1]]",
      "assert ms_game_of_life_step([[0,0],[0,0]]) == [[0,0],[0,0]]",
      "assert ms_game_of_life_step([[0,1,0],[0,1,0],[0,1,0]]) == [[0,0,0],[1,1,1],[0,0,0]]",
      "assert ms_game_of_life_step([]) == []"]),

    ("matrix_simulation", "ms_diagonal_zigzag",
     "Return all elements of an m x n matrix in diagonal zigzag order (starting up-right from (0,0)).",
     "def ms_diagonal_zigzag(mat):",
     """def ms_diagonal_zigzag(mat):
    if not mat or not mat[0]:
        return []
    m, n = len(mat), len(mat[0])
    res = []
    for d in range(m + n - 1):
        diag = [mat[r][d - r] for r in range(m) if 0 <= d - r < n]
        if d % 2 == 0:
            diag.reverse()
        res.extend(diag)
    return res""",
     ["assert ms_diagonal_zigzag([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,4,7,5,3,6,8,9]",
      "assert ms_diagonal_zigzag([[1,2],[3,4]]) == [1,2,3,4]",
      "assert ms_diagonal_zigzag([[5]]) == [5]",
      "assert ms_diagonal_zigzag([[1,2,3]]) == [1,2,3]",
      "assert ms_diagonal_zigzag([]) == []"]),

    ("matrix_simulation", "ms_is_toeplitz",
     "Return True if every top-left to bottom-right diagonal in matrix contains identical elements.",
     "def ms_is_toeplitz(matrix):",
     """def ms_is_toeplitz(matrix):
    for r in range(1, len(matrix)):
        for c in range(1, len(matrix[0])):
            if matrix[r][c] != matrix[r - 1][c - 1]:
                return False
    return True""",
     ["assert ms_is_toeplitz([[1,2,3,4],[5,1,2,3],[9,5,1,2]]) == True",
      "assert ms_is_toeplitz([[1,2],[2,2]]) == False",
      "assert ms_is_toeplitz([[7]]) == True",
      "assert ms_is_toeplitz([[1,2,3]]) == True",
      "assert ms_is_toeplitz([[1,2],[3,1]]) == True"]),

    ("matrix_simulation", "ms_valid_sudoku_9x9",
     "Return True if a partially filled 9x9 Sudoku board ('.' for empty) has no duplicate digits in any row, column, or 3x3 sub-box.",
     "def ms_valid_sudoku_9x9(board):",
     """def ms_valid_sudoku_9x9(board):
    rows = [set() for _ in range(9)]
    cols = [set() for _ in range(9)]
    boxes = [set() for _ in range(9)]
    for r in range(9):
        for c in range(9):
            ch = board[r][c]
            if ch == '.':
                continue
            b = (r // 3) * 3 + (c // 3)
            if ch in rows[r] or ch in cols[c] or ch in boxes[b]:
                return False
            rows[r].add(ch)
            cols[c].add(ch)
            boxes[b].add(ch)
    return True""",
     ["assert ms_valid_sudoku_9x9([['5','3','.','.','7','.','.','.','.'],['6','.','.','1','9','5','.','.','.'],['.','9','8','.','.','.','.','6','.'],['8','.','.','.','6','.','.','.','3'],['4','.','.','8','.','3','.','.','1'],['7','.','.','.','2','.','.','.','6'],['.','6','.','.','.','.','2','8','.'],['.','.','.','4','1','9','.','.','5'],['.','.','.','.','8','.','.','7','9']]) == True",
      "assert ms_valid_sudoku_9x9([['8','3','.','.','7','.','.','.','.'],['6','.','.','1','9','5','.','.','.'],['.','9','8','.','.','.','.','6','.'],['8','.','.','.','6','.','.','.','3'],['4','.','.','8','.','3','.','.','1'],['7','.','.','.','2','.','.','.','6'],['.','6','.','.','.','.','2','8','.'],['.','.','.','4','1','9','.','.','5'],['.','.','.','.','8','.','.','7','9']]) == False",
      "assert ms_valid_sudoku_9x9([['.']*9 for _ in range(9)]) == True",
      "assert ms_valid_sudoku_9x9([['1','1','.','.','.','.','.','.','.']]+[['.']*9 for _ in range(8)]) == False"]),

    ("matrix_simulation", "ms_search_sorted_2d",
     "Matrix rows and columns are sorted ascending. Return True if target is in matrix.",
     "def ms_search_sorted_2d(matrix, target):",
     """def ms_search_sorted_2d(matrix, target):
    if not matrix or not matrix[0]:
        return False
    m, n = len(matrix), len(matrix[0])
    r, c = 0, n - 1
    while r < m and c >= 0:
        v = matrix[r][c]
        if v == target:
            return True
        if v > target:
            c -= 1
        else:
            r += 1
    return False""",
     ["assert ms_search_sorted_2d([[1,4,7,11],[2,5,8,12],[3,6,9,16]], 5) == True",
      "assert ms_search_sorted_2d([[1,4,7,11],[2,5,8,12],[3,6,9,16]], 13) == False",
      "assert ms_search_sorted_2d([], 1) == False",
      "assert ms_search_sorted_2d([[1]], 1) == True",
      "assert ms_search_sorted_2d([[1,3],[2,4]], 4) == True"]),

    ("matrix_simulation", "ms_matrix_multiply",
     "Return the matrix product A * B for compatible non-empty 2D integer matrices A (m x k) and B (k x n).",
     "def ms_matrix_multiply(a, b):",
     """def ms_matrix_multiply(a, b):
    m, k, n = len(a), len(b), len(b[0])
    return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(n)] for i in range(m)]""",
     ["assert ms_matrix_multiply([[1,2],[3,4]], [[5,6],[7,8]]) == [[19,22],[43,50]]",
      "assert ms_matrix_multiply([[1,2,3]], [[4],[5],[6]]) == [[32]]",
      "assert ms_matrix_multiply([[1,0],[0,1]], [[9,8],[7,6]]) == [[9,8],[7,6]]",
      "assert ms_matrix_multiply([[2]], [[-3]]) == [[-6]]"]),

    ("matrix_simulation", "ms_pascal_triangle",
     "Return the first num_rows rows of Pascal's triangle.",
     "def ms_pascal_triangle(num_rows):",
     """def ms_pascal_triangle(num_rows):
    res = []
    for r in range(num_rows):
        row = [1] * (r + 1)
        for c in range(1, r):
            row[c] = res[r - 1][c - 1] + res[r - 1][c]
        res.append(row)
    return res""",
     ["assert ms_pascal_triangle(5) == [[1],[1,1],[1,2,1],[1,3,3,1],[1,4,6,4,1]]",
      "assert ms_pascal_triangle(1) == [[1]]",
      "assert ms_pascal_triangle(0) == []",
      "assert ms_pascal_triangle(2) == [[1],[1,1]]",
      "assert ms_pascal_triangle(4)[3] == [1,3,3,1]"]),

    ("matrix_simulation", "ms_reshape_matrix",
     "Reshape matrix mat into r rows by c cols in row-major order; if total elements don't match, return original mat.",
     "def ms_reshape_matrix(mat, r, c):",
     """def ms_reshape_matrix(mat, r, c):
    flat = [v for row in mat for v in row]
    if len(flat) != r * c:
        return [row[:] for row in mat]
    return [flat[i * c:(i + 1) * c] for i in range(r)]""",
     ["assert ms_reshape_matrix([[1,2],[3,4]], 1, 4) == [[1,2,3,4]]",
      "assert ms_reshape_matrix([[1,2],[3,4]], 2, 4) == [[1,2],[3,4]]",
      "assert ms_reshape_matrix([[1,2,3,4]], 2, 2) == [[1,2],[3,4]]",
      "assert ms_reshape_matrix([[1]], 1, 1) == [[1]]",
      "assert ms_reshape_matrix([[1,2],[3,4],[5,6]], 2, 3) == [[1,2,3],[4,5,6]]"]),

    ("matrix_simulation", "ms_robot_bounded_circle",
     "Robot starts at (0,0) facing north and repeats instructions ('G', 'L', 'R') forever. Return True if it stays bounded in a circle.",
     "def ms_robot_bounded_circle(instructions):",
     """def ms_robot_bounded_circle(instructions):
    dirs = [(0,1),(1,0),(0,-1),(-1,0)]
    x = y = d = 0
    for ch in instructions:
        if ch == 'G':
            x += dirs[d][0]
            y += dirs[d][1]
        elif ch == 'L':
            d = (d - 1) % 4
        elif ch == 'R':
            d = (d + 1) % 4
    return (x == 0 and y == 0) or d != 0""",
     ["assert ms_robot_bounded_circle('GGLLGG') == True",
      "assert ms_robot_bounded_circle('GG') == False",
      "assert ms_robot_bounded_circle('GL') == True",
      "assert ms_robot_bounded_circle('GLR') == False",
      "assert ms_robot_bounded_circle('') == True"]),

    ("matrix_simulation", "ms_tic_tac_toe_winner",
     "Given moves [[r, c], ...] alternating between 'A' (first) and 'B' on a 3x3 board, return 'A', 'B', 'Draw', or 'Pending'.",
     "def ms_tic_tac_toe_winner(moves):",
     """def ms_tic_tac_toe_winner(moves):
    rows = [[0]*3, [0]*3]
    cols = [[0]*3, [0]*3]
    d1 = [0, 0]
    d2 = [0, 0]
    for i, (r, c) in enumerate(moves):
        p = i % 2
        rows[p][r] += 1
        cols[p][c] += 1
        if r == c: d1[p] += 1
        if r + c == 2: d2[p] += 1
        if rows[p][r] == 3 or cols[p][c] == 3 or d1[p] == 3 or d2[p] == 3:
            return 'A' if p == 0 else 'B'
    return 'Draw' if len(moves) == 9 else 'Pending'""",
     ["assert ms_tic_tac_toe_winner([[0,0],[2,0],[1,1],[2,1],[2,2]]) == 'A'",
      "assert ms_tic_tac_toe_winner([[0,0],[1,1],[0,1],[0,2],[1,0],[2,0]]) == 'B'",
      "assert ms_tic_tac_toe_winner([[0,0],[1,1],[2,0],[1,0],[1,2],[2,1],[0,1],[0,2],[2,2]]) == 'Draw'",
      "assert ms_tic_tac_toe_winner([[0,0],[1,1]]) == 'Pending'"]),

    ("matrix_simulation", "ms_count_battleships",
     "Count horizontal or vertical ships of 'X' (no two ships adjacent) in a 2D board of 'X' and '.'.",
     "def ms_count_battleships(board):",
     """def ms_count_battleships(board):
    cnt = 0
    for r in range(len(board)):
        for c in range(len(board[0])):
            if board[r][c] == 'X':
                if (r > 0 and board[r - 1][c] == 'X') or (c > 0 and board[r][c - 1] == 'X'):
                    continue
                cnt += 1
    return cnt""",
     ["assert ms_count_battleships([['X','.','.','X'],['.','.','.','X'],['.','.','.','X']]) == 2",
      "assert ms_count_battleships([['.']]) == 0",
      "assert ms_count_battleships([['X']]) == 1",
      "assert ms_count_battleships([['X','X','X']]) == 1",
      "assert ms_count_battleships([['X','.','X'],['.','.','.'],['X','.','X']]) == 4"]),

    ("matrix_simulation", "ms_submatrix_sum_query",
     "Given 2D integer matrix and queries [[r1, c1, r2, c2], ...] (inclusive), return a list of rectangle sums.",
     "def ms_submatrix_sum_query(matrix, queries):",
     """def ms_submatrix_sum_query(matrix, queries):
    m, n = len(matrix), len(matrix[0])
    ps = [[0] * (n + 1) for _ in range(m + 1)]
    for r in range(1, m + 1):
        for c in range(1, n + 1):
            ps[r][c] = matrix[r-1][c-1] + ps[r-1][c] + ps[r][c-1] - ps[r-1][c-1]
    return [ps[r2+1][c2+1] - ps[r1][c2+1] - ps[r2+1][c1] + ps[r1][c1] for r1, c1, r2, c2 in queries]""",
     ["assert ms_submatrix_sum_query([[1,2,3],[4,5,6],[7,8,9]], [[0,0,1,1],[1,1,2,2],[0,0,2,2]]) == [12,28,45]",
      "assert ms_submatrix_sum_query([[5]], [[0,0,0,0]]) == [5]",
      "assert ms_submatrix_sum_query([[1,-1],[-1,1]], [[0,0,1,1]]) == [0]",
      "assert ms_submatrix_sum_query([[1,2],[3,4]], []) == []"]),

    ("matrix_simulation", "ms_shift_grid_k",
     "Shift all elements of an m x n grid right by k positions in row-major order (wrapping around to (0,0)).",
     "def ms_shift_grid_k(grid, k):",
     """def ms_shift_grid_k(grid, k):
    m, n = len(grid), len(grid[0])
    flat = [v for row in grid for v in row]
    k %= len(flat)
    if k:
        flat = flat[-k:] + flat[:-k]
    return [flat[i * n:(i + 1) * n] for i in range(m)]""",
     ["assert ms_shift_grid_k([[1,2,3],[4,5,6],[7,8,9]], 1) == [[9,1,2],[3,4,5],[6,7,8]]",
      "assert ms_shift_grid_k([[1,2],[3,4]], 4) == [[1,2],[3,4]]",
      "assert ms_shift_grid_k([[1,2],[3,4]], 2) == [[3,4],[1,2]]",
      "assert ms_shift_grid_k([[5]], 10) == [[5]]"]),

    ("matrix_simulation", "ms_diagonal_sum_sq",
     "Return the sum of primary and secondary diagonals of a square matrix (count center cell once if odd size).",
     "def ms_diagonal_sum_sq(mat):",
     """def ms_diagonal_sum_sq(mat):
    n = len(mat)
    total = sum(mat[i][i] + mat[i][n - 1 - i] for i in range(n))
    if n % 2 == 1:
        total -= mat[n // 2][n // 2]
    return total""",
     ["assert ms_diagonal_sum_sq([[1,2,3],[4,5,6],[7,8,9]]) == 25",
      "assert ms_diagonal_sum_sq([[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1]]) == 8",
      "assert ms_diagonal_sum_sq([[5]]) == 5",
      "assert ms_diagonal_sum_sq([]) == 0"]),

    ("matrix_simulation", "ms_lucky_numbers_mat",
     "Return sorted list of all numbers that are simultaneously the minimum in their row and maximum in their column (distinct matrix).",
     "def ms_lucky_numbers_mat(matrix):",
     """def ms_lucky_numbers_mat(matrix):
    row_mins = {min(row) for row in matrix}
    col_maxs = {max(col) for col in zip(*matrix)}
    return sorted(row_mins & col_maxs)""",
     ["assert ms_lucky_numbers_mat([[3,7,8],[9,11,13],[15,16,17]]) == [15]",
      "assert ms_lucky_numbers_mat([[1,10,4,2],[9,3,8,7],[15,16,17,12]]) == [12]",
      "assert ms_lucky_numbers_mat([[7,8],[1,2]]) == [7]",
      "assert ms_lucky_numbers_mat([[1,2],[4,3]]) == [3]"]),

    ("matrix_simulation", "ms_sparse_mat_mul",
     "Given matrices A and B with many zeros, compute A * B.",
     "def ms_sparse_mat_mul(mat1, mat2):",
     """def ms_sparse_mat_mul(mat1, mat2):
    m, k, n = len(mat1), len(mat2), len(mat2[0])
    res = [[0] * n for _ in range(m)]
    for i in range(m):
        for t in range(k):
            v = mat1[i][t]
            if v:
                for j in range(n):
                    if mat2[t][j]:
                        res[i][j] += v * mat2[t][j]
    return res""",
     ["assert ms_sparse_mat_mul([[1,0,0],[-1,0,3]], [[7,0,0],[0,0,0],[0,0,1]]) == [[7,0,0],[-7,0,3]]",
      "assert ms_sparse_mat_mul([[0]], [[0]]) == [[0]]",
      "assert ms_sparse_mat_mul([[2,0],[0,3]], [[4,0],[0,5]]) == [[8,0],[0,15]]",
      "assert ms_sparse_mat_mul([[0,0]], [[1],[2]]) == [[0]]"]),

    # === 9. trees_recursion_combinatorics (20) ===
    ("trees_recursion", "tr_validate_bst_nested",
     "A binary tree is encoded as None or [val, left, right]. Return True if it is a strictly valid Binary Search Tree.",
     "def tr_validate_bst_nested(root):",
     """def tr_validate_bst_nested(root):
    def ok(node, lo, hi):
        if node == None:
            return True
        val, l, r = node
        if (lo is not None and val <= lo) or (hi is not None and val >= hi):
            return False
        return ok(l, lo, val) and ok(r, val, hi)
    return ok(root, None, None)""",
     ["assert tr_validate_bst_nested([2, [1,None,None], [3,None,None]]) == True",
      "assert tr_validate_bst_nested([5, [1,None,None], [4,[3,None,None],[6,None,None]]]) == False",
      "assert tr_validate_bst_nested([2, [2,None,None], None]) == False",
      "assert tr_validate_bst_nested(None) == True",
      "assert tr_validate_bst_nested([10, [5,None,[12,None,None]], [15,None,None]]) == False"]),

    ("trees_recursion", "tr_tree_max_depth",
     "A binary tree is encoded as None or [val, left, right]. Return its maximum depth (number of nodes on longest root-to-leaf path).",
     "def tr_tree_max_depth(root):",
     """def tr_tree_max_depth(root):
    if root == None:
        return 0
    return 1 + max(tr_tree_max_depth(root[1]), tr_tree_max_depth(root[2]))""",
     ["assert tr_tree_max_depth([3,[9,None,None],[20,[15,None,None],[7,None,None]]]) == 3",
      "assert tr_tree_max_depth(None) == 0",
      "assert tr_tree_max_depth([1,None,None]) == 1",
      "assert tr_tree_max_depth([1,[2,[3,None,None],None],None]) == 3"]),

    ("trees_recursion", "tr_tree_level_order",
     "Return level-order traversal of a binary tree (encoded as None or [val, left, right]) as a list of lists.",
     "def tr_tree_level_order(root):",
     """from collections import deque
def tr_tree_level_order(root):
    if root == None:
        return []
    res = []
    q = deque([root])
    while q:
        level = []
        for _ in range(len(q)):
            val, l, r = q.popleft()
            level.append(val)
            if l is not None: q.append(l)
            if r is not None: q.append(r)
        res.append(level)
    return res""",
     ["assert tr_tree_level_order([3,[9,None,None],[20,[15,None,None],[7,None,None]]]) == [[3],[9,20],[15,7]]",
      "assert tr_tree_level_order(None) == []",
      "assert tr_tree_level_order([1,None,None]) == [[1]]",
      "assert tr_tree_level_order([1,[2,None,None],[3,None,None]]) == [[1],[2,3]]"]),

    ("trees_recursion", "tr_tree_lca_val",
     "Binary tree encoded as None or [val, left, right] has distinct values. Return the value of the lowest common ancestor of nodes p and q.",
     "def tr_tree_lca_val(root, p, q):",
     """def tr_tree_lca_val(root, p, q):
    if root == None:
        return None
    val, l, r = root
    if val == p or val == q:
        return val
    left = tr_tree_lca_val(l, p, q)
    right = tr_tree_lca_val(r, p, q)
    if left is not None and right is not None:
        return val
    return left if left is not None else right""",
     ["assert tr_tree_lca_val([3,[5,[6,None,None],[2,None,None]],[1,None,None]], 5, 1) == 3",
      "assert tr_tree_lca_val([3,[5,[6,None,None],[2,None,None]],[1,None,None]], 5, 2) == 5",
      "assert tr_tree_lca_val([3,[5,[6,None,None],[2,None,None]],[1,None,None]], 6, 2) == 5",
      "assert tr_tree_lca_val([1,[2,None,None],None], 1, 2) == 1"]),

    ("trees_recursion", "tr_flatten_nested_ints",
     "Flatten an arbitrarily nested list of integers into a single flat list preserving order.",
     "def tr_flatten_nested_ints(nested):",
     """def tr_flatten_nested_ints(nested):
    res = []
    def walk(x):
        if isinstance(x, list):
            for item in x:
                walk(item)
        else:
            res.append(x)
    walk(nested)
    return res""",
     ["assert tr_flatten_nested_ints([[1,1],2,[1,1]]) == [1,1,2,1,1]",
      "assert tr_flatten_nested_ints([1,[4,[6]]]) == [1,4,6]",
      "assert tr_flatten_nested_ints([]) == []",
      "assert tr_flatten_nested_ints([[],[[]],3]) == [3]",
      "assert tr_flatten_nested_ints([1,2,3]) == [1,2,3]"]),

    ("trees_recursion", "tr_unique_permutations",
     "Return all unique permutations of integer list nums as sorted list of lists.",
     "def tr_unique_permutations(nums):",
     """from itertools import permutations
def tr_unique_permutations(nums):
    return [list(p) for p in sorted(set(permutations(nums)))]""",
     ["assert tr_unique_permutations([1,1,2]) == [[1,1,2],[1,2,1],[2,1,1]]",
      "assert tr_unique_permutations([1,2]) == [[1,2],[2,1]]",
      "assert tr_unique_permutations([5]) == [[5]]",
      "assert tr_unique_permutations([2,2]) == [[2,2]]"]),

    ("trees_recursion", "tr_subsets_with_dups",
     "Return all distinct subsets of integer list nums (each subset sorted, outer list sorted).",
     "def tr_subsets_with_dups(nums):",
     """def tr_subsets_with_dups(nums):
    nums = sorted(nums)
    res = [[]]
    start = 0
    for i, x in enumerate(nums):
        cur_len = len(res)
        s = start if i > 0 and nums[i] == nums[i - 1] else 0
        for j in range(s, cur_len):
            res.append(res[j] + [x])
        start = cur_len
    return sorted(res)""",
     ["assert tr_subsets_with_dups([1,2,2]) == [[],[1],[1,2],[1,2,2],[2],[2,2]]",
      "assert tr_subsets_with_dups([]) == [[]]",
      "assert tr_subsets_with_dups([0]) == [[],[0]]",
      "assert tr_subsets_with_dups([2,1]) == [[],[1],[1,2],[2]]"]),

    ("trees_recursion", "tr_generate_balanced_parens",
     "Return a sorted list of all well-formed parentheses combinations with n pairs.",
     "def tr_generate_balanced_parens(n):",
     """def tr_generate_balanced_parens(n):
    res = []
    def bt(cur, o, c):
        if len(cur) == 2 * n:
            res.append(cur)
            return
        if o < n:
            bt(cur + '(', o + 1, c)
        if c < o:
            bt(cur + ')', o, c + 1)
    bt('', 0, 0)
    return res""",
     ["assert tr_generate_balanced_parens(1) == ['()']",
      "assert tr_generate_balanced_parens(2) == ['(())','()()']",
      "assert tr_generate_balanced_parens(3) == ['((()))','(()())','(())()','()(())','()()()']",
      "assert tr_generate_balanced_parens(0) == ['']"]),

    ("trees_recursion", "tr_combination_sum_unique",
     "Given positive integer list candidates (may contain duplicates) and target, return all unique sorted combinations summing to target (each element used at most once).",
     "def tr_combination_sum_unique(candidates, target):",
     """def tr_combination_sum_unique(candidates, target):
    c = sorted(candidates)
    res = []
    def bt(start, rem, path):
        if rem == 0:
            res.append(path[:])
            return
        for i in range(start, len(c)):
            if i > start and c[i] == c[i - 1]:
                continue
            if c[i] > rem:
                break
            path.append(c[i])
            bt(i + 1, rem - c[i], path)
            path.pop()
    bt(0, target, [])
    return res""",
     ["assert tr_combination_sum_unique([10,1,2,7,6,1,5], 8) == [[1,1,6],[1,2,5],[1,7],[2,6]]",
      "assert tr_combination_sum_unique([2,5,2,1,2], 5) == [[1,2,2],[5]]",
      "assert tr_combination_sum_unique([3,4], 2) == []",
      "assert tr_combination_sum_unique([1,1,1], 2) == [[1,1]]"]),

    ("trees_recursion", "tr_tree_diameter_edges",
     "Return the diameter (length in edges of longest path between any two nodes) of a binary tree encoded as None or [val, left, right].",
     "def tr_tree_diameter_edges(root):",
     """def tr_tree_diameter_edges(root):
    best = [0]
    def depth(node):
        if node == None:
            return 0
        l = depth(node[1])
        r = depth(node[2])
        if l + r > best[0]:
            best[0] = l + r
        return 1 + max(l, r)
    depth(root)
    return best[0]""",
     ["assert tr_tree_diameter_edges([1,[2,[4,None,None],[5,None,None]],[3,None,None]]) == 3",
      "assert tr_tree_diameter_edges([1,[2,None,None],None]) == 1",
      "assert tr_tree_diameter_edges(None) == 0",
      "assert tr_tree_diameter_edges([1,None,None]) == 0"]),

    ("trees_recursion", "tr_tree_has_path_sum",
     "Return True if binary tree (None or [val, left, right]) has a root-to-leaf path whose values sum to target.",
     "def tr_tree_has_path_sum(root, target):",
     """def tr_tree_has_path_sum(root, target):
    if root == None:
        return False
    val, l, r = root
    if l == None and r == None:
        return val == target
    return tr_tree_has_path_sum(l, target - val) or tr_tree_has_path_sum(r, target - val)""",
     ["assert tr_tree_has_path_sum([5,[4,[11,[7,None,None],[2,None,None]],None],[8,None,None]], 22) == True",
      "assert tr_tree_has_path_sum([1,[2,None,None],[3,None,None]], 5) == False",
      "assert tr_tree_has_path_sum(None, 0) == False",
      "assert tr_tree_has_path_sum([1,[2,None,None],None], 1) == False"]),

    ("trees_recursion", "tr_tree_is_symmetric",
     "Return True if binary tree (None or [val, left, right]) is a mirror image of itself around its root.",
     "def tr_tree_is_symmetric(root):",
     """def tr_tree_is_symmetric(root):
    if root == None:
        return True
    def mirror(a, b):
        if a == None and b == None:
            return True
        if a == None or b == None or a[0] != b[0]:
            return False
        return mirror(a[1], b[2]) and mirror(a[2], b[1])
    return mirror(root[1], root[2])""",
     ["assert tr_tree_is_symmetric([1,[2,[3,None,None],[4,None,None]],[2,[4,None,None],[3,None,None]]]) == True",
      "assert tr_tree_is_symmetric([1,[2,None,[3,None,None]],[2,None,[3,None,None]]]) == False",
      "assert tr_tree_is_symmetric(None) == True",
      "assert tr_tree_is_symmetric([1,None,None]) == True"]),

    ("trees_recursion", "tr_tree_max_path_sum_any",
     "Return the maximum path sum between any two nodes (non-empty path) in a binary tree encoded as None or [val, left, right].",
     "def tr_tree_max_path_sum_any(root):",
     """def tr_tree_max_path_sum_any(root):
    best = [root[0]]
    def gain(node):
        if node == None:
            return 0
        lg = max(gain(node[1]), 0)
        rg = max(gain(node[2]), 0)
        best[0] = max(best[0], node[0] + lg + rg)
        return node[0] + max(lg, rg)
    gain(root)
    return best[0]""",
     ["assert tr_tree_max_path_sum_any([1,[2,None,None],[3,None,None]]) == 6",
      "assert tr_tree_max_path_sum_any([-10,[9,None,None],[20,[15,None,None],[7,None,None]]]) == 42",
      "assert tr_tree_max_path_sum_any([-3,None,None]) == -3",
      "assert tr_tree_max_path_sum_any([2,[-1,None,None],None]) == 2"]),

    ("trees_recursion", "tr_kth_smallest_bst",
     "Return the k-th smallest value (1-indexed) in a BST encoded as None or [val, left, right].",
     "def tr_kth_smallest_bst(root, k):",
     """def tr_kth_smallest_bst(root, k):
    st = []
    cur = root
    while st or cur is not None:
        while cur is not None:
            st.append(cur)
            cur = cur[1]
        cur = st.pop()
        k -= 1
        if k == 0:
            return cur[0]
        cur = cur[2]
    return None""",
     ["assert tr_kth_smallest_bst([3,[1,None,[2,None,None]],[4,None,None]], 1) == 1",
      "assert tr_kth_smallest_bst([5,[3,[2,[1,None,None],None],[4,None,None]],[6,None,None]], 3) == 3",
      "assert tr_kth_smallest_bst([2,[1,None,None],[3,None,None]], 3) == 3",
      "assert tr_kth_smallest_bst([1,None,None], 1) == 1"]),

    ("trees_recursion", "tr_n_queens_count",
     "Return the number of distinct solutions to the n-queens puzzle on an n x n chessboard.",
     "def tr_n_queens_count(n):",
     """def tr_n_queens_count(n):
    cols = set(); d1 = set(); d2 = set()
    def bt(r):
        if r == n:
            return 1
        tot = 0
        for c in range(n):
            if c in cols or (r - c) in d1 or (r + c) in d2:
                continue
            cols.add(c); d1.add(r - c); d2.add(r + c)
            tot += bt(r + 1)
            cols.remove(c); d1.remove(r - c); d2.remove(r + c)
        return tot
    return bt(0)""",
     ["assert tr_n_queens_count(1) == 1",
      "assert tr_n_queens_count(4) == 2",
      "assert tr_n_queens_count(5) == 10",
      "assert tr_n_queens_count(6) == 4",
      "assert tr_n_queens_count(2) == 0"]),

    ("trees_recursion", "tr_letter_combos_phone",
     "Return sorted list of all letter combinations represented by digit string digits ('2'-'9' phone keypad). Empty returns [].",
     "def tr_letter_combos_phone(digits):",
     """def tr_letter_combos_phone(digits):
    if not digits:
        return []
    mp = {'2':'abc','3':'def','4':'ghi','5':'jkl','6':'mno','7':'pqrs','8':'tuv','9':'wxyz'}
    res = ['']
    for d in digits:
        res = [p + ch for p in res for ch in mp[d]]
    return sorted(res)""",
     ["assert tr_letter_combos_phone('23') == ['ad','ae','af','bd','be','bf','cd','ce','cf']",
      "assert tr_letter_combos_phone('') == []",
      "assert tr_letter_combos_phone('2') == ['a','b','c']",
      "assert len(tr_letter_combos_phone('79')) == 16"]),

    ("trees_recursion", "tr_build_tree_pre_in",
     "Given preorder and inorder traversal lists (distinct values), reconstruct and return the binary tree as None or [val, left, right].",
     "def tr_build_tree_pre_in(preorder, inorder):",
     """def tr_build_tree_pre_in(preorder, inorder):
    idx = {v: i for i, v in enumerate(inorder)}
    pi = [0]
    def build(l, r):
        if l > r:
            return None
        val = preorder[pi[0]]
        pi[0] += 1
        mid = idx[val]
        return [val, build(l, mid - 1), build(mid + 1, r)]
    return build(0, len(inorder) - 1)""",
     ["assert tr_build_tree_pre_in([3,9,20,15,7], [9,3,15,20,7]) == [3,[9,None,None],[20,[15,None,None],[7,None,None]]]",
      "assert tr_build_tree_pre_in([-1], [-1]) == [-1,None,None]",
      "assert tr_build_tree_pre_in([], []) == None",
      "assert tr_build_tree_pre_in([1,2,3], [2,1,3]) == [1,[2,None,None],[3,None,None]]"]),

    ("trees_recursion", "tr_sorted_array_to_bst",
     "Build a height-balanced BST from sorted ascending list nums using mid = (l + r) // 2, returning None or [val, left, right].",
     "def tr_sorted_array_to_bst(nums):",
     """def tr_sorted_array_to_bst(nums):
    def build(l, r):
        if l > r:
            return None
        m = (l + r) // 2
        return [nums[m], build(l, m - 1), build(m + 1, r)]
    return build(0, len(nums) - 1)""",
     ["assert tr_sorted_array_to_bst([1,2,3]) == [2,[1,None,None],[3,None,None]]",
      "assert tr_sorted_array_to_bst([]) == None",
      "assert tr_sorted_array_to_bst([5]) == [5,None,None]",
      "assert tr_sorted_array_to_bst([1,2,3,4]) == [2,[1,None,None],[3,None,[4,None,None]]]"]),

    ("trees_recursion", "tr_count_unique_bsts",
     "Return the number of structurally unique BSTs storing values 1..n (nth Catalan number).",
     "def tr_count_unique_bsts(n):",
     """def tr_count_unique_bsts(n):
    dp = [1] + [0] * n
    for i in range(1, n + 1):
        dp[i] = sum(dp[j] * dp[i - 1 - j] for j in range(i))
    return dp[n]""",
     ["assert tr_count_unique_bsts(0) == 1",
      "assert tr_count_unique_bsts(1) == 1",
      "assert tr_count_unique_bsts(3) == 5",
      "assert tr_count_unique_bsts(4) == 14",
      "assert tr_count_unique_bsts(5) == 42"]),

    ("trees_recursion", "tr_invert_binary_tree",
     "Return the inverted (left/right swapped at every node) binary tree encoded as None or [val, left, right].",
     "def tr_invert_binary_tree(root):",
     """def tr_invert_binary_tree(root):
    if root == None:
        return None
    return [root[0], tr_invert_binary_tree(root[2]), tr_invert_binary_tree(root[1])]""",
     ["assert tr_invert_binary_tree([4,[2,[1,None,None],[3,None,None]],[7,[6,None,None],[9,None,None]]]) == [4,[7,[9,None,None],[6,None,None]],[2,[3,None,None],[1,None,None]]]",
      "assert tr_invert_binary_tree(None) == None",
      "assert tr_invert_binary_tree([1,[2,None,None],None]) == [1,None,[2,None,None]]",
      "assert tr_invert_binary_tree([5,None,None]) == [5,None,None]"]),

    # === 10. edge_case_business_logic (20) ===
    ("edge_case_logic", "el_simulate_lru_cache",
     "Simulate an LRU cache of given capacity on ops like ['put', k, v] and ['get', k]. Return a list of all get results (-1 on miss).",
     "def el_simulate_lru_cache(capacity, ops):",
     """from collections import OrderedDict
def el_simulate_lru_cache(capacity, ops):
    cache = OrderedDict()
    out = []
    for op in ops:
        if op[0] == 'get':
            k = op[1]
            if k in cache:
                cache.move_to_end(k)
                out.append(cache[k])
            else:
                out.append(-1)
        elif op[0] == 'put':
            k, v = op[1], op[2]
            if capacity <= 0:
                continue
            if k in cache:
                cache.move_to_end(k)
            cache[k] = v
            if len(cache) > capacity:
                cache.popitem(last=False)
    return out""",
     ["assert el_simulate_lru_cache(2, [['put',1,1],['put',2,2],['get',1],['put',3,3],['get',2],['put',4,4],['get',1],['get',3],['get',4]]) == [1,-1,-1,3,4]",
      "assert el_simulate_lru_cache(0, [['put',1,1],['get',1]]) == [-1]",
      "assert el_simulate_lru_cache(2, [['put',1,1],['put',2,2],['put',1,10],['put',3,3],['get',2],['get',1]]) == [-1,10]",
      "assert el_simulate_lru_cache(1, [['put',1,5],['put',2,6],['get',1],['get',2]]) == [-1,6]"]),

    ("edge_case_logic", "el_days_between_dates",
     "Return the absolute number of days between two ISO date strings 'YYYY-MM-DD' (accounting for leap years).",
     "def el_days_between_dates(d1, d2):",
     """from datetime import date
def el_days_between_dates(d1, d2):
    a = date.fromisoformat(d1)
    b = date.fromisoformat(d2)
    return abs((a - b).days)""",
     ["assert el_days_between_dates('2019-06-29', '2019-06-30') == 1",
      "assert el_days_between_dates('2020-01-15', '2019-12-31') == 15",
      "assert el_days_between_dates('2020-02-28', '2020-03-01') == 2",
      "assert el_days_between_dates('2019-02-28', '2019-03-01') == 1",
      "assert el_days_between_dates('2000-02-28', '2000-03-01') == 2"]),

    ("edge_case_logic", "el_compress_int_ranges",
     "Given a sorted list of distinct integers, summarize consecutive runs as 'a->b' (or 'a' for singletons).",
     "def el_compress_int_ranges(nums):",
     """def el_compress_int_ranges(nums):
    if not nums:
        return []
    res = []
    start = end = nums[0]
    for x in nums[1:]:
        if x == end + 1:
            end = x
        else:
            res.append(str(start) if start == end else f'{start}->{end}')
            start = end = x
    res.append(str(start) if start == end else f'{start}->{end}')
    return res""",
     ["assert el_compress_int_ranges([0,1,2,4,5,7]) == ['0->2','4->5','7']",
      "assert el_compress_int_ranges([0,2,3,4,6,8,9]) == ['0','2->4','6','8->9']",
      "assert el_compress_int_ranges([]) == []",
      "assert el_compress_int_ranges([-3,-2,-1,1]) == ['-3->-1','1']",
      "assert el_compress_int_ranges([5]) == ['5']"]),

    ("edge_case_logic", "el_expand_page_ranges",
     "Parse a page selection string like '1,3-5,2,4-4' into a sorted list of unique page integers.",
     "def el_expand_page_ranges(spec):",
     """def el_expand_page_ranges(spec):
    pages = set()
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            lo, hi = int(a), int(b)
            if lo <= hi:
                pages.update(range(lo, hi + 1))
        else:
            pages.add(int(part))
    return sorted(pages)""",
     ["assert el_expand_page_ranges('1,3-5,2,4-4') == [1,2,3,4,5]",
      "assert el_expand_page_ranges('10-12, 1') == [1,10,11,12]",
      "assert el_expand_page_ranges('') == []",
      "assert el_expand_page_ranges('5-3,2') == [2]",
      "assert el_expand_page_ranges('7,7,7') == [7]"]),

    ("edge_case_logic", "el_parse_csv_line",
     "Parse a single CSV line handling double-quoted fields containing commas and escaped double quotes ('\"\"').",
     "def el_parse_csv_line(line):",
     """def el_parse_csv_line(line):
    fields = []
    cur = []
    in_q = False
    i = 0
    while i < len(line):
        ch = line[i]
        if in_q:
            if ch == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    cur.append('"')
                    i += 1
                else:
                    in_q = False
            else:
                cur.append(ch)
        else:
            if ch == '"':
                in_q = True
            elif ch == ',':
                fields.append(''.join(cur))
                cur = []
            else:
                cur.append(ch)
        i += 1
    fields.append(''.join(cur))
    return fields""",
     ["assert el_parse_csv_line('a,b,c') == ['a','b','c']",
      "assert el_parse_csv_line('\"a,b\",c,\"d\"\"e\"') == ['a,b','c','d\"e']",
      "assert el_parse_csv_line(',,') == ['','','']",
      "assert el_parse_csv_line('\"\",x') == ['','x']",
      "assert el_parse_csv_line('solo') == ['solo']"]),

    ("edge_case_logic", "el_rank_students_tiebreak",
     "Given list of [name, score] pairs, return names sorted by score descending, then name ascending.",
     "def el_rank_students_tiebreak(records):",
     """def el_rank_students_tiebreak(records):
    return [name for name, _ in sorted(records, key=lambda x: (-x[1], x[0]))]""",
     ["assert el_rank_students_tiebreak([['bob',90],['alice',90],['carol',95]]) == ['carol','alice','bob']",
      "assert el_rank_students_tiebreak([]) == []",
      "assert el_rank_students_tiebreak([['z',1],['a',1],['m',2]]) == ['m','a','z']",
      "assert el_rank_students_tiebreak([['x',-5],['y',-1]]) == ['y','x']"]),

    ("edge_case_logic", "el_min_time_diff_hhmm",
     "Given a list of 'HH:MM' 24-hour times, return the minimum difference in minutes between any two times (wrapping past midnight).",
     "def el_min_time_diff_hhmm(time_points):",
     """def el_min_time_diff_hhmm(time_points):
    mins = sorted(int(t[:2]) * 60 + int(t[3:]) for t in time_points)
    best = 1440 - (mins[-1] - mins[0])
    for i in range(1, len(mins)):
        best = min(best, mins[i] - mins[i - 1])
    return best""",
     ["assert el_min_time_diff_hhmm(['23:59','00:00']) == 1",
      "assert el_min_time_diff_hhmm(['00:00','23:59','00:00']) == 0",
      "assert el_min_time_diff_hhmm(['01:01','02:01','03:00']) == 59",
      "assert el_min_time_diff_hhmm(['12:00','00:00']) == 720"]),

    ("edge_case_logic", "el_simulate_rate_limiter",
     "Given timestamped messages [[ts, msg], ...] (non-decreasing ts), allow printing msg if it hasn't been printed in the last 10 seconds (ts - last_ts >= 10). Return list of booleans.",
     "def el_simulate_rate_limiter(events):",
     """def el_simulate_rate_limiter(events):
    last = {}
    out = []
    for ts, msg in events:
        if msg not in last or ts - last[msg] >= 10:
            last[msg] = ts
            out.append(True)
        else:
            out.append(False)
    return out""",
     ["assert el_simulate_rate_limiter([[1,'foo'],[2,'bar'],[3,'foo'],[8,'bar'],[10,'foo'],[11,'foo']]) == [True,True,False,False,False,True]",
      "assert el_simulate_rate_limiter([[0,'a'],[10,'a'],[20,'a']]) == [True,True,True]",
      "assert el_simulate_rate_limiter([]) == []",
      "assert el_simulate_rate_limiter([[5,'x'],[14,'x'],[15,'x']]) == [True,False,True]"]),

    ("edge_case_logic", "el_calc_progressive_tax",
     "Given tax brackets [[upper_limit_or_None, rate], ...] (ascending) and income, return total tax rounded to 2 decimals.",
     "def el_calc_progressive_tax(brackets, income):",
     """def el_calc_progressive_tax(brackets, income):
    tax = 0.0
    prev = 0.0
    for upper, rate in brackets:
        if income <= prev:
            break
        cap = income if upper == None else min(income, upper)
        tax += (cap - prev) * rate
        prev = cap
    return round(tax, 2)""",
     ["assert el_calc_progressive_tax([[1000,0.1],[3000,0.2],[None,0.3]], 5000) == 1100.0",
      "assert el_calc_progressive_tax([[1000,0.1],[None,0.2]], 0) == 0.0",
      "assert el_calc_progressive_tax([[1000,0.1],[3000,0.2]], 1000) == 100.0",
      "assert el_calc_progressive_tax([[1000,0.1],[None,0.25]], 1001) == 100.25"]),

    ("edge_case_logic", "el_normalize_semver_max",
     "Given a list of 'MAJOR.MINOR.PATCH' version strings, return the highest version by numeric tuple comparison.",
     "def el_normalize_semver_max(versions):",
     """def el_normalize_semver_max(versions):
    return max(versions, key=lambda v: tuple(int(x) for x in v.split('.')))""",
     ["assert el_normalize_semver_max(['1.2.0','1.10.0','1.9.9']) == '1.10.0'",
      "assert el_normalize_semver_max(['0.0.1','0.0.0']) == '0.0.1'",
      "assert el_normalize_semver_max(['2.0.0','10.0.0','3.5.1']) == '10.0.0'",
      "assert el_normalize_semver_max(['1.0.0']) == '1.0.0'"]),

    ("edge_case_logic", "el_deep_merge_dicts",
     "Recursively merge dict b into a copy of dict a: nested dicts are merged, all other values in b override a.",
     "def el_deep_merge_dicts(a, b):",
     """def el_deep_merge_dicts(a, b):
    res = {}
    for k, v in a.items():
        res[k] = el_deep_merge_dicts(v, {}) if isinstance(v, dict) else v
    for k, v in b.items():
        if k in res and isinstance(res[k], dict) and isinstance(v, dict):
            res[k] = el_deep_merge_dicts(res[k], v)
        else:
            res[k] = el_deep_merge_dicts(v, {}) if isinstance(v, dict) else v
    return res""",
     ["assert el_deep_merge_dicts({'a':1,'b':{'x':10,'y':20}}, {'b':{'y':99,'z':30},'c':3}) == {'a':1,'b':{'x':10,'y':99,'z':30},'c':3}",
      "assert el_deep_merge_dicts({'a':{'k':1}}, {'a':5}) == {'a':5}",
      "assert el_deep_merge_dicts({}, {'x':1}) == {'x':1}",
      "assert el_deep_merge_dicts({'a':1}, {}) == {'a':1}"]),

    ("edge_case_logic", "el_balance_bank_ledger",
     "Given initial balances list (1-indexed accounts) and ops ['transfer', a, b, amt], ['deposit', a, amt], ['withdraw', a, amt], return list of booleans indicating whether each op succeeded (invalid account or insufficient funds fails without mutating).",
     "def el_balance_bank_ledger(balances, ops):",
     """def el_balance_bank_ledger(balances, ops):
    bal = balances[:]
    n = len(bal)
    out = []
    for op in ops:
        kind = op[0]
        if kind == 'deposit':
            a, amt = op[1] - 1, op[2]
            if 0 <= a < n and amt >= 0:
                bal[a] += amt; out.append(True)
            else:
                out.append(False)
        elif kind == 'withdraw':
            a, amt = op[1] - 1, op[2]
            if 0 <= a < n and 0 <= amt <= bal[a]:
                bal[a] -= amt; out.append(True)
            else:
                out.append(False)
        elif kind == 'transfer':
            a, b, amt = op[1] - 1, op[2] - 1, op[3]
            if 0 <= a < n and 0 <= b < n and 0 <= amt <= bal[a]:
                bal[a] -= amt; bal[b] += amt; out.append(True)
            else:
                out.append(False)
        else:
            out.append(False)
    return out""",
     ["assert el_balance_bank_ledger([10,100,20], [['withdraw',3,10],['transfer',2,1,20],['deposit',3,20],['transfer',1,3,50],['withdraw',5,1]]) == [True,True,True,False,False]",
      "assert el_balance_bank_ledger([0], [['withdraw',1,1],['deposit',1,5],['withdraw',1,5]]) == [False,True,True]",
      "assert el_balance_bank_ledger([10,10], []) == []",
      "assert el_balance_bank_ledger([5,5], [['transfer',1,1,5]]) == [True]"]),

    ("edge_case_logic", "el_stable_dedup_by_key",
     "Given a list of dicts and a key name, keep only the first occurrence of each distinct dict[key] value preserving order.",
     "def el_stable_dedup_by_key(items, key):",
     """def el_stable_dedup_by_key(items, key):
    seen = set()
    res = []
    for item in items:
        v = item[key]
        if v not in seen:
            seen.add(v)
            res.append(item)
    return res""",
     ["assert el_stable_dedup_by_key([{'id':1,'v':'a'},{'id':2,'v':'b'},{'id':1,'v':'c'}], 'id') == [{'id':1,'v':'a'},{'id':2,'v':'b'}]",
      "assert el_stable_dedup_by_key([], 'id') == []",
      "assert el_stable_dedup_by_key([{'k':None},{'k':None},{'k':1}], 'k') == [{'k':None},{'k':1}]",
      "assert el_stable_dedup_by_key([{'k':1}], 'k') == [{'k':1}]"]),

    ("edge_case_logic", "el_compute_median_sorted",
     "Given a list of numeric values (possibly unsorted), return the exact median as float (None if empty).",
     "def el_compute_median_sorted(nums):",
     """def el_compute_median_sorted(nums):
    if not nums:
        return None
    s = sorted(nums)
    n = len(s)
    m = n // 2
    if n % 2 == 1:
        return float(s[m])
    return (s[m - 1] + s[m]) / 2.0""",
     ["assert el_compute_median_sorted([3,1,2]) == 2.0",
      "assert el_compute_median_sorted([4,1,3,2]) == 2.5",
      "assert el_compute_median_sorted([]) == None",
      "assert el_compute_median_sorted([-10]) == -10.0",
      "assert el_compute_median_sorted([1,2]) == 1.5"]),

    ("edge_case_logic", "el_flatten_dict_dotted",
     "Flatten a nested dict into a single-level dict joining nested keys with '.'. Empty nested dicts are omitted.",
     "def el_flatten_dict_dotted(d):",
     """def el_flatten_dict_dotted(d):
    res = {}
    def walk(prefix, obj):
        for k, v in obj.items():
            nk = f'{prefix}.{k}' if prefix else k
            if isinstance(v, dict):
                walk(nk, v)
            else:
                res[nk] = v
    walk('', d)
    return res""",
     ["assert el_flatten_dict_dotted({'a':1,'b':{'c':2,'d':{'e':3}}}) == {'a':1,'b.c':2,'b.d.e':3}",
      "assert el_flatten_dict_dotted({}) == {}",
      "assert el_flatten_dict_dotted({'a':{},'b':2}) == {'b':2}",
      "assert el_flatten_dict_dotted({'x':{'y':None}}) == {'x.y':None}"]),

    ("edge_case_logic", "el_top_down_pagination",
     "Return the slice of items for 1-indexed page and positive page_size, or [] if page < 1 or out of range.",
     "def el_top_down_pagination(items, page, page_size):",
     """def el_top_down_pagination(items, page, page_size):
    if page < 1 or page_size < 1:
        return []
    start = (page - 1) * page_size
    return items[start:start + page_size]""",
     ["assert el_top_down_pagination([1,2,3,4,5], 1, 2) == [1,2]",
      "assert el_top_down_pagination([1,2,3,4,5], 3, 2) == [5]",
      "assert el_top_down_pagination([1,2,3,4,5], 4, 2) == []",
      "assert el_top_down_pagination([1,2,3], 0, 2) == []",
      "assert el_top_down_pagination([1,2,3], 1, 0) == []"]),

    ("edge_case_logic", "el_list_diff_counts",
     "Given lists old and new, return [added, removed] where added/removed are sorted lists of elements with net count change (including duplicates).",
     "def el_list_diff_counts(old, new):",
     """from collections import Counter
def el_list_diff_counts(old, new):
    co, cn = Counter(old), Counter(new)
    added = sorted((cn - co).elements())
    removed = sorted((co - cn).elements())
    return [added, removed]""",
     ["assert el_list_diff_counts([1,2,2,3], [2,3,3,4]) == [[3,4],[1,2]]",
      "assert el_list_diff_counts([], [1,2]) == [[1,2],[]]",
      "assert el_list_diff_counts([1,1], [1,1]) == [[],[]]",
      "assert el_list_diff_counts([5,4], []) == [[],[4,5]]"]),

    ("edge_case_logic", "el_round_robin_schedule",
     "Given a non-empty list of queues (lists), return elements interleaved in round-robin order skipping exhausted queues.",
     "def el_round_robin_schedule(queues):",
     """def el_round_robin_schedule(queues):
    res = []
    max_len = max((len(q) for q in queues), default=0)
    for i in range(max_len):
        for q in queues:
            if i < len(q):
                res.append(q[i])
    return res""",
     ["assert el_round_robin_schedule([[1,2,3],[4],[5,6]]) == [1,4,5,2,6,3]",
      "assert el_round_robin_schedule([[],[]]) == []",
      "assert el_round_robin_schedule([[7,8]]) == [7,8]",
      "assert el_round_robin_schedule([]) == []"]),

    ("edge_case_logic", "el_parse_query_string",
     "Parse a URL query string (optional leading '?') into a dict mapping key -> list of values in order of appearance.",
     "def el_parse_query_string(qs):",
     """from collections import defaultdict
def el_parse_query_string(qs):
    s = qs[1:] if qs.startswith('?') else qs
    res = defaultdict(list)
    if not s:
        return {}
    for pair in s.split('&'):
        if not pair:
            continue
        if '=' in pair:
            k, v = pair.split('=', 1)
        else:
            k, v = pair, ''
        res[k].append(v)
    return dict(res)""",
     ["assert el_parse_query_string('?a=1&b=2&a=3') == {'a':['1','3'],'b':['2']}",
      "assert el_parse_query_string('') == {}",
      "assert el_parse_query_string('flag&x=y=z') == {'flag':[''],'x':['y=z']}",
      "assert el_parse_query_string('?') == {}"]),

    ("edge_case_logic", "el_roman_safe_sort_names",
     "Given strings like 'Louis IX' and 'Louis VIII', sort by first name ascending, then Roman numeral value ascending.",
     "def el_roman_safe_sort_names(names):",
     """def el_roman_safe_sort_names(names):
    m = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}
    def rval(s):
        tot = 0
        for i, ch in enumerate(s):
            v = m[ch]
            tot += -v if (i + 1 < len(s) and v < m[s[i + 1]]) else v
        return tot
    return sorted(names, key=lambda item: (item.split()[0], rval(item.split()[1])))""",
     ["assert el_roman_safe_sort_names(['Louis IX','Louis VIII','Philippe II']) == ['Louis VIII','Louis IX','Philippe II']",
      "assert el_roman_safe_sort_names(['Henry IV','Henry II','Henry X']) == ['Henry II','Henry IV','Henry X']",
      "assert el_roman_safe_sort_names([]) == []",
      "assert el_roman_safe_sort_names(['Ana I']) == ['Ana I']"]),
]
