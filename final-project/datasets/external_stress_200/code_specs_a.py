"""Code-200 families 1-5 (100 non-trivial Python algorithmic problems)."""
from __future__ import annotations

SPECS_A = [
    # === 1. sliding_window_two_pointers (20) ===
    ("sliding_window", "sw_longest_distinct_substr",
     "Return the length of the longest substring of s with no repeated characters.",
     "def sw_longest_distinct_substr(s):",
     """def sw_longest_distinct_substr(s):
    seen = {}
    left = best = 0
    for right, ch in enumerate(s):
        if ch in seen and seen[ch] >= left:
            left = seen[ch] + 1
        seen[ch] = right
        if right - left + 1 > best:
            best = right - left + 1
    return best""",
     ["assert sw_longest_distinct_substr('') == 0",
      "assert sw_longest_distinct_substr('abcabcbb') == 3",
      "assert sw_longest_distinct_substr('bbbbb') == 1",
      "assert sw_longest_distinct_substr('pwwkew') == 3",
      "assert sw_longest_distinct_substr('dvdf') == 3"]),

    ("sliding_window", "sw_min_subarray_len_ge",
     "Given positive integers nums and target, return the minimal length of a contiguous subarray with sum >= target, or 0 if none exists.",
     "def sw_min_subarray_len_ge(nums, target):",
     """def sw_min_subarray_len_ge(nums, target):
    left = total = 0
    best = len(nums) + 1
    for right, x in enumerate(nums):
        total += x
        while total >= target:
            best = min(best, right - left + 1)
            total -= nums[left]
            left += 1
    return 0 if best > len(nums) else best""",
     ["assert sw_min_subarray_len_ge([2,3,1,2,4,3], 7) == 2",
      "assert sw_min_subarray_len_ge([1,4,4], 4) == 1",
      "assert sw_min_subarray_len_ge([1,1,1,1], 11) == 0",
      "assert sw_min_subarray_len_ge([], 1) == 0",
      "assert sw_min_subarray_len_ge([5], 5) == 1"]),

    ("sliding_window", "sw_max_water_area",
     "Given non-negative bar heights, return the maximum water area formed by two vertical lines and the x-axis.",
     "def sw_max_water_area(heights):",
     """def sw_max_water_area(heights):
    l, r = 0, len(heights) - 1
    best = 0
    while l < r:
        best = max(best, (r - l) * min(heights[l], heights[r]))
        if heights[l] < heights[r]:
            l += 1
        else:
            r -= 1
    return best""",
     ["assert sw_max_water_area([1,8,6,2,5,4,8,3,7]) == 49",
      "assert sw_max_water_area([1,1]) == 1",
      "assert sw_max_water_area([4,3,2,1,4]) == 16",
      "assert sw_max_water_area([0,5]) == 0",
      "assert sw_max_water_area([2]) == 0"]),

    ("sliding_window", "sw_trap_rain_total",
     "Given non-negative elevation heights of width 1 bars, return total units of rainwater trapped.",
     "def sw_trap_rain_total(heights):",
     """def sw_trap_rain_total(heights):
    l, r = 0, len(heights) - 1
    lm = rm = ans = 0
    while l < r:
        if heights[l] < heights[r]:
            lm = max(lm, heights[l])
            ans += lm - heights[l]
            l += 1
        else:
            rm = max(rm, heights[r])
            ans += rm - heights[r]
            r -= 1
    return ans""",
     ["assert sw_trap_rain_total([0,1,0,2,1,0,1,3,2,1,2,1]) == 6",
      "assert sw_trap_rain_total([4,2,0,3,2,5]) == 9",
      "assert sw_trap_rain_total([]) == 0",
      "assert sw_trap_rain_total([1,2,3]) == 0",
      "assert sw_trap_rain_total([5,0,5]) == 5"]),

    ("sliding_window", "sw_count_subarrays_sum_k",
     "Return the number of contiguous subarrays of integer list nums (may contain negatives and zeros) whose sum equals k.",
     "def sw_count_subarrays_sum_k(nums, k):",
     """def sw_count_subarrays_sum_k(nums, k):
    freq = {0: 1}
    pref = ans = 0
    for x in nums:
        pref += x
        ans += freq.get(pref - k, 0)
        freq[pref] = freq.get(pref, 0) + 1
    return ans""",
     ["assert sw_count_subarrays_sum_k([1,1,1], 2) == 2",
      "assert sw_count_subarrays_sum_k([1,2,3], 3) == 2",
      "assert sw_count_subarrays_sum_k([1,-1,0], 0) == 3",
      "assert sw_count_subarrays_sum_k([], 0) == 0",
      "assert sw_count_subarrays_sum_k([0,0,0], 0) == 6"]),

    ("sliding_window", "sw_longest_at_most_k_distinct",
     "Return the length of the longest substring of s containing at most k distinct characters.",
     "def sw_longest_at_most_k_distinct(s, k):",
     """def sw_longest_at_most_k_distinct(s, k):
    if k <= 0:
        return 0
    cnt = {}
    left = best = 0
    for right, ch in enumerate(s):
        cnt[ch] = cnt.get(ch, 0) + 1
        while len(cnt) > k:
            lc = s[left]
            cnt[lc] -= 1
            if cnt[lc] == 0:
                del cnt[lc]
            left += 1
        best = max(best, right - left + 1)
    return best""",
     ["assert sw_longest_at_most_k_distinct('eceba', 2) == 3",
      "assert sw_longest_at_most_k_distinct('aa', 1) == 2",
      "assert sw_longest_at_most_k_distinct('abc', 0) == 0",
      "assert sw_longest_at_most_k_distinct('aabbcc', 2) == 4",
      "assert sw_longest_at_most_k_distinct('', 3) == 0"]),

    ("sliding_window", "sw_min_window_cover",
     "Return the shortest contiguous substring of s that contains all characters of t (with multiplicities), or '' if impossible.",
     "def sw_min_window_cover(s, t):",
     """from collections import Counter
def sw_min_window_cover(s, t):
    if not t or not s:
        return ''
    need = Counter(t)
    missing = len(t)
    left = best_l = best_r = 0
    for right, ch in enumerate(s, 1):
        if need[ch] > 0:
            missing -= 1
        need[ch] -= 1
        if missing == 0:
            while left < right and need[s[left]] < 0:
                need[s[left]] += 1
                left += 1
            if best_r == 0 or right - left < best_r - best_l:
                best_l, best_r = left, right
            need[s[left]] += 1
            missing += 1
            left += 1
    return s[best_l:best_r]""",
     ["assert sw_min_window_cover('ADOBECODEBANC', 'ABC') == 'BANC'",
      "assert sw_min_window_cover('a', 'a') == 'a'",
      "assert sw_min_window_cover('a', 'aa') == ''",
      "assert sw_min_window_cover('aaflslflsldkalskaaa', 'aaa') == 'aaa'",
      "assert sw_min_window_cover('', 'a') == ''"]),

    ("sliding_window", "sw_find_anagram_indices",
     "Return a sorted list of all start indices in s where a substring is an anagram of p.",
     "def sw_find_anagram_indices(s, p):",
     """from collections import Counter
def sw_find_anagram_indices(s, p):
    n, m = len(s), len(p)
    if m == 0 or n < m:
        return []
    need = Counter(p)
    win = Counter(s[:m])
    res = [0] if win == need else []
    for i in range(m, n):
        win[s[i]] += 1
        old = s[i - m]
        win[old] -= 1
        if win[old] == 0:
            del win[old]
        if win == need:
            res.append(i - m + 1)
    return res""",
     ["assert sw_find_anagram_indices('cbaebabacd', 'abc') == [0, 6]",
      "assert sw_find_anagram_indices('abab', 'ab') == [0, 1, 2]",
      "assert sw_find_anagram_indices('a', 'ab') == []",
      "assert sw_find_anagram_indices('aaaa', 'aa') == [0, 1, 2]",
      "assert sw_find_anagram_indices('', 'a') == []"]),

    ("sliding_window", "sw_three_sum_zero",
     "Return all unique sorted triplets [a, b, c] from integer list nums such that a + b + c == 0, sorted lexicographically.",
     "def sw_three_sum_zero(nums):",
     """def sw_three_sum_zero(nums):
    nums = sorted(nums)
    n = len(nums)
    res = []
    for i in range(n - 2):
        if i > 0 and nums[i] == nums[i - 1]:
            continue
        l, r = i + 1, n - 1
        while l < r:
            s = nums[i] + nums[l] + nums[r]
            if s < 0:
                l += 1
            elif s > 0:
                r -= 1
            else:
                res.append([nums[i], nums[l], nums[r]])
                l += 1
                r -= 1
                while l < r and nums[l] == nums[l - 1]:
                    l += 1
                while l < r and nums[r] == nums[r + 1]:
                    r -= 1
    return res""",
     ["assert sw_three_sum_zero([-1,0,1,2,-1,-4]) == [[-1,-1,2],[-1,0,1]]",
      "assert sw_three_sum_zero([0,0,0,0]) == [[0,0,0]]",
      "assert sw_three_sum_zero([1,2,-2,-1]) == []",
      "assert sw_three_sum_zero([]) == []",
      "assert sw_three_sum_zero([-2,0,1,1,2]) == [[-2,0,2],[-2,1,1]]"]),

    ("sliding_window", "sw_max_ones_after_k_flips",
     "Given a binary list nums and integer k, return the maximum length of a contiguous subarray containing at most k zeros.",
     "def sw_max_ones_after_k_flips(nums, k):",
     """def sw_max_ones_after_k_flips(nums, k):
    left = zeros = best = 0
    for right, v in enumerate(nums):
        if v == 0:
            zeros += 1
        while zeros > k:
            if nums[left] == 0:
                zeros -= 1
            left += 1
        best = max(best, right - left + 1)
    return best""",
     ["assert sw_max_ones_after_k_flips([1,1,1,0,0,0,1,1,1,1,0], 2) == 6",
      "assert sw_max_ones_after_k_flips([0,0,1,1,0,0,1,1,1,0,1,1,0,0,0,1,1,1,1], 3) == 10",
      "assert sw_max_ones_after_k_flips([0,0,0], 0) == 0",
      "assert sw_max_ones_after_k_flips([], 2) == 0",
      "assert sw_max_ones_after_k_flips([1,1,1], 0) == 3"]),

    ("sliding_window", "sw_longest_char_replace",
     "Given string s and integer k, return the length of the longest substring that can be made of identical characters with at most k replacements.",
     "def sw_longest_char_replace(s, k):",
     """def sw_longest_char_replace(s, k):
    cnt = {}
    left = max_freq = best = 0
    for right, ch in enumerate(s):
        cnt[ch] = cnt.get(ch, 0) + 1
        max_freq = max(max_freq, cnt[ch])
        while (right - left + 1) - max_freq > k:
            cnt[s[left]] -= 1
            left += 1
        best = max(best, right - left + 1)
    return best""",
     ["assert sw_longest_char_replace('ABAB', 2) == 4",
      "assert sw_longest_char_replace('AABABBA', 1) == 4",
      "assert sw_longest_char_replace('AAAA', 0) == 4",
      "assert sw_longest_char_replace('', 2) == 0",
      "assert sw_longest_char_replace('ABCDE', 1) == 2"]),

    ("sliding_window", "sw_count_subarrays_product_lt",
     "Given positive integers nums and integer k, count contiguous subarrays whose product is strictly less than k.",
     "def sw_count_subarrays_product_lt(nums, k):",
     """def sw_count_subarrays_product_lt(nums, k):
    if k <= 1:
        return 0
    prod = 1
    left = ans = 0
    for right, x in enumerate(nums):
        prod *= x
        while prod >= k:
            prod //= nums[left]
            left += 1
        ans += right - left + 1
    return ans""",
     ["assert sw_count_subarrays_product_lt([10,5,2,6], 100) == 8",
      "assert sw_count_subarrays_product_lt([1,2,3], 0) == 0",
      "assert sw_count_subarrays_product_lt([1,1,1], 1) == 0",
      "assert sw_count_subarrays_product_lt([1,1,1], 2) == 6",
      "assert sw_count_subarrays_product_lt([5,10], 5) == 0"]),

    ("sliding_window", "sw_shortest_unsorted_len",
     "Return the length of the shortest contiguous subarray that, if sorted ascending, makes the whole list nums sorted ascending.",
     "def sw_shortest_unsorted_len(nums):",
     """def sw_shortest_unsorted_len(nums):
    n = len(nums)
    if n < 2:
        return 0
    max_so_far = nums[0]
    right = -1
    for i in range(1, n):
        if nums[i] < max_so_far:
            right = i
        else:
            max_so_far = nums[i]
    if right == -1:
        return 0
    min_so_far = nums[-1]
    left = 0
    for i in range(n - 2, -1, -1):
        if nums[i] > min_so_far:
            left = i
        else:
            min_so_far = nums[i]
    return right - left + 1""",
     ["assert sw_shortest_unsorted_len([2,6,4,8,10,9,15]) == 5",
      "assert sw_shortest_unsorted_len([1,2,3,4]) == 0",
      "assert sw_shortest_unsorted_len([1]) == 0",
      "assert sw_shortest_unsorted_len([3,2,1]) == 3",
      "assert sw_shortest_unsorted_len([1,3,2,2,2]) == 4"]),

    ("sliding_window", "sw_max_sum_distinct_len_k",
     "Return the maximum sum of any contiguous subarray of length k whose elements are all distinct, or 0 if none exists.",
     "def sw_max_sum_distinct_len_k(nums, k):",
     """def sw_max_sum_distinct_len_k(nums, k):
    if k <= 0 or k > len(nums):
        return 0
    cnt = {}
    s = best = 0
    for i, x in enumerate(nums):
        s += x
        cnt[x] = cnt.get(x, 0) + 1
        if i >= k:
            old = nums[i - k]
            s -= old
            cnt[old] -= 1
            if cnt[old] == 0:
                del cnt[old]
        if i >= k - 1 and len(cnt) == k:
            best = max(best, s)
    return best""",
     ["assert sw_max_sum_distinct_len_k([1,5,4,2,9,9,9], 3) == 15",
      "assert sw_max_sum_distinct_len_k([4,4,4], 3) == 0",
      "assert sw_max_sum_distinct_len_k([1,2,3], 1) == 3",
      "assert sw_max_sum_distinct_len_k([1,2], 3) == 0",
      "assert sw_max_sum_distinct_len_k([9,9,9,1,2,3], 3) == 12"]),

    ("sliding_window", "sw_count_exact_k_distinct",
     "Return the number of contiguous subarrays of nums that contain exactly k distinct integers.",
     "def sw_count_exact_k_distinct(nums, k):",
     """def sw_count_exact_k_distinct(nums, k):
    def at_most(m):
        if m <= 0:
            return 0
        cnt = {}
        left = total = 0
        for right, x in enumerate(nums):
            cnt[x] = cnt.get(x, 0) + 1
            while len(cnt) > m:
                old = nums[left]
                cnt[old] -= 1
                if cnt[old] == 0:
                    del cnt[old]
                left += 1
            total += right - left + 1
        return total
    return at_most(k) - at_most(k - 1)""",
     ["assert sw_count_exact_k_distinct([1,2,1,2,3], 2) == 7",
      "assert sw_count_exact_k_distinct([1,2,1,3,4], 3) == 3",
      "assert sw_count_exact_k_distinct([1,1,1], 1) == 6",
      "assert sw_count_exact_k_distinct([1,1,1], 2) == 0",
      "assert sw_count_exact_k_distinct([], 1) == 0"]),

    ("sliding_window", "sw_longest_mountain_len",
     "Return the length of the longest strictly increasing then strictly decreasing subarray (mountain, length >= 3), or 0 if none.",
     "def sw_longest_mountain_len(arr):",
     """def sw_longest_mountain_len(arr):
    n = len(arr)
    best = 0
    i = 1
    while i < n - 1:
        if arr[i - 1] < arr[i] > arr[i + 1]:
            l, r = i - 1, i + 1
            while l > 0 and arr[l - 1] < arr[l]:
                l -= 1
            while r < n - 1 and arr[r] > arr[r + 1]:
                r += 1
            best = max(best, r - l + 1)
            i = r + 1
        else:
            i += 1
    return best""",
     ["assert sw_longest_mountain_len([2,1,4,7,3,2,5]) == 5",
      "assert sw_longest_mountain_len([2,2,2]) == 0",
      "assert sw_longest_mountain_len([1,2,3]) == 0",
      "assert sw_longest_mountain_len([0,1,2,3,4,5,4,3,2,1,0]) == 11",
      "assert sw_longest_mountain_len([1,2]) == 0"]),

    ("sliding_window", "sw_pair_sum_sorted_indices",
     "Given a non-decreasing list of integers nums and target, return the 0-based index pair [i, j] (i < j) summing to target, or None.",
     "def sw_pair_sum_sorted_indices(nums, target):",
     """def sw_pair_sum_sorted_indices(nums, target):
    l, r = 0, len(nums) - 1
    while l < r:
        s = nums[l] + nums[r]
        if s == target:
            return [l, r]
        if s < target:
            l += 1
        else:
            r -= 1
    return None""",
     ["assert sw_pair_sum_sorted_indices([2,7,11,15], 9) == [0,1]",
      "assert sw_pair_sum_sorted_indices([2,3,4], 6) == [0,2]",
      "assert sw_pair_sum_sorted_indices([-3,0,2,4], -1) == [0,2]",
      "assert sw_pair_sum_sorted_indices([1,2,3], 10) == None",
      "assert sw_pair_sum_sorted_indices([5], 5) == None"]),

    ("sliding_window", "sw_remove_dups_allow_two",
     "Return a new list keeping elements of sorted list nums in order so that each value appears at most twice.",
     "def sw_remove_dups_allow_two(nums):",
     """def sw_remove_dups_allow_two(nums):
    res = []
    for x in nums:
        if len(res) < 2 or res[-2] != x:
            res.append(x)
    return res""",
     ["assert sw_remove_dups_allow_two([1,1,1,2,2,3]) == [1,1,2,2,3]",
      "assert sw_remove_dups_allow_two([0,0,1,1,1,1,2,3,3]) == [0,0,1,1,2,3,3]",
      "assert sw_remove_dups_allow_two([]) == []",
      "assert sw_remove_dups_allow_two([5,5,5,5]) == [5,5]",
      "assert sw_remove_dups_allow_two([1,2,3]) == [1,2,3]"]),

    ("sliding_window", "sw_min_boats_limit",
     "Each boat carries at most 2 people with combined weight <= limit. Return minimum boats needed for people weights (all <= limit).",
     "def sw_min_boats_limit(weights, limit):",
     """def sw_min_boats_limit(weights, limit):
    w = sorted(weights)
    l, r = 0, len(w) - 1
    boats = 0
    while l <= r:
        if w[l] + w[r] <= limit:
            l += 1
        r -= 1
        boats += 1
    return boats""",
     ["assert sw_min_boats_limit([1,2], 3) == 1",
      "assert sw_min_boats_limit([3,2,2,1], 3) == 3",
      "assert sw_min_boats_limit([3,5,3,4], 5) == 4",
      "assert sw_min_boats_limit([], 5) == 0",
      "assert sw_min_boats_limit([2,2,2,2], 4) == 2"]),

    ("sliding_window", "sw_longest_even_sum_subarray",
     "Return the length of the longest contiguous subarray of integers whose sum is even.",
     "def sw_longest_even_sum_subarray(nums):",
     """def sw_longest_even_sum_subarray(nums):
    first = {0: -1}
    par = best = 0
    for i, x in enumerate(nums):
        par ^= (x & 1)
        if par in first:
            best = max(best, i - first[par])
        else:
            first[par] = i
    return best""",
     ["assert sw_longest_even_sum_subarray([1,2,3,4]) == 4",
      "assert sw_longest_even_sum_subarray([1,2,2,2]) == 3",
      "assert sw_longest_even_sum_subarray([1]) == 0",
      "assert sw_longest_even_sum_subarray([2]) == 1",
      "assert sw_longest_even_sum_subarray([]) == 0"]),

    # === 2. dynamic_programming (20) ===
    ("dynamic_programming", "dp_lis_length",
     "Return the length of the longest strictly increasing subsequence of integer list nums.",
     "def dp_lis_length(nums):",
     """from bisect import bisect_left
def dp_lis_length(nums):
    tails = []
    for x in nums:
        i = bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)""",
     ["assert dp_lis_length([10,9,2,5,3,7,101,18]) == 4",
      "assert dp_lis_length([0,1,0,3,2,3]) == 4",
      "assert dp_lis_length([7,7,7,7]) == 1",
      "assert dp_lis_length([]) == 0",
      "assert dp_lis_length([5,4,3,2,1]) == 1"]),

    ("dynamic_programming", "dp_coin_change_min",
     "Given coin denominations (infinite supply) and amount, return the fewest coins needed to make amount, or -1 if impossible.",
     "def dp_coin_change_min(coins, amount):",
     """def dp_coin_change_min(coins, amount):
    inf = amount + 1
    dp = [0] + [inf] * amount
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a and dp[a - c] + 1 < dp[a]:
                dp[a] = dp[a - c] + 1
    return -1 if dp[amount] == inf else dp[amount]""",
     ["assert dp_coin_change_min([1,2,5], 11) == 3",
      "assert dp_coin_change_min([2], 3) == -1",
      "assert dp_coin_change_min([1], 0) == 0",
      "assert dp_coin_change_min([1,3,4], 6) == 2",
      "assert dp_coin_change_min([2,5,10,1], 27) == 4"]),

    ("dynamic_programming", "dp_coin_change_ways",
     "Given distinct positive coin denominations and target amount, return the number of unordered combinations that sum to amount.",
     "def dp_coin_change_ways(coins, amount):",
     """def dp_coin_change_ways(coins, amount):
    dp = [1] + [0] * amount
    for c in coins:
        for a in range(c, amount + 1):
            dp[a] += dp[a - c]
    return dp[amount]""",
     ["assert dp_coin_change_ways([1,2,5], 5) == 4",
      "assert dp_coin_change_ways([2], 3) == 0",
      "assert dp_coin_change_ways([10], 10) == 1",
      "assert dp_coin_change_ways([1,2], 0) == 1",
      "assert dp_coin_change_ways([2,3,5], 9) == 3"]),

    ("dynamic_programming", "dp_house_robber_circle",
     "Houses arranged in a circle have non-negative money values. Adjacent houses cannot both be robbed. Return the maximum total.",
     "def dp_house_robber_circle(nums):",
     """def dp_house_robber_circle(nums):
    if not nums:
        return 0
    if len(nums) == 1:
        return nums[0]
    def rob_line(arr):
        prev2 = prev1 = 0
        for x in arr:
            prev2, prev1 = prev1, max(prev1, prev2 + x)
        return prev1
    return max(rob_line(nums[:-1]), rob_line(nums[1:]))""",
     ["assert dp_house_robber_circle([2,3,2]) == 3",
      "assert dp_house_robber_circle([1,2,3,1]) == 4",
      "assert dp_house_robber_circle([1,2,3]) == 3",
      "assert dp_house_robber_circle([5]) == 5",
      "assert dp_house_robber_circle([]) == 0"]),

    ("dynamic_programming", "dp_grid_paths_obstacles",
     "Given a 2D grid where 0 is open and 1 is blocked, return the number of paths from top-left to bottom-right moving only right or down.",
     "def dp_grid_paths_obstacles(grid):",
     """def dp_grid_paths_obstacles(grid):
    if not grid or not grid[0] or grid[0][0] == 1:
        return 0
    m, n = len(grid), len(grid[0])
    dp = [0] * n
    dp[0] = 1
    for r in range(m):
        for c in range(n):
            if grid[r][c] == 1:
                dp[c] = 0
            elif c > 0:
                dp[c] += dp[c - 1]
    return dp[-1]""",
     ["assert dp_grid_paths_obstacles([[0,0,0],[0,1,0],[0,0,0]]) == 2",
      "assert dp_grid_paths_obstacles([[0,1],[0,0]]) == 1",
      "assert dp_grid_paths_obstacles([[1,0],[0,0]]) == 0",
      "assert dp_grid_paths_obstacles([[0,0],[0,1]]) == 0",
      "assert dp_grid_paths_obstacles([[0]]) == 1"]),

    ("dynamic_programming", "dp_can_partition_equal",
     "Return True if non-negative integer list nums can be partitioned into two subsets with equal sum, else False.",
     "def dp_can_partition_equal(nums):",
     """def dp_can_partition_equal(nums):
    total = sum(nums)
    if total % 2 == 1:
        return False
    target = total // 2
    bits = 1
    for x in nums:
        bits |= bits << x
    return bool((bits >> target) & 1)""",
     ["assert dp_can_partition_equal([1,5,11,5]) == True",
      "assert dp_can_partition_equal([1,2,3,5]) == False",
      "assert dp_can_partition_equal([2,2,1,1]) == True",
      "assert dp_can_partition_equal([]) == True",
      "assert dp_can_partition_equal([1,2,5]) == False"]),

    ("dynamic_programming", "dp_lcs_length",
     "Return the length of the longest common subsequence between strings a and b.",
     "def dp_lcs_length(a, b):",
     """def dp_lcs_length(a, b):
    n = len(b)
    dp = [0] * (n + 1)
    for ca in a:
        prev = 0
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    return dp[n]""",
     ["assert dp_lcs_length('abcde', 'ace') == 3",
      "assert dp_lcs_length('abc', 'abc') == 3",
      "assert dp_lcs_length('abc', 'def') == 0",
      "assert dp_lcs_length('', 'abc') == 0",
      "assert dp_lcs_length('bl', 'yby') == 1"]),

    ("dynamic_programming", "dp_knapsack_01",
     "Given weights, values, and integer capacity, return the maximum total value achievable without exceeding capacity (each item used at most once).",
     "def dp_knapsack_01(weights, values, capacity):",
     """def dp_knapsack_01(weights, values, capacity):
    dp = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for c in range(capacity, w - 1, -1):
            if dp[c - w] + v > dp[c]:
                dp[c] = dp[c - w] + v
    return dp[capacity]""",
     ["assert dp_knapsack_01([1,3,4,5], [1,4,5,7], 7) == 9",
      "assert dp_knapsack_01([2,3,4], [3,4,5], 0) == 0",
      "assert dp_knapsack_01([5], [10], 4) == 0",
      "assert dp_knapsack_01([1,2,3], [6,10,12], 5) == 22",
      "assert dp_knapsack_01([], [], 10) == 0"]),

    ("dynamic_programming", "dp_decode_num_ways",
     "Mapping '1'..'26' to 'A'..'Z', return the number of ways to decode a digit string s.",
     "def dp_decode_num_ways(s):",
     """def dp_decode_num_ways(s):
    if not s or s[0] == '0':
        return 0
    prev2, prev1 = 1, 1
    for i in range(1, len(s)):
        cur = 0
        if s[i] != '0':
            cur += prev1
        two = int(s[i - 1:i + 1])
        if 10 <= two <= 26:
            cur += prev2
        prev2, prev1 = prev1, cur
    return prev1""",
     ["assert dp_decode_num_ways('12') == 2",
      "assert dp_decode_num_ways('226') == 3",
      "assert dp_decode_num_ways('06') == 0",
      "assert dp_decode_num_ways('10') == 1",
      "assert dp_decode_num_ways('2101') == 1"]),

    ("dynamic_programming", "dp_word_break_bool",
     "Return True if string s can be segmented into a sequence of one or more words from word_dict.",
     "def dp_word_break_bool(s, word_dict):",
     """def dp_word_break_bool(s, word_dict):
    words = set(word_dict)
    n = len(s)
    dp = [True] + [False] * n
    for i in range(1, n + 1):
        for j in range(i):
            if dp[j] and s[j:i] in words:
                dp[i] = True
                break
    return dp[n]""",
     ["assert dp_word_break_bool('leetcode', ['leet','code']) == True",
      "assert dp_word_break_bool('applepenapple', ['apple','pen']) == True",
      "assert dp_word_break_bool('catsandog', ['cats','dog','sand','and','cat']) == False",
      "assert dp_word_break_bool('', ['a']) == True",
      "assert dp_word_break_bool('aaaaaaa', ['aaaa','aaa']) == True"]),

    ("dynamic_programming", "dp_longest_palin_subseq",
     "Return the length of the longest palindromic subsequence in string s.",
     "def dp_longest_palin_subseq(s):",
     """def dp_longest_palin_subseq(s):
    n = len(s)
    if n == 0:
        return 0
    dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = 1
        for j in range(i + 1, n):
            if s[i] == s[j]:
                dp[i][j] = dp[i + 1][j - 1] + 2
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j - 1])
    return dp[0][n - 1]""",
     ["assert dp_longest_palin_subseq('bbbab') == 4",
      "assert dp_longest_palin_subseq('cbbd') == 2",
      "assert dp_longest_palin_subseq('') == 0",
      "assert dp_longest_palin_subseq('a') == 1",
      "assert dp_longest_palin_subseq('abcdef') == 1"]),

    ("dynamic_programming", "dp_min_path_triangle",
     "Given a triangle array of integers, return the minimum path sum from top to bottom moving to adjacent indices on the row below.",
     "def dp_min_path_triangle(triangle):",
     """def dp_min_path_triangle(triangle):
    if not triangle:
        return 0
    dp = triangle[-1][:]
    for r in range(len(triangle) - 2, -1, -1):
        dp = [triangle[r][c] + min(dp[c], dp[c + 1]) for c in range(len(triangle[r]))]
    return dp[0]""",
     ["assert dp_min_path_triangle([[2],[3,4],[6,5,7],[4,1,8,3]]) == 11",
      "assert dp_min_path_triangle([[-10]]) == -10",
      "assert dp_min_path_triangle([[-1],[2,3],[1,-1,-3]]) == -1",
      "assert dp_min_path_triangle([]) == 0",
      "assert dp_min_path_triangle([[1],[2,1],[3,2,1]]) == 3"]),

    ("dynamic_programming", "dp_max_stock_cooldown",
     "Given daily stock prices, maximize profit with unlimited transactions except you must cool down 1 day after selling.",
     "def dp_max_stock_cooldown(prices):",
     """def dp_max_stock_cooldown(prices):
    if not prices:
        return 0
    hold = -prices[0]
    sold = 0
    rest = 0
    for p in prices[1:]:
        prev_sold = sold
        sold = hold + p
        hold = max(hold, rest - p)
        rest = max(rest, prev_sold)
    return max(sold, rest)""",
     ["assert dp_max_stock_cooldown([1,2,3,0,2]) == 3",
      "assert dp_max_stock_cooldown([1]) == 0",
      "assert dp_max_stock_cooldown([5,4,3,2,1]) == 0",
      "assert dp_max_stock_cooldown([]) == 0",
      "assert dp_max_stock_cooldown([1,4,2,7]) == 6"]),

    ("dynamic_programming", "dp_max_square_ones",
     "Given a 2D matrix of 0s and 1s, return the area of the largest square containing only 1s.",
     "def dp_max_square_ones(matrix):",
     """def dp_max_square_ones(matrix):
    if not matrix or not matrix[0]:
        return 0
    m, n = len(matrix), len(matrix[0])
    dp = [0] * (n + 1)
    best = 0
    for r in range(1, m + 1):
        prev = 0
        for c in range(1, n + 1):
            tmp = dp[c]
            if matrix[r - 1][c - 1] == 1:
                dp[c] = min(dp[c], dp[c - 1], prev) + 1
                if dp[c] > best:
                    best = dp[c]
            else:
                dp[c] = 0
            prev = tmp
    return best * best""",
     ["assert dp_max_square_ones([[1,0,1,0,0],[1,0,1,1,1],[1,1,1,1,1],[1,0,0,1,0]]) == 4",
      "assert dp_max_square_ones([[0,1],[1,0]]) == 1",
      "assert dp_max_square_ones([[0]]) == 0",
      "assert dp_max_square_ones([[1,1,1],[1,1,1],[1,1,1]]) == 9",
      "assert dp_max_square_ones([]) == 0"]),

    ("dynamic_programming", "dp_distinct_subseq_count",
     "Return the number of distinct subsequences of s that equal t.",
     "def dp_distinct_subseq_count(s, t):",
     """def dp_distinct_subseq_count(s, t):
    m = len(t)
    dp = [1] + [0] * m
    for ch in s:
        for j in range(m, 0, -1):
            if ch == t[j - 1]:
                dp[j] += dp[j - 1]
    return dp[m]""",
     ["assert dp_distinct_subseq_count('rabbbit', 'rabbit') == 3",
      "assert dp_distinct_subseq_count('babgbag', 'bag') == 5",
      "assert dp_distinct_subseq_count('abc', '') == 1",
      "assert dp_distinct_subseq_count('', 'a') == 0",
      "assert dp_distinct_subseq_count('aaa', 'aa') == 3"]),

    ("dynamic_programming", "dp_min_cost_climb_stairs",
     "Given step costs, you may start at step 0 or 1 and climb 1 or 2 steps at a time. Return minimum cost to reach past the last step.",
     "def dp_min_cost_climb_stairs(cost):",
     """def dp_min_cost_climb_stairs(cost):
    a = b = 0
    for c in cost:
        a, b = b, min(a, b) + c
    return min(a, b)""",
     ["assert dp_min_cost_climb_stairs([10,15,20]) == 15",
      "assert dp_min_cost_climb_stairs([1,100,1,1,1,100,1,1,100,1]) == 6",
      "assert dp_min_cost_climb_stairs([0,0]) == 0",
      "assert dp_min_cost_climb_stairs([5,2]) == 2",
      "assert dp_min_cost_climb_stairs([1,2,3,4]) == 4"]),

    ("dynamic_programming", "dp_num_squares_sum",
     "Return the least number of perfect square numbers (1, 4, 9, ...) that sum to positive integer n.",
     "def dp_num_squares_sum(n):",
     """def dp_num_squares_sum(n):
    dp = [0] + [n] * n
    for i in range(1, n + 1):
        j = 1
        while j * j <= i:
            if dp[i - j * j] + 1 < dp[i]:
                dp[i] = dp[i - j * j] + 1
            j += 1
    return dp[n]""",
     ["assert dp_num_squares_sum(12) == 3",
      "assert dp_num_squares_sum(13) == 2",
      "assert dp_num_squares_sum(1) == 1",
      "assert dp_num_squares_sum(7) == 4",
      "assert dp_num_squares_sum(16) == 1"]),

    ("dynamic_programming", "dp_rod_cut_max",
     "Given prices where prices[i] is the price of a rod of length i+1, return the maximum revenue from cutting a rod of length len(prices).",
     "def dp_rod_cut_max(prices):",
     """def dp_rod_cut_max(prices):
    n = len(prices)
    dp = [0] * (n + 1)
    for length in range(1, n + 1):
        dp[length] = max(prices[k - 1] + dp[length - k] for k in range(1, length + 1))
    return dp[n]""",
     ["assert dp_rod_cut_max([1,5,8,9,10,17,17,20]) == 22",
      "assert dp_rod_cut_max([3,5,8,9,10,17,17,20]) == 24",
      "assert dp_rod_cut_max([]) == 0",
      "assert dp_rod_cut_max([5]) == 5",
      "assert dp_rod_cut_max([2,5,7,8]) == 10"]),

    ("dynamic_programming", "dp_wiggle_max_len",
     "Return the length of the longest subsequence of nums where consecutive differences strictly alternate between positive and negative.",
     "def dp_wiggle_max_len(nums):",
     """def dp_wiggle_max_len(nums):
    if not nums:
        return 0
    up = down = 1
    for i in range(1, len(nums)):
        if nums[i] > nums[i - 1]:
            up = down + 1
        elif nums[i] < nums[i - 1]:
            down = up + 1
    return max(up, down)""",
     ["assert dp_wiggle_max_len([1,7,4,9,2,5]) == 6",
      "assert dp_wiggle_max_len([1,17,5,10,13,15,10,5,16,8]) == 7",
      "assert dp_wiggle_max_len([1,2,3,4,5]) == 2",
      "assert dp_wiggle_max_len([3,3,3]) == 1",
      "assert dp_wiggle_max_len([]) == 0"]),

    ("dynamic_programming", "dp_count_lis_ways",
     "Return the number of distinct longest strictly increasing subsequences in integer list nums.",
     "def dp_count_lis_ways(nums):",
     """def dp_count_lis_ways(nums):
    n = len(nums)
    if n == 0:
        return 0
    lengths = [1] * n
    counts = [1] * n
    for i in range(n):
        for j in range(i):
            if nums[j] < nums[i]:
                if lengths[j] + 1 > lengths[i]:
                    lengths[i] = lengths[j] + 1
                    counts[i] = counts[j]
                elif lengths[j] + 1 == lengths[i]:
                    counts[i] += counts[j]
    best = max(lengths)
    return sum(c for l, c in zip(lengths, counts) if l == best)""",
     ["assert dp_count_lis_ways([1,3,5,4,7]) == 2",
      "assert dp_count_lis_ways([2,2,2,2,2]) == 5",
      "assert dp_count_lis_ways([]) == 0",
      "assert dp_count_lis_ways([1,2,4,3,5,4,7,2]) == 3",
      "assert dp_count_lis_ways([10]) == 1"]),

    # === 3. graphs_and_grids (20) ===
    ("graphs_grids", "gg_count_islands",
     "Given a 2D grid of 0 (water) and 1 (land), return the number of 4-connected islands.",
     "def gg_count_islands(grid):",
     """from collections import deque
def gg_count_islands(grid):
    if not grid or not grid[0]:
        return 0
    m, n = len(grid), len(grid[0])
    seen = [[False] * n for _ in range(m)]
    cnt = 0
    for r in range(m):
        for c in range(n):
            if grid[r][c] == 1 and not seen[r][c]:
                cnt += 1
                q = deque([(r, c)])
                seen[r][c] = True
                while q:
                    cr, cc = q.popleft()
                    for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < m and 0 <= nc < n and not seen[nr][nc] and grid[nr][nc] == 1:
                            seen[nr][nc] = True
                            q.append((nr, nc))
    return cnt""",
     ["assert gg_count_islands([[1,1,0,0],[1,0,0,1],[0,0,1,1]]) == 2",
      "assert gg_count_islands([[0,0],[0,0]]) == 0",
      "assert gg_count_islands([[1,0],[0,1]]) == 2",
      "assert gg_count_islands([]) == 0",
      "assert gg_count_islands([[1,1],[1,1]]) == 1"]),

    ("graphs_grids", "gg_shortest_grid_bfs",
     "Given a binary grid (0 open, 1 wall), return shortest 4-directional step count from (0,0) to (m-1,n-1), or -1 if unreachable.",
     "def gg_shortest_grid_bfs(grid):",
     """from collections import deque
def gg_shortest_grid_bfs(grid):
    if not grid or not grid[0] or grid[0][0] == 1:
        return -1
    m, n = len(grid), len(grid[0])
    if grid[m - 1][n - 1] == 1:
        return -1
    if m == 1 and n == 1:
        return 0
    seen = {(0, 0)}
    q = deque([(0, 0, 0)])
    while q:
        r, c, d = q.popleft()
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < m and 0 <= nc < n and grid[nr][nc] == 0 and (nr, nc) not in seen:
                if nr == m - 1 and nc == n - 1:
                    return d + 1
                seen.add((nr, nc))
                q.append((nr, nc, d + 1))
    return -1""",
     ["assert gg_shortest_grid_bfs([[0,0,0],[1,1,0],[0,0,0]]) == 4",
      "assert gg_shortest_grid_bfs([[0,1],[1,0]]) == -1",
      "assert gg_shortest_grid_bfs([[0]]) == 0",
      "assert gg_shortest_grid_bfs([[1]]) == -1",
      "assert gg_shortest_grid_bfs([[0,0],[0,0]]) == 2"]),

    ("graphs_grids", "gg_can_finish_courses",
     "Given num_courses (0..n-1) and prerequisite pairs [course, prereq], return True if all courses can be completed (no cycle).",
     "def gg_can_finish_courses(num_courses, prerequisites):",
     """from collections import deque
def gg_can_finish_courses(num_courses, prerequisites):
    adj = [[] for _ in range(num_courses)]
    indeg = [0] * num_courses
    for u, v in prerequisites:
        adj[v].append(u)
        indeg[u] += 1
    q = deque(i for i in range(num_courses) if indeg[i] == 0)
    done = 0
    while q:
        x = q.popleft()
        done += 1
        for y in adj[x]:
            indeg[y] -= 1
            if indeg[y] == 0:
                q.append(y)
    return done == num_courses""",
     ["assert gg_can_finish_courses(2, [[1,0]]) == True",
      "assert gg_can_finish_courses(2, [[1,0],[0,1]]) == False",
      "assert gg_can_finish_courses(4, [[1,0],[2,1],[3,2]]) == True",
      "assert gg_can_finish_courses(3, [[0,1],[1,2],[2,0]]) == False",
      "assert gg_can_finish_courses(1, []) == True"]),

    ("graphs_grids", "gg_topo_order_lex",
     "Return the lexicographically smallest topological ordering of nodes 0..n-1 given directed edges [u, v] (u before v), or [] if a cycle exists.",
     "def gg_topo_order_lex(n, edges):",
     """import heapq
def gg_topo_order_lex(n, edges):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    heap = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    return order if len(order) == n else []""",
     ["assert gg_topo_order_lex(4, [[2,0],[1,0],[3,2]]) == [1,3,2,0]",
      "assert gg_topo_order_lex(2, [[0,1],[1,0]]) == []",
      "assert gg_topo_order_lex(3, []) == [0,1,2]",
      "assert gg_topo_order_lex(3, [[0,2],[1,2]]) == [0,1,2]",
      "assert gg_topo_order_lex(1, []) == [0]"]),

    ("graphs_grids", "gg_is_bipartite_graph",
     "Given an undirected graph as adjacency list (0..n-1), return True if it is 2-colorable (bipartite).",
     "def gg_is_bipartite_graph(adj):",
     """from collections import deque
def gg_is_bipartite_graph(adj):
    n = len(adj)
    color = [-1] * n
    for s in range(n):
        if color[s] != -1:
            continue
        color[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if color[v] == -1:
                    color[v] = 1 - color[u]
                    q.append(v)
                elif color[v] == color[u]:
                    return False
    return True""",
     ["assert gg_is_bipartite_graph([[1,3],[0,2],[1,3],[0,2]]) == True",
      "assert gg_is_bipartite_graph([[1,2,3],[0,2],[0,1,3],[0,2]]) == False",
      "assert gg_is_bipartite_graph([[],[2],[1]]) == True",
      "assert gg_is_bipartite_graph([[]]) == True",
      "assert gg_is_bipartite_graph([[1,2],[0,2],[0,1]]) == False"]),

    ("graphs_grids", "gg_dijkstra_dist",
     "Given n nodes (0..n-1), directed weighted edges [u, v, w] (w >= 0), and source src, return list of shortest distances (-1 if unreachable).",
     "def gg_dijkstra_dist(n, edges, src):",
     """import heapq
def gg_dijkstra_dist(n, edges, src):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [-1] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if dist[v] == -1 or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist""",
     ["assert gg_dijkstra_dist(4, [[0,1,1],[0,2,4],[1,2,2],[2,3,1]], 0) == [0,1,3,4]",
      "assert gg_dijkstra_dist(3, [[0,1,5]], 0) == [0,5,-1]",
      "assert gg_dijkstra_dist(1, [], 0) == [0]",
      "assert gg_dijkstra_dist(3, [[0,1,10],[1,2,1],[0,2,2]], 0) == [0,10,2]",
      "assert gg_dijkstra_dist(3, [[0,1,0],[1,2,0]], 0) == [0,0,0]"]),

    ("graphs_grids", "gg_rotting_minutes",
     "Grid has 0 empty, 1 fresh orange, 2 rotten orange. Each minute rotten spreads 4-directionally. Return minutes until none fresh, or -1.",
     "def gg_rotting_minutes(grid):",
     """from collections import deque
def gg_rotting_minutes(grid):
    m, n = len(grid), len(grid[0])
    q = deque()
    fresh = 0
    for r in range(m):
        for c in range(n):
            if grid[r][c] == 2:
                q.append((r, c, 0))
            elif grid[r][c] == 1:
                fresh += 1
    seen = set()
    mins = 0
    while q:
        r, c, t = q.popleft()
        mins = max(mins, t)
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < m and 0 <= nc < n and grid[nr][nc] == 1 and (nr, nc) not in seen:
                seen.add((nr, nc))
                fresh -= 1
                q.append((nr, nc, t + 1))
    return mins if fresh == 0 else -1""",
     ["assert gg_rotting_minutes([[2,1,1],[1,1,0],[0,1,1]]) == 4",
      "assert gg_rotting_minutes([[2,1,1],[0,1,1],[1,0,1]]) == -1",
      "assert gg_rotting_minutes([[0,2]]) == 0",
      "assert gg_rotting_minutes([[0]]) == 0",
      "assert gg_rotting_minutes([[1]]) == -1"]),

    ("graphs_grids", "gg_max_island_area",
     "Return the maximum 4-connected area of 1s in a binary grid (0 if no 1s).",
     "def gg_max_island_area(grid):",
     """from collections import deque
def gg_max_island_area(grid):
    if not grid or not grid[0]:
        return 0
    m, n = len(grid), len(grid[0])
    seen = set()
    best = 0
    for r in range(m):
        for c in range(n):
            if grid[r][c] == 1 and (r, c) not in seen:
                q = deque([(r, c)])
                seen.add((r, c))
                area = 0
                while q:
                    cr, cc = q.popleft()
                    area += 1
                    for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < m and 0 <= nc < n and grid[nr][nc] == 1 and (nr, nc) not in seen:
                            seen.add((nr, nc))
                            q.append((nr, nc))
                best = max(best, area)
    return best""",
     ["assert gg_max_island_area([[0,1,1,0],[0,1,0,0],[1,1,0,1]]) == 5",
      "assert gg_max_island_area([[0,0],[0,0]]) == 0",
      "assert gg_max_island_area([[1]]) == 1",
      "assert gg_max_island_area([[1,0],[0,1]]) == 1",
      "assert gg_max_island_area([]) == 0"]),

    ("graphs_grids", "gg_count_components_edges",
     "Given n vertices (0..n-1) and undirected edges [u, v], return the number of connected components.",
     "def gg_count_components_edges(n, edges):",
     """def gg_count_components_edges(n, edges):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    comp = n
    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            comp -= 1
    return comp""",
     ["assert gg_count_components_edges(5, [[0,1],[1,2],[3,4]]) == 2",
      "assert gg_count_components_edges(5, [[0,1],[1,2],[2,3],[3,4]]) == 1",
      "assert gg_count_components_edges(4, []) == 4",
      "assert gg_count_components_edges(3, [[0,1],[1,0]]) == 2",
      "assert gg_count_components_edges(0, []) == 0"]),

    ("graphs_grids", "gg_redundant_edge",
     "Given undirected edges forming a tree plus one extra edge (nodes labeled 1..n), return the last edge that creates a cycle.",
     "def gg_redundant_edge(edges):",
     """def gg_redundant_edge(edges):
    n = len(edges)
    parent = list(range(n + 1))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            return [u, v]
        parent[ru] = rv
    return []""",
     ["assert gg_redundant_edge([[1,2],[1,3],[2,3]]) == [2,3]",
      "assert gg_redundant_edge([[1,2],[2,3],[3,4],[1,4],[1,5]]) == [1,4]",
      "assert gg_redundant_edge([[1,2],[2,1]]) == [2,1]",
      "assert gg_redundant_edge([[1,3],[3,2],[2,4],[4,1]]) == [4,1]",
      "assert gg_redundant_edge([[2,3],[1,2],[1,3]]) == [1,3]"]),

    ("graphs_grids", "gg_word_ladder_len",
     "Return the number of words in the shortest transformation sequence from begin to end changing 1 letter at a time through word_list, or 0 if none.",
     "def gg_word_ladder_len(begin, end, word_list):",
     """from collections import deque
def gg_word_ladder_len(begin, end, word_list):
    words = set(word_list)
    if end not in words:
        return 0
    q = deque([(begin, 1)])
    seen = {begin}
    alpha = 'abcdefghijklmnopqrstuvwxyz'
    while q:
        w, d = q.popleft()
        if w == end:
            return d
        for i in range(len(w)):
            for ch in alpha:
                if ch != w[i]:
                    nw = w[:i] + ch + w[i + 1:]
                    if nw in words and nw not in seen:
                        seen.add(nw)
                        q.append((nw, d + 1))
    return 0""",
     ["assert gg_word_ladder_len('hit', 'cog', ['hot','dot','dog','lot','log','cog']) == 5",
      "assert gg_word_ladder_len('hit', 'cog', ['hot','dot','dog','lot','log']) == 0",
      "assert gg_word_ladder_len('a', 'c', ['a','b','c']) == 2",
      "assert gg_word_ladder_len('cat', 'dog', ['cot','cog','dog']) == 4",
      "assert gg_word_ladder_len('hit', 'hit', ['hit']) == 1"]),

    ("graphs_grids", "gg_island_perimeter_calc",
     "Given a binary grid (1 land, 0 water), return the total perimeter of all land cells.",
     "def gg_island_perimeter_calc(grid):",
     """def gg_island_perimeter_calc(grid):
    m, n = len(grid), len(grid[0])
    p = 0
    for r in range(m):
        for c in range(n):
            if grid[r][c] == 1:
                p += 4
                if r > 0 and grid[r - 1][c] == 1:
                    p -= 2
                if c > 0 and grid[r][c - 1] == 1:
                    p -= 2
    return p""",
     ["assert gg_island_perimeter_calc([[0,1,0,0],[1,1,1,0],[0,1,0,0],[1,1,0,0]]) == 16",
      "assert gg_island_perimeter_calc([[1]]) == 4",
      "assert gg_island_perimeter_calc([[1,0]]) == 4",
      "assert gg_island_perimeter_calc([[1,1],[1,1]]) == 8",
      "assert gg_island_perimeter_calc([[0,0],[0,0]]) == 0"]),

    ("graphs_grids", "gg_surrounded_regions_flip",
     "Given a 2D board of 'X' and 'O', return a new board where every 'O' region not connected to the border is flipped to 'X'.",
     "def gg_surrounded_regions_flip(board):",
     """from collections import deque
def gg_surrounded_regions_flip(board):
    if not board or not board[0]:
        return []
    m, n = len(board), len(board[0])
    safe = set()
    q = deque()
    for r in range(m):
        for c in (0, n - 1):
            if board[r][c] == 'O' and (r, c) not in safe:
                safe.add((r, c))
                q.append((r, c))
    for c in range(n):
        for r in (0, m - 1):
            if board[r][c] == 'O' and (r, c) not in safe:
                safe.add((r, c))
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < m and 0 <= nc < n and board[nr][nc] == 'O' and (nr, nc) not in safe:
                safe.add((nr, nc))
                q.append((nr, nc))
    return [['O' if (r, c) in safe else 'X' for c in range(n)] for r in range(m)]""",
     ["assert gg_surrounded_regions_flip([['X','X','X','X'],['X','O','O','X'],['X','X','O','X'],['X','O','X','X']]) == [['X','X','X','X'],['X','X','X','X'],['X','X','X','X'],['X','O','X','X']]",
      "assert gg_surrounded_regions_flip([['X']]) == [['X']]",
      "assert gg_surrounded_regions_flip([['O']]) == [['O']]",
      "assert gg_surrounded_regions_flip([['X','O','X'],['O','O','O'],['X','O','X']]) == [['X','O','X'],['O','O','O'],['X','O','X']]",
      "assert gg_surrounded_regions_flip([]) == []"]),

    ("graphs_grids", "gg_cheapest_k_stops",
     "Given n cities, directed flights [u, v, price], src, dst, and max k stops, return cheapest price or -1.",
     "def gg_cheapest_k_stops(n, flights, src, dst, k):",
     """def gg_cheapest_k_stops(n, flights, src, dst, k):
    inf = 10**18
    dist = [inf] * n
    dist[src] = 0
    for _ in range(k + 1):
        nxt = dist[:]
        for u, v, w in flights:
            if dist[u] + w < nxt[v]:
                nxt[v] = dist[u] + w
        dist = nxt
    return -1 if dist[dst] >= inf else dist[dst]""",
     ["assert gg_cheapest_k_stops(3, [[0,1,100],[1,2,100],[0,2,500]], 0, 2, 1) == 200",
      "assert gg_cheapest_k_stops(3, [[0,1,100],[1,2,100],[0,2,500]], 0, 2, 0) == 500",
      "assert gg_cheapest_k_stops(3, [[0,1,100]], 0, 2, 2) == -1",
      "assert gg_cheapest_k_stops(4, [[0,1,1],[0,2,5],[1,2,1],[2,3,1]], 0, 3, 1) == 6",
      "assert gg_cheapest_k_stops(4, [[0,1,1],[0,2,5],[1,2,1],[2,3,1]], 0, 3, 2) == 3"]),

    ("graphs_grids", "gg_word_exists_grid",
     "Return True if word can be formed from sequentially 4-adjacent cells in board without reusing any cell.",
     "def gg_word_exists_grid(board, word):",
     """def gg_word_exists_grid(board, word):
    if not word:
        return True
    if not board or not board[0]:
        return False
    m, n = len(board), len(board[0])
    seen = set()
    def dfs(r, c, i):
        if board[r][c] != word[i]:
            return False
        if i == len(word) - 1:
            return True
        seen.add((r, c))
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < m and 0 <= nc < n and (nr, nc) not in seen:
                if dfs(nr, nc, i + 1):
                    return True
        seen.remove((r, c))
        return False
    return any(dfs(r, c, 0) for r in range(m) for c in range(n))""",
     ["assert gg_word_exists_grid([['A','B','C','E'],['S','F','C','S'],['A','D','E','E']], 'ABCCED') == True",
      "assert gg_word_exists_grid([['A','B','C','E'],['S','F','C','S'],['A','D','E','E']], 'SEE') == True",
      "assert gg_word_exists_grid([['A','B','C','E'],['S','F','C','S'],['A','D','E','E']], 'ABCB') == False",
      "assert gg_word_exists_grid([['A']], 'A') == True",
      "assert gg_word_exists_grid([['A']], 'B') == False"]),

    ("graphs_grids", "gg_has_path_directed",
     "Given directed edges [u, v], return True if there is a path from src to dst.",
     "def gg_has_path_directed(n, edges, src, dst):",
     """from collections import deque
def gg_has_path_directed(n, edges, src, dst):
    if src == dst:
        return True
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    seen = {src}
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v == dst:
                return True
            if v not in seen:
                seen.add(v)
                q.append(v)
    return False""",
     ["assert gg_has_path_directed(4, [[0,1],[1,2],[2,3]], 0, 3) == True",
      "assert gg_has_path_directed(4, [[0,1],[2,3]], 0, 3) == False",
      "assert gg_has_path_directed(3, [[0,1],[1,0]], 0, 2) == False",
      "assert gg_has_path_directed(1, [], 0, 0) == True",
      "assert gg_has_path_directed(3, [[1,0]], 0, 1) == False"]),

    ("graphs_grids", "gg_flood_fill_grid",
     "Return a copy of image after 4-connected flood fill starting at (sr, sc) replacing its color with new_color.",
     "def gg_flood_fill_grid(image, sr, sc, new_color):",
     """from collections import deque
def gg_flood_fill_grid(image, sr, sc, new_color):
    out = [row[:] for row in image]
    old = out[sr][sc]
    if old == new_color:
        return out
    m, n = len(out), len(out[0])
    q = deque([(sr, sc)])
    out[sr][sc] = new_color
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < m and 0 <= nc < n and out[nr][nc] == old:
                out[nr][nc] = new_color
                q.append((nr, nc))
    return out""",
     ["assert gg_flood_fill_grid([[1,1,1],[1,1,0],[1,0,1]], 1, 1, 2) == [[2,2,2],[2,2,0],[2,0,1]]",
      "assert gg_flood_fill_grid([[0,0,0],[0,0,0]], 0, 0, 0) == [[0,0,0],[0,0,0]]",
      "assert gg_flood_fill_grid([[1,0],[0,1]], 0, 0, 9) == [[9,0],[0,1]]",
      "assert gg_flood_fill_grid([[5]], 0, 0, 3) == [[3]]",
      "assert gg_flood_fill_grid([[1,2],[2,1]], 0, 1, 7) == [[1,7],[2,1]]"]),

    ("graphs_grids", "gg_longest_inc_matrix_path",
     "Return the length of the longest strictly increasing 4-directional path in integer matrix.",
     "def gg_longest_inc_matrix_path(matrix):",
     """from functools import lru_cache
def gg_longest_inc_matrix_path(matrix):
    if not matrix or not matrix[0]:
        return 0
    m, n = len(matrix), len(matrix[0])
    @lru_cache(None)
    def dfs(r, c):
        best = 1
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < m and 0 <= nc < n and matrix[nr][nc] > matrix[r][c]:
                best = max(best, 1 + dfs(nr, nc))
        return best
    return max(dfs(r, c) for r in range(m) for c in range(n))""",
     ["assert gg_longest_inc_matrix_path([[9,9,4],[6,6,8],[2,1,1]]) == 4",
      "assert gg_longest_inc_matrix_path([[3,4,5],[3,2,6],[2,2,1]]) == 4",
      "assert gg_longest_inc_matrix_path([[1]]) == 1",
      "assert gg_longest_inc_matrix_path([[5,5],[5,5]]) == 1",
      "assert gg_longest_inc_matrix_path([]) == 0"]),

    ("graphs_grids", "gg_mst_kruskal_weight",
     "Given n vertices (0..n-1) and undirected weighted edges [u, v, w], return minimum spanning tree total weight, or -1 if disconnected.",
     "def gg_mst_kruskal_weight(n, edges):",
     """def gg_mst_kruskal_weight(n, edges):
    if n <= 1:
        return 0
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = used = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            total += w
            used += 1
            if used == n - 1:
                return total
    return -1""",
     ["assert gg_mst_kruskal_weight(4, [[0,1,1],[0,2,4],[1,2,2],[2,3,3],[1,3,5]]) == 6",
      "assert gg_mst_kruskal_weight(3, [[0,1,2]]) == -1",
      "assert gg_mst_kruskal_weight(1, []) == 0",
      "assert gg_mst_kruskal_weight(3, [[0,1,5],[1,2,5],[0,2,1]]) == 6",
      "assert gg_mst_kruskal_weight(2, [[0,1,7]]) == 7"]),

    ("graphs_grids", "gg_nearest_zero_dist",
     "Given a binary matrix with at least one 0, return a matrix where each cell holds the Manhattan distance to the nearest 0.",
     "def gg_nearest_zero_dist(mat):",
     """from collections import deque
def gg_nearest_zero_dist(mat):
    m, n = len(mat), len(mat[0])
    dist = [[-1] * n for _ in range(m)]
    q = deque()
    for r in range(m):
        for c in range(n):
            if mat[r][c] == 0:
                dist[r][c] = 0
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < m and 0 <= nc < n and dist[nr][nc] == -1:
                dist[nr][nc] = dist[r][c] + 1
                q.append((nr, nc))
    return dist""",
     ["assert gg_nearest_zero_dist([[0,0,0],[0,1,0],[1,1,1]]) == [[0,0,0],[0,1,0],[1,2,1]]",
      "assert gg_nearest_zero_dist([[0,0,0],[0,1,0],[0,0,0]]) == [[0,0,0],[0,1,0],[0,0,0]]",
      "assert gg_nearest_zero_dist([[0]]) == [[0]]",
      "assert gg_nearest_zero_dist([[1,1,0]]) == [[2,1,0]]",
      "assert gg_nearest_zero_dist([[0,1],[1,1]]) == [[0,1],[1,2]]"]),

    # === 4. intervals_and_greedy (20) ===
    ("intervals_greedy", "ig_merge_intervals",
     "Given a list of closed intervals [start, end], merge all overlapping intervals and return them sorted.",
     "def ig_merge_intervals(intervals):",
     """def ig_merge_intervals(intervals):
    if not intervals:
        return []
    res = []
    for s, e in sorted(intervals):
        if res and s <= res[-1][1]:
            if e > res[-1][1]:
                res[-1][1] = e
        else:
            res.append([s, e])
    return res""",
     ["assert ig_merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
      "assert ig_merge_intervals([[1,4],[4,5]]) == [[1,5]]",
      "assert ig_merge_intervals([]) == []",
      "assert ig_merge_intervals([[5,7],[1,2],[3,4]]) == [[1,2],[3,4],[5,7]]",
      "assert ig_merge_intervals([[1,10],[2,3],[4,8]]) == [[1,10]]"]),

    ("intervals_greedy", "ig_min_meeting_rooms",
     "Given half-open meeting intervals [start, end), return the minimum number of conference rooms required.",
     "def ig_min_meeting_rooms(intervals):",
     """def ig_min_meeting_rooms(intervals):
    events = []
    for s, e in intervals:
        events.append((s, 1))
        events.append((e, -1))
    events.sort()
    cur = best = 0
    for _, delta in events:
        cur += delta
        if cur > best:
            best = cur
    return best""",
     ["assert ig_min_meeting_rooms([[0,30],[5,10],[15,20]]) == 2",
      "assert ig_min_meeting_rooms([[7,10],[2,4]]) == 1",
      "assert ig_min_meeting_rooms([[1,5],[5,10]]) == 1",
      "assert ig_min_meeting_rooms([]) == 0",
      "assert ig_min_meeting_rooms([[1,4],[2,5],[3,6]]) == 3"]),

    ("intervals_greedy", "ig_erase_overlap_min",
     "Given half-open intervals [start, end), return the minimum number of intervals to remove so the rest do not overlap.",
     "def ig_erase_overlap_min(intervals):",
     """def ig_erase_overlap_min(intervals):
    if not intervals:
        return 0
    ivs = sorted(intervals, key=lambda x: x[1])
    end = ivs[0][1]
    keep = 1
    for s, e in ivs[1:]:
        if s >= end:
            keep += 1
            end = e
    return len(ivs) - keep""",
     ["assert ig_erase_overlap_min([[1,2],[2,3],[3,4],[1,3]]) == 1",
      "assert ig_erase_overlap_min([[1,2],[1,2],[1,2]]) == 2",
      "assert ig_erase_overlap_min([[1,2],[2,3]]) == 0",
      "assert ig_erase_overlap_min([]) == 0",
      "assert ig_erase_overlap_min([[1,100],[11,22],[1,11],[2,12]]) == 2"]),

    ("intervals_greedy", "ig_insert_interval",
     "Given sorted non-overlapping intervals and new_iv=[s, e], insert and merge as needed, returning sorted result.",
     "def ig_insert_interval(intervals, new_iv):",
     """def ig_insert_interval(intervals, new_iv):
    res = []
    ns, ne = new_iv
    placed = False
    for s, e in intervals:
        if e < ns:
            res.append([s, e])
        elif s > ne:
            if not placed:
                res.append([ns, ne])
                placed = True
            res.append([s, e])
        else:
            ns = min(ns, s)
            ne = max(ne, e)
    if not placed:
        res.append([ns, ne])
    return res""",
     ["assert ig_insert_interval([[1,3],[6,9]], [2,5]) == [[1,5],[6,9]]",
      "assert ig_insert_interval([[1,2],[3,5],[6,7],[8,10],[12,16]], [4,8]) == [[1,2],[3,10],[12,16]]",
      "assert ig_insert_interval([], [5,7]) == [[5,7]]",
      "assert ig_insert_interval([[1,5]], [2,3]) == [[1,5]]",
      "assert ig_insert_interval([[3,5],[8,10]], [1,2]) == [[1,2],[3,5],[8,10]]"]),

    ("intervals_greedy", "ig_can_jump_end",
     "Given non-negative jump lengths nums, return True if you can reach the last index starting from index 0.",
     "def ig_can_jump_end(nums):",
     """def ig_can_jump_end(nums):
    reach = 0
    for i, x in enumerate(nums):
        if i > reach:
            return False
        reach = max(reach, i + x)
    return True""",
     ["assert ig_can_jump_end([2,3,1,1,4]) == True",
      "assert ig_can_jump_end([3,2,1,0,4]) == False",
      "assert ig_can_jump_end([0]) == True",
      "assert ig_can_jump_end([2,0,0]) == True",
      "assert ig_can_jump_end([0,1]) == False"]),

    ("intervals_greedy", "ig_min_jumps_end",
     "Given non-negative jump lengths guaranteeing reachability to the last index, return the minimum number of jumps.",
     "def ig_min_jumps_end(nums):",
     """def ig_min_jumps_end(nums):
    jumps = cur_end = farthest = 0
    for i in range(len(nums) - 1):
        farthest = max(farthest, i + nums[i])
        if i == cur_end:
            jumps += 1
            cur_end = farthest
    return jumps""",
     ["assert ig_min_jumps_end([2,3,1,1,4]) == 2",
      "assert ig_min_jumps_end([2,3,0,1,4]) == 2",
      "assert ig_min_jumps_end([0]) == 0",
      "assert ig_min_jumps_end([1,1,1,1]) == 3",
      "assert ig_min_jumps_end([5,1,1,1,1]) == 1"]),

    ("intervals_greedy", "ig_gas_station_start",
     "Circular route has gas[i] and cost[i] to next station. Return unique valid start index or -1 if impossible.",
     "def ig_gas_station_start(gas, cost):",
     """def ig_gas_station_start(gas, cost):
    if sum(gas) < sum(cost):
        return -1
    tank = start = 0
    for i, (g, c) in enumerate(zip(gas, cost)):
        tank += g - c
        if tank < 0:
            tank = 0
            start = i + 1
    return start""",
     ["assert ig_gas_station_start([1,2,3,4,5], [3,4,5,1,2]) == 3",
      "assert ig_gas_station_start([2,3,4], [3,4,3]) == -1",
      "assert ig_gas_station_start([5,1,2,3,4], [4,4,1,5,1]) == 4",
      "assert ig_gas_station_start([2], [2]) == 0",
      "assert ig_gas_station_start([1], [2]) == -1"]),

    ("intervals_greedy", "ig_candy_min_total",
     "Children in a line have ratings. Each gets >= 1 candy and strictly higher-rated neighbors get more. Return minimum total candies.",
     "def ig_candy_min_total(ratings):",
     """def ig_candy_min_total(ratings):
    n = len(ratings)
    if n == 0:
        return 0
    c = [1] * n
    for i in range(1, n):
        if ratings[i] > ratings[i - 1]:
            c[i] = c[i - 1] + 1
    for i in range(n - 2, -1, -1):
        if ratings[i] > ratings[i + 1]:
            c[i] = max(c[i], c[i + 1] + 1)
    return sum(c)""",
     ["assert ig_candy_min_total([1,0,2]) == 5",
      "assert ig_candy_min_total([1,2,2]) == 4",
      "assert ig_candy_min_total([1,3,2,2,1]) == 7",
      "assert ig_candy_min_total([]) == 0",
      "assert ig_candy_min_total([5]) == 1"]),

    ("intervals_greedy", "ig_min_arrows_balloons",
     "Given closed horizontal balloon intervals [x_start, x_end], return minimum vertical arrows needed to burst all.",
     "def ig_min_arrows_balloons(points):",
     """def ig_min_arrows_balloons(points):
    if not points:
        return 0
    pts = sorted(points, key=lambda x: x[1])
    arrows = 1
    pos = pts[0][1]
    for s, e in pts[1:]:
        if s > pos:
            arrows += 1
            pos = e
    return arrows""",
     ["assert ig_min_arrows_balloons([[10,16],[2,8],[1,6],[7,12]]) == 2",
      "assert ig_min_arrows_balloons([[1,2],[3,4],[5,6],[7,8]]) == 4",
      "assert ig_min_arrows_balloons([[1,2],[2,3],[3,4],[4,5]]) == 2",
      "assert ig_min_arrows_balloons([]) == 0",
      "assert ig_min_arrows_balloons([[1,10]]) == 1"]),

    ("intervals_greedy", "ig_task_scheduler_len",
     "Given task labels and cooldown n between identical tasks, return minimum intervals to execute all tasks.",
     "def ig_task_scheduler_len(tasks, n):",
     """from collections import Counter
def ig_task_scheduler_len(tasks, n):
    if not tasks:
        return 0
    cnt = Counter(tasks)
    max_f = max(cnt.values())
    max_cnt = sum(1 for v in cnt.values() if v == max_f)
    return max(len(tasks), (max_f - 1) * (n + 1) + max_cnt)""",
     ["assert ig_task_scheduler_len(['A','A','A','B','B','B'], 2) == 8",
      "assert ig_task_scheduler_len(['A','A','A','B','B','B'], 0) == 6",
      "assert ig_task_scheduler_len(['A','A','A','A','A','A','B','C','D','E','F','G'], 2) == 16",
      "assert ig_task_scheduler_len([], 3) == 0",
      "assert ig_task_scheduler_len(['A'], 5) == 1"]),

    ("intervals_greedy", "ig_partition_labels_sizes",
     "Partition string s into as many parts as possible so each letter appears in at most one part. Return list of part lengths.",
     "def ig_partition_labels_sizes(s):",
     """def ig_partition_labels_sizes(s):
    last = {ch: i for i, ch in enumerate(s)}
    res = []
    start = end = 0
    for i, ch in enumerate(s):
        end = max(end, last[ch])
        if i == end:
            res.append(end - start + 1)
            start = i + 1
    return res""",
     ["assert ig_partition_labels_sizes('ababcbacadefegdehijhklij') == [9,7,8]",
      "assert ig_partition_labels_sizes('eccbbbbdec') == [10]",
      "assert ig_partition_labels_sizes('abc') == [1,1,1]",
      "assert ig_partition_labels_sizes('') == []",
      "assert ig_partition_labels_sizes('a') == [1]"]),

    ("intervals_greedy", "ig_interval_intersection",
     "Given two sorted lists of disjoint closed intervals, return their closed intersections sorted.",
     "def ig_interval_intersection(a, b):",
     """def ig_interval_intersection(a, b):
    i = j = 0
    res = []
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo <= hi:
            res.append([lo, hi])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return res""",
     ["assert ig_interval_intersection([[0,2],[5,10],[13,23],[24,25]], [[1,5],[8,12],[15,24],[25,26]]) == [[1,2],[5,5],[8,10],[15,23],[24,24],[25,25]]",
      "assert ig_interval_intersection([[1,3],[5,9]], []) == []",
      "assert ig_interval_intersection([[1,2]], [[3,4]]) == []",
      "assert ig_interval_intersection([[1,5]], [[2,3]]) == [[2,3]]",
      "assert ig_interval_intersection([], []) == []"]),

    ("intervals_greedy", "ig_lemonade_change_ok",
     "Each lemonade costs 5. Customers pay with 5, 10, or 20 in order. Starting with no change, return True if you can give exact change to all.",
     "def ig_lemonade_change_ok(bills):",
     """def ig_lemonade_change_ok(bills):
    five = ten = 0
    for b in bills:
        if b == 5:
            five += 1
        elif b == 10:
            if five == 0:
                return False
            five -= 1
            ten += 1
        else:
            if ten > 0 and five > 0:
                ten -= 1
                five -= 1
            elif five >= 3:
                five -= 3
            else:
                return False
    return True""",
     ["assert ig_lemonade_change_ok([5,5,5,10,20]) == True",
      "assert ig_lemonade_change_ok([5,5,10,10,20]) == False",
      "assert ig_lemonade_change_ok([10,10]) == False",
      "assert ig_lemonade_change_ok([5,5,5,5,20,20]) == False",
      "assert ig_lemonade_change_ok([]) == True"]),

    ("intervals_greedy", "ig_assign_cookies_max",
     "Each child has greed factor g[i], each cookie has size s[j] (1 cookie per child). Return max satisfied children.",
     "def ig_assign_cookies_max(g, s):",
     """def ig_assign_cookies_max(g, s):
    g, s = sorted(g), sorted(s)
    i = j = 0
    while i < len(g) and j < len(s):
        if s[j] >= g[i]:
            i += 1
        j += 1
    return i""",
     ["assert ig_assign_cookies_max([1,2,3], [1,1]) == 1",
      "assert ig_assign_cookies_max([1,2], [1,2,3]) == 2",
      "assert ig_assign_cookies_max([3,4,5], [1,2]) == 0",
      "assert ig_assign_cookies_max([], [1,2]) == 0",
      "assert ig_assign_cookies_max([1,2,3], []) == 0"]),

    ("intervals_greedy", "ig_covered_total_length",
     "Given a list of closed intervals [start, end], return the total length covered by their union.",
     "def ig_covered_total_length(intervals):",
     """def ig_covered_total_length(intervals):
    if not intervals:
        return 0
    ivs = sorted(intervals)
    cur_s, cur_e = ivs[0]
    total = 0
    for s, e in ivs[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)""",
     ["assert ig_covered_total_length([[1,4],[2,6],[8,10]]) == 7",
      "assert ig_covered_total_length([[1,2],[2,3]]) == 2",
      "assert ig_covered_total_length([]) == 0",
      "assert ig_covered_total_length([[5,5]]) == 0",
      "assert ig_covered_total_length([[1,10],[3,5]]) == 9"]),

    ("intervals_greedy", "ig_max_events_attended",
     "Given events [start_day, end_day] (inclusive), you may attend at most 1 event per day on any day in its range. Return max events attended.",
     "def ig_max_events_attended(events):",
     """import heapq
def ig_max_events_attended(events):
    ev = sorted(events)
    i = n = 0
    n = len(ev)
    pq = []
    day = 0
    ans = 0
    while i < n or pq:
        if not pq:
            day = ev[i][0]
        while i < n and ev[i][0] <= day:
            heapq.heappush(pq, ev[i][1])
            i += 1
        heapq.heappop(pq)
        ans += 1
        day += 1
        while pq and pq[0] < day:
            heapq.heappop(pq)
    return ans""",
     ["assert ig_max_events_attended([[1,2],[2,3],[3,4]]) == 3",
      "assert ig_max_events_attended([[1,2],[2,3],[3,4],[1,2]]) == 4",
      "assert ig_max_events_attended([[1,1],[1,1],[1,1]]) == 1",
      "assert ig_max_events_attended([]) == 0",
      "assert ig_max_events_attended([[1,4],[4,4],[2,2],[3,4],[1,1]]) == 4"]),

    ("intervals_greedy", "ig_largest_concat_number",
     "Given non-negative integers nums, arrange them to form the largest possible decimal number and return it as a string.",
     "def ig_largest_concat_number(nums):",
     """from functools import cmp_to_key
def ig_largest_concat_number(nums):
    if not nums:
        return ''
    strs = [str(x) for x in nums]
    strs.sort(key=cmp_to_key(lambda a, b: -1 if a + b > b + a else (1 if a + b < b + a else 0)))
    if strs[0] == '0':
        return '0'
    return ''.join(strs)""",
     ["assert ig_largest_concat_number([10,2]) == '210'",
      "assert ig_largest_concat_number([3,30,34,5,9]) == '9534330'",
      "assert ig_largest_concat_number([0,0]) == '0'",
      "assert ig_largest_concat_number([1]) == '1'",
      "assert ig_largest_concat_number([8308,8308,830]) == '83088308830'"]),

    ("intervals_greedy", "ig_remove_k_digits_min",
     "Given non-negative integer string num and integer k, remove k digits to produce the smallest possible number string (no leading zeros unless '0').",
     "def ig_remove_k_digits_min(num, k):",
     """def ig_remove_k_digits_min(num, k):
    st = []
    for ch in num:
        while k > 0 and st and st[-1] > ch:
            st.pop()
            k -= 1
        st.append(ch)
    if k > 0:
        st = st[:-k]
    res = ''.join(st).lstrip('0')
    return res or '0'""",
     ["assert ig_remove_k_digits_min('1432219', 3) == '1219'",
      "assert ig_remove_k_digits_min('10200', 1) == '200'",
      "assert ig_remove_k_digits_min('10', 2) == '0'",
      "assert ig_remove_k_digits_min('9', 1) == '0'",
      "assert ig_remove_k_digits_min('112', 1) == '11'"]),

    ("intervals_greedy", "ig_min_refuel_stops",
     "Car starts with start_fuel heading to target. Stations are sorted [pos, fuel]. Return minimum stops to reach target, or -1.",
     "def ig_min_refuel_stops(target, start_fuel, stations):",
     """import heapq
def ig_min_refuel_stops(target, start_fuel, stations):
    pq = []
    fuel = start_fuel
    prev = stops = 0
    for pos, amt in stations + [[target, 0]]:
        fuel -= pos - prev
        while fuel < 0 and pq:
            fuel -= heapq.heappop(pq)
            stops += 1
        if fuel < 0:
            return -1
        heapq.heappush(pq, -amt)
        prev = pos
    return stops""",
     ["assert ig_min_refuel_stops(1, 1, []) == 0",
      "assert ig_min_refuel_stops(100, 1, [[10,100]]) == -1",
      "assert ig_min_refuel_stops(100, 10, [[10,60],[20,30],[30,30],[60,40]]) == 2",
      "assert ig_min_refuel_stops(100, 50, [[25,25],[50,50]]) == 1",
      "assert ig_min_refuel_stops(100, 100, []) == 0"]),

    ("intervals_greedy", "ig_max_gap_sorted",
     "Return the maximum gap between two successive elements of nums in its sorted form (0 if len < 2).",
     "def ig_max_gap_sorted(nums):",
     """def ig_max_gap_sorted(nums):
    if len(nums) < 2:
        return 0
    s = sorted(nums)
    return max(s[i] - s[i - 1] for i in range(1, len(s)))""",
     ["assert ig_max_gap_sorted([3,6,9,1]) == 3",
      "assert ig_max_gap_sorted([10]) == 0",
      "assert ig_max_gap_sorted([1,1,1]) == 0",
      "assert ig_max_gap_sorted([-5,10,0]) == 10",
      "assert ig_max_gap_sorted([]) == 0"]),

    # === 5. monotonic_stack_queue_heap (20) ===
    ("stack_heap", "sh_next_greater_circular",
     "Given a circular integer list nums, return a list where element i is the next strictly greater element moving clockwise, or -1 if none.",
     "def sh_next_greater_circular(nums):",
     """def sh_next_greater_circular(nums):
    n = len(nums)
    res = [-1] * n
    st = []
    for i in range(2 * n):
        x = nums[i % n]
        while st and nums[st[-1]] < x:
            res[st.pop()] = x
        if i < n:
            st.append(i)
    return res""",
     ["assert sh_next_greater_circular([1,2,1]) == [2,-1,2]",
      "assert sh_next_greater_circular([1,2,3,4,3]) == [2,3,4,-1,4]",
      "assert sh_next_greater_circular([5,5,5]) == [-1,-1,-1]",
      "assert sh_next_greater_circular([]) == []",
      "assert sh_next_greater_circular([3,8,4,1,2]) == [8,-1,8,2,3]"]),

    ("stack_heap", "sh_daily_temp_wait",
     "Given daily temperatures, return a list of how many days you wait until a strictly warmer temperature, or 0 if never.",
     "def sh_daily_temp_wait(temps):",
     """def sh_daily_temp_wait(temps):
    res = [0] * len(temps)
    st = []
    for i, t in enumerate(temps):
        while st and temps[st[-1]] < t:
            j = st.pop()
            res[j] = i - j
        st.append(i)
    return res""",
     ["assert sh_daily_temp_wait([73,74,75,71,69,72,76,73]) == [1,1,4,2,1,1,0,0]",
      "assert sh_daily_temp_wait([30,40,50,60]) == [1,1,1,0]",
      "assert sh_daily_temp_wait([60,50,40]) == [0,0,0]",
      "assert sh_daily_temp_wait([]) == []",
      "assert sh_daily_temp_wait([30,30,31]) == [2,1,0]"]),

    ("stack_heap", "sh_largest_histogram_rect",
     "Given non-negative bar heights of width 1, return the area of the largest rectangle in the histogram.",
     "def sh_largest_histogram_rect(heights):",
     """def sh_largest_histogram_rect(heights):
    st = []
    best = 0
    for i, h in enumerate(heights + [0]):
        while st and heights[st[-1]] > h:
            ht = heights[st.pop()]
            w = i if not st else i - st[-1] - 1
            best = max(best, ht * w)
        st.append(i)
    return best""",
     ["assert sh_largest_histogram_rect([2,1,5,6,2,3]) == 10",
      "assert sh_largest_histogram_rect([2,4]) == 4",
      "assert sh_largest_histogram_rect([]) == 0",
      "assert sh_largest_histogram_rect([5]) == 5",
      "assert sh_largest_histogram_rect([1,1,1,1]) == 4"]),

    ("stack_heap", "sh_sliding_window_max",
     "Return a list of maximum values in each contiguous window of size k sliding across nums.",
     "def sh_sliding_window_max(nums, k):",
     """from collections import deque
def sh_sliding_window_max(nums, k):
    if not nums or k <= 0 or k > len(nums):
        return []
    dq = deque()
    res = []
    for i, x in enumerate(nums):
        while dq and dq[0] <= i - k:
            dq.popleft()
        while dq and nums[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            res.append(nums[dq[0]])
    return res""",
     ["assert sh_sliding_window_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]",
      "assert sh_sliding_window_max([1], 1) == [1]",
      "assert sh_sliding_window_max([9,11], 2) == [11]",
      "assert sh_sliding_window_max([4,-2], 2) == [4]",
      "assert sh_sliding_window_max([], 3) == []"]),

    ("stack_heap", "sh_eval_rpn_tokens",
     "Evaluate Reverse Polish Notation tokens (+, -, *, / with truncation toward zero) and return the integer result.",
     "def sh_eval_rpn_tokens(tokens):",
     """def sh_eval_rpn_tokens(tokens):
    st = []
    for tok in tokens:
        if tok in ('+', '-', '*', '/'):
            b, a = st.pop(), st.pop()
            if tok == '+': st.append(a + b)
            elif tok == '-': st.append(a - b)
            elif tok == '*': st.append(a * b)
            else: st.append(int(a / b))
        else:
            st.append(int(tok))
    return st[0]""",
     ["assert sh_eval_rpn_tokens(['2','1','+','3','*']) == 9",
      "assert sh_eval_rpn_tokens(['4','13','5','/','+']) == 6",
      "assert sh_eval_rpn_tokens(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22",
      "assert sh_eval_rpn_tokens(['-3','2','/']) == -1",
      "assert sh_eval_rpn_tokens(['42']) == 42"]),

    ("stack_heap", "sh_decode_nested_string",
     "Decode strings of the form k[encoded_string] (possibly nested), e.g. '3[a2[c]]' -> 'accaccacc'.",
     "def sh_decode_nested_string(s):",
     """def sh_decode_nested_string(s):
    st = []
    cur = ''
    num = 0
    for ch in s:
        if ch.isdigit():
            num = num * 10 + int(ch)
        elif ch == '[':
            st.append((cur, num))
            cur = ''
            num = 0
        elif ch == ']':
            prev, k = st.pop()
            cur = prev + cur * k
        else:
            cur += ch
    return cur""",
     ["assert sh_decode_nested_string('3[a]2[bc]') == 'aaabcbc'",
      "assert sh_decode_nested_string('3[a2[c]]') == 'accaccacc'",
      "assert sh_decode_nested_string('2[abc]3[cd]ef') == 'abcabccdcdcdef'",
      "assert sh_decode_nested_string('10[a]') == 'aaaaaaaaaa'",
      "assert sh_decode_nested_string('xyz') == 'xyz'"]),

    ("stack_heap", "sh_asteroid_collision",
     "Asteroids move right (+) or left (-). Smaller explodes on collision; equal both explode. Return surviving asteroids in order.",
     "def sh_asteroid_collision(asteroids):",
     """def sh_asteroid_collision(asteroids):
    st = []
    for a in asteroids:
        alive = True
        while alive and a < 0 and st and st[-1] > 0:
            if st[-1] < -a:
                st.pop()
            elif st[-1] == -a:
                st.pop()
                alive = False
            else:
                alive = False
        if alive:
            st.append(a)
    return st""",
     ["assert sh_asteroid_collision([5,10,-5]) == [5,10]",
      "assert sh_asteroid_collision([8,-8]) == []",
      "assert sh_asteroid_collision([10,2,-5]) == [10]",
      "assert sh_asteroid_collision([-2,-1,1,2]) == [-2,-1,1,2]",
      "assert sh_asteroid_collision([]) == []"]),

    ("stack_heap", "sh_simplify_unix_path",
     "Simplify an absolute Unix file path resolving '.', '..', and duplicate slashes.",
     "def sh_simplify_unix_path(path):",
     """def sh_simplify_unix_path(path):
    st = []
    for part in path.split('/'):
        if part == '' or part == '.':
            continue
        if part == '..':
            if st:
                st.pop()
        else:
            st.append(part)
    return '/' + '/'.join(st)""",
     ["assert sh_simplify_unix_path('/home/') == '/home'",
      "assert sh_simplify_unix_path('/../') == '/'",
      "assert sh_simplify_unix_path('/home//foo/') == '/home/foo'",
      "assert sh_simplify_unix_path('/a/./b/../../c/') == '/c'",
      "assert sh_simplify_unix_path('/a//b////c/d//././/..') == '/a/b/c'"]),

    ("stack_heap", "sh_longest_valid_parens",
     "Return the length of the longest valid (well-formed) parentheses substring in s.",
     "def sh_longest_valid_parens(s):",
     """def sh_longest_valid_parens(s):
    st = [-1]
    best = 0
    for i, ch in enumerate(s):
        if ch == '(':
            st.append(i)
        else:
            st.pop()
            if not st:
                st.append(i)
            else:
                best = max(best, i - st[-1])
    return best""",
     ["assert sh_longest_valid_parens('(()') == 2",
      "assert sh_longest_valid_parens(')()())') == 4",
      "assert sh_longest_valid_parens('') == 0",
      "assert sh_longest_valid_parens('()(()') == 2",
      "assert sh_longest_valid_parens('()(())') == 6"]),

    ("stack_heap", "sh_min_remove_valid_parens",
     "Return the minimum number of parentheses to add to make string s valid.",
     "def sh_min_remove_valid_parens(s):",
     """def sh_min_remove_valid_parens(s):
    open_cnt = add = 0
    for ch in s:
        if ch == '(':
            open_cnt += 1
        elif ch == ')':
            if open_cnt > 0:
                open_cnt -= 1
            else:
                add += 1
    return add + open_cnt""",
     ["assert sh_min_remove_valid_parens('())') == 1",
      "assert sh_min_remove_valid_parens('(((') == 3",
      "assert sh_min_remove_valid_parens('()') == 0",
      "assert sh_min_remove_valid_parens('()))((') == 4",
      "assert sh_min_remove_valid_parens('') == 0"]),

    ("stack_heap", "sh_k_closest_origin",
     "Return the k points closest to (0, 0) by Euclidean distance, sorted by (distance^2, x, y).",
     "def sh_k_closest_origin(points, k):",
     """import heapq
def sh_k_closest_origin(points, k):
    res = heapq.nsmallest(k, points, key=lambda p: (p[0]*p[0] + p[1]*p[1], p[0], p[1]))
    return [list(p) for p in res]""",
     ["assert sh_k_closest_origin([[1,3],[-2,2]], 1) == [[-2,2]]",
      "assert sh_k_closest_origin([[3,3],[5,-1],[-2,4]], 2) == [[3,3],[-2,4]]",
      "assert sh_k_closest_origin([[0,1],[1,0]], 2) == [[0,1],[1,0]]",
      "assert sh_k_closest_origin([], 0) == []",
      "assert sh_k_closest_origin([[2,2]], 1) == [[2,2]]"]),

    ("stack_heap", "sh_top_k_frequent_nums",
     "Return the k most frequent integers in nums, breaking ties by smaller integer first.",
     "def sh_top_k_frequent_nums(nums, k):",
     """from collections import Counter
def sh_top_k_frequent_nums(nums, k):
    cnt = Counter(nums)
    return [x for x, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]""",
     ["assert sh_top_k_frequent_nums([1,1,1,2,2,3], 2) == [1,2]",
      "assert sh_top_k_frequent_nums([4,1,-1,2,-1,2,3], 2) == [-1,2]",
      "assert sh_top_k_frequent_nums([1], 1) == [1]",
      "assert sh_top_k_frequent_nums([3,1,2], 2) == [1,2]",
      "assert sh_top_k_frequent_nums([], 0) == []"]),

    ("stack_heap", "sh_merge_k_sorted_lists",
     "Merge k sorted lists of integers into a single sorted list.",
     "def sh_merge_k_sorted_lists(lists):",
     """import heapq
def sh_merge_k_sorted_lists(lists):
    return list(heapq.merge(*lists))""",
     ["assert sh_merge_k_sorted_lists([[1,4,5],[1,3,4],[2,6]]) == [1,1,2,3,4,4,5,6]",
      "assert sh_merge_k_sorted_lists([]) == []",
      "assert sh_merge_k_sorted_lists([[]]) == []",
      "assert sh_merge_k_sorted_lists([[5],[1,2],[3]]) == [1,2,3,5]",
      "assert sh_merge_k_sorted_lists([[-2,0],[-1,1]]) == [-2,-1,0,1]"]),

    ("stack_heap", "sh_last_stone_weight",
     "Repeatedly smash the two heaviest stones: if equal both vanish, else difference remains. Return last stone weight or 0.",
     "def sh_last_stone_weight(stones):",
     """import heapq
def sh_last_stone_weight(stones):
    pq = [-s for s in stones]
    heapq.heapify(pq)
    while len(pq) > 1:
        a = -heapq.heappop(pq)
        b = -heapq.heappop(pq)
        if a != b:
            heapq.heappush(pq, -(a - b))
    return -pq[0] if pq else 0""",
     ["assert sh_last_stone_weight([2,7,4,1,8,1]) == 1",
      "assert sh_last_stone_weight([1]) == 1",
      "assert sh_last_stone_weight([2,2]) == 0",
      "assert sh_last_stone_weight([]) == 0",
      "assert sh_last_stone_weight([10,4,2,10]) == 2"]),

    ("stack_heap", "sh_kth_smallest_matrix",
     "Given an n x n matrix where rows and columns are sorted ascending, return the k-th smallest element (1-indexed).",
     "def sh_kth_smallest_matrix(matrix, k):",
     """import heapq
def sh_kth_smallest_matrix(matrix, k):
    n = len(matrix)
    pq = [(matrix[r][0], r, 0) for r in range(min(n, k))]
    heapq.heapify(pq)
    val = None
    for _ in range(k):
        val, r, c = heapq.heappop(pq)
        if c + 1 < len(matrix[r]):
            heapq.heappush(pq, (matrix[r][c + 1], r, c + 1))
    return val""",
     ["assert sh_kth_smallest_matrix([[1,5,9],[10,11,13],[12,13,15]], 8) == 13",
      "assert sh_kth_smallest_matrix([[-5]], 1) == -5",
      "assert sh_kth_smallest_matrix([[1,2],[1,3]], 2) == 1",
      "assert sh_kth_smallest_matrix([[1,2],[1,3]], 3) == 2",
      "assert sh_kth_smallest_matrix([[1,4],[2,5]], 4) == 5"]),

    ("stack_heap", "sh_reorganize_no_adj_same",
     "Rearrange string s so no two adjacent characters are identical. Return '' if impossible, otherwise the lexicographically smallest valid arrangement is not required—just return any valid string (checker verifies anagram & no adjacent equals).",
     "def sh_reorganize_no_adj_same(s):",
     """import heapq
from collections import Counter
def sh_reorganize_no_adj_same(s):
    if not s:
        return ''
    cnt = Counter(s)
    pq = [(-v, k) for k, v in cnt.items()]
    heapq.heapify(pq)
    res = []
    prev_v, prev_k = 0, ''
    while pq:
        v, k = heapq.heappop(pq)
        res.append(k)
        if prev_v < 0:
            heapq.heappush(pq, (prev_v, prev_k))
        prev_v, prev_k = v + 1, k
    out = ''.join(res)
    return out if len(out) == len(s) else ''""",
     ["assert sh_reorganize_no_adj_same('aab') == 'aba'",
      "assert sh_reorganize_no_adj_same('aaab') == ''",
      "assert sh_reorganize_no_adj_same('') == ''",
      "assert sh_reorganize_no_adj_same('a') == 'a'",
      "assert sh_reorganize_no_adj_same('aaabb') == 'ababa'"]),

    ("stack_heap", "sh_stock_span_list",
     "For each daily stock price, return the count of consecutive days up to and including today with price <= today's price.",
     "def sh_stock_span_list(prices):",
     """def sh_stock_span_list(prices):
    st = []
    res = []
    for p in prices:
        span = 1
        while st and st[-1][0] <= p:
            span += st.pop()[1]
        st.append((p, span))
        res.append(span)
    return res""",
     ["assert sh_stock_span_list([100,80,60,70,60,75,85]) == [1,1,1,2,1,4,6]",
      "assert sh_stock_span_list([10,20,30]) == [1,2,3]",
      "assert sh_stock_span_list([30,20,10]) == [1,1,1]",
      "assert sh_stock_span_list([5,5,5]) == [1,2,3]",
      "assert sh_stock_span_list([]) == []"]),

    ("stack_heap", "sh_running_medians",
     "Given a stream of numbers, return a list of running medians after each element (as float).",
     "def sh_running_medians(nums):",
     """import heapq
def sh_running_medians(nums):
    lo = []
    hi = []
    res = []
    for x in nums:
        heapq.heappush(lo, -x)
        heapq.heappush(hi, -heapq.heappop(lo))
        if len(hi) > len(lo):
            heapq.heappush(lo, -heapq.heappop(hi))
        if len(lo) > len(hi):
            res.append(float(-lo[0]))
        else:
            res.append((-lo[0] + hi[0]) / 2.0)
    return res""",
     ["assert sh_running_medians([1,2,3]) == [1.0, 1.5, 2.0]",
      "assert sh_running_medians([5,15,1,3]) == [5.0, 10.0, 5.0, 4.0]",
      "assert sh_running_medians([]) == []",
      "assert sh_running_medians([7]) == [7.0]",
      "assert sh_running_medians([2,2,2]) == [2.0, 2.0, 2.0]"]),

    ("stack_heap", "sh_prev_smaller_indices",
     "For each index i in nums, return the nearest index j < i with nums[j] < nums[i], or -1 if none exists.",
     "def sh_prev_smaller_indices(nums):",
     """def sh_prev_smaller_indices(nums):
    st = []
    res = []
    for i, x in enumerate(nums):
        while st and nums[st[-1]] >= x:
            st.pop()
        res.append(st[-1] if st else -1)
        st.append(i)
    return res""",
     ["assert sh_prev_smaller_indices([4,5,2,10,8]) == [-1,0,-1,2,2]",
      "assert sh_prev_smaller_indices([1,2,3,4]) == [-1,0,1,2]",
      "assert sh_prev_smaller_indices([4,3,2,1]) == [-1,-1,-1,-1]",
      "assert sh_prev_smaller_indices([2,2,2]) == [-1,-1,-1]",
      "assert sh_prev_smaller_indices([]) == []"]),

    ("stack_heap", "sh_is_valid_pop_seq",
     "Given distinct integer sequences pushed and popped, return True if popped could result from a sequence of push/pop operations on an initially empty stack.",
     "def sh_is_valid_pop_seq(pushed, popped):",
     """def sh_is_valid_pop_seq(pushed, popped):
    st = []
    j = 0
    for x in pushed:
        st.append(x)
        while st and j < len(popped) and st[-1] == popped[j]:
            st.pop()
            j += 1
    return j == len(popped)""",
     ["assert sh_is_valid_pop_seq([1,2,3,4,5], [4,5,3,2,1]) == True",
      "assert sh_is_valid_pop_seq([1,2,3,4,5], [4,3,5,1,2]) == False",
      "assert sh_is_valid_pop_seq([], []) == True",
      "assert sh_is_valid_pop_seq([1,2,3], [1,2,3]) == True",
      "assert sh_is_valid_pop_seq([1,0], [1,0]) == True"]),
]
