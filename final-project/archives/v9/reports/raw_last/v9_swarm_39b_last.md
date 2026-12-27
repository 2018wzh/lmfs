**Worker-39B · V9 Aggregate Failure Diagnosis**  
W36 RC1 6101 · Dev 28 · 111.07/160 · **27.14 points remaining**

### 1. Failure taxonomy

| Subject | Fast → Final | Aggregate diagnosis |
|---|---:|---|
| Cast | 32→32 | 24 misses. GT rank 2/3/≥4 = **9/5/10**. |
| Riddle | 28→30 | 26 `NEEDS_REVIEW`, including 20 identical candidate sets and 6 distinct alternatives. |
| Picture | 42→46 | 10 `NEEDS_REVIEW`, comprising 5 idioms, 1 four-character phrase, 2 people, 2 proverb completions. |
| Poem | 46→52 | 4 wrong, comprising **3 reverse and 1 forward** completions. |

- **Cast:** All misses had two visible tiles. 19 unanimous wrong predictions were protected, 5 disagreements underwent stitch averaging without recovery.
- Only 2/24 misses had GT winning any original order. Margin <0.05 covers 10 misses and 2 correct predictions, but only 2 runner-up GT misses.
- **Riddle:** Verification retained 25/26 failed fast answers. No exact reference candidate appeared in the failed candidate pools. Literal versus pun causality remains unverified.
- **Picture:** Seven unchanged agreements, one retained conflict, two unsuccessful replacements. One person prediction contained both expected characters but exceeded the requested length.
- **Poem:** All three reverse failures lacked aligned anchor/title candidates.

### 2. Lever A — Zero-training upgrades

- **Cast first:** Challenge protected predictions using independent tile zoom and bidirectional top-two forced comparison. Require corroboration before replacement. Runner-up oracle ceiling **+4.82 pts**.
- **Riddle:** Generate independent literal-inversion, homophone and character-decomposition hypotheses with ≤15 reasoning tokens, then return answer only.
- **Picture:** Enforce requested answer length and verify visual clues against competing candidates.
- **Poem:** Prioritize reverse title-conditioned reconstruction with suffix alignment.

### 3. Lever B — Targeted distillation before noon

- Prioritize synthetic Cast contrastive pairs with randomized positions, two-tile masking and confusing negatives. A short adapter experiment is plausible with existing data.
- Secondary priority is compact synthetic Riddle decomposition using independent teacher-generated examples. W31 Riddle remained 30/56, so further generic answer-only training has weak evidence.
- Defer Picture v4 and Poem LoRA. Preserve RC1 and require matched-seed Dev improvement before promotion.

**Evidence limits:** W36 traces inspected directly. L40 rejected both SSH connections, so W26/W31 comparisons used local reports. No GPU jobs or file modifications occurred. The requested Markdown file remains unwritten pending clarification of the conflicting no-write instruction.