# Worker 75 · V10 Track 3A · LMFS match decision audit
**Choose P2 for the next Dev trial.** Its worst test regret was 1.20 percentage points among four policies. O7 still beat it in 729/1,000 matches. No immunity or global optimum follows from this finite game.
## Judge contract and scope
Local final-project-arena/practice/pk.py lines 32–59, 72–75, 200–344, 354–391, 538–548 and docs/04 §§06–08, docs/06 govern. README line 38 identifies practice parity.
Fixed pairs in order ARC, Picture, Poem, Riddle, Math, Code, Cast, Object. Values 10/10/10/10/10/15/15/25 per card, total 210. All cards start with preview and buzz.
Default preview 5 s, immediate received ACK, missing ACK or skew >250 ms stops opening pending resync. First valid buzz accepted within 20 s wins. Silence costs both 5. Delivery order randomized.
Fresh answer clock 10 s (Code 30). Regular wrong/timeout costs 5, then one rebound with same scoring. Double miss costs each 5. Successful rebound swings margin by 15 or 20 against first player.
Help once/team/card on own turn adds 10 s, first two per team free then −5 each. Picture/Poem/Math/Cast hints inherited on miss without time or charge, blocking further help except Cast. Others buy time only.
Math with hint requires A–D. Cast starts with one random public tile, pick one unseen tile per team before answering, help reveals another random tile. Wait for each new snapshot.
Object alternates for 20 shared turns. Correct +25 ends. Ask, inappropriate, wrong guess and timeout each cost zero and transfer control. Unresolved at turn 20 costs both 5 once.
Run python -B check_rules.py and python -B arena_sim.py from tools/v10_game_audit. Direct judge fixtures passed for points, skew, silence, paid help/inheritance, double miss and both turn-20 outcomes.
Simulator models scoring on valid synchronized matches. It integrates Cast picks into accuracy, assumes timely Object actions, omits disconnects, invalid submissions and human verdict noise. No actual agent or model ran.
## Inputs and reproducibility
reports/v9_w68_clean_compliant.md gives two-seed Dev correct means per 56 of 14/45/52/30/30/49.5/32 in regular order (B). Object 2/56 is a weak initial proxy only. Aggregate P95 6.013 s.
reports/v9_w69_error_postmortem.md covers W66, including 116 repeated misses. Its miss medians motivate latency proxies 3.98/1.24/1.86/.45/5.36/4.15/.27 s, lognormal σ=.37, independent preview/answer draws, .15 s reserve.
No local W68 per-candidate traces found. Synthetic easy/hard ±min(.20,B,1−B), each team copies shared difficulty with probability .65 else fair coin. Blue sees conditional p if ready else B. Red sees its own p immediately.
Simulated readiness % 72.1/100/99.5/100/36.6/66/100. Within-subject expected AUC .743/.821/.767/.701/.620/.748/.705 before help/timeouts. Calibration holds by construction in expectation. Neither metric is measured 4B performance.
Red strong means R=.46/.85/.95/.68/.72/.92/.70. O1 every card 2 ms, O2 R cutoff .68 at 18 ms, O3 R .82 at 30 ms, O4 B .53 at 12 ms with help DP, O5/O6 B .54 at 10 ms.
Add independent uniform 0–5 ms plus 1 ms for seat B. Blue base 2 ms. Rebound increments O1–6 .04/.06/.08/.05/.05/.05, Blue .05, extra .04 Cast. Clip probabilities. No measured network distribution.
O7 knows policy code, searches R + .08 rebound + DP over cutoffs 0/.35/.55/.75/.92 × 1/40 ms × three Object modes, plus nine 1 ms variants lowering .35/.55/.75 by .25 after two mutual passes.
Each cell uses 500 independent scenarios replayed with seats reversed, shared random draws across policies. Seed 751 selects O7 separately per policy, seed 7501 tests. Each seed runs 4 × 45 × 1,000 full matches including all 39 counters.
## Independent test · 7,000 matches per Blue policy
Cells give outright win % / draw % / mean Blue minus Red points. Loss % is the remainder. O7 uses the selected counter for each column.
|Red|P0 instant|P1 static|P2 adaptive|P3 mixed|
|---|---:|---:|---:|---:|
|O1 instant|51.0/3.4/+3.720|48.6/3.6/+1.100|72.0/2.7/+34.580|39.2/5.0/−12.315|
|O2 conservative|84.4/2.8/+57.340|87.4/2.0/+59.250|97.6/1.2/+93.110|97.6/1.0/+87.520|
|O3 trap|83.4/3.0/+56.340|89.4/1.8/+62.990|97.4/1.4/+92.770|97.4/1.2/+87.260|
|O4 help|90.4/0.8/+68.910|90.0/2.4/+65.570|98.4/0.6/+97.790|98.0/0.9/+90.330|
|O5 fast guess|81.4/3.8/+40.230|78.4/3.8/+35.780|93.6/0.6/+71.040|91.4/1.8/+60.135|
|O6 information|98.6/0.2/+109.530|98.4/0.2/+105.080|99.4/0/+116.240|98.9/0/+104.785|
|O7 response|11.6/2.3/−67.205|8.8/2.1/−70.950|24.3/2.8/−38.480|5.1/1.0/−81.200|
## Minimax regret and exploitation
Utility u = win + ½ draw (audit convention). Solve min over policy weights x on simplex of max over 45 common columns j [max_i uᵢⱼ − Σᵢ xᵢuᵢⱼ]. Assumes hidden match draw. An observer of the realized policy can respond separately.
Train LP gives 96.0526% P2 + 3.9474% P3, regret 1.4408 pp train and 1.4921 pp frozen test. Pure test regrets P0–3 30.90/24.00/1.20/37.80 pp. Retrospective test LP 96.9231% P2 + 3.0769% P3 yields 1.1631 pp.
O7 picked 1 ms fast guessing with cutoff 0 vs P0/P2, .35 vs P1/P3. Cross-tested u (%) respectively 12.75/9.45/25.70/5.40 and 12.60/9.85/26.35/5.60. P2 selected-counter u ≈25.7 ±2.69 pp (95% normal CI by paired scenario).
P2 outright wins vs cutoff 0 by seat A/B 40.2/8.4%. P3 removing only jitter lifts u from 5.4 to 26.1% there. First receipt dominates these simulations. Small LP gains are below sampling resolution.
P2 selected-counter u with separation .05, half help lift, half Object base, or 1.4× latency separately was 26.40/25.15/25.80/27.00%. Large wins vs slower rivals depend on the synthetic speed and confidence assumptions.
## Implementation contract for runtime_v10/harness/v10_game_policy.py (specification only)
connect_agent.py:67 delegates to pk_server.py. Replace buzz-phase start_preview/buzz_until_deadline and delayed Cast paths (359–380). hybrid_decision.py:161 joint models margin, while its delay inference needs censored observations.
On fresh preview ACK immediately, then update prior-card stats and precompute the decision. Stop and confirm backend work ends before preview expiry. On buzz only dispatch cached action if current. Use snapshot remaining, reject stale revisions.
Only own active answer permits further inference. Cancel on rev/phase change, enforce server-side deadline and no queued work. During opponent turns retain raw snapshots only. Replace same-card events, reset match stats on new match. No runtime compliance test performed.
P0 always, P1 buzz if p≥.40/.62/.70/.55/.52/.67/.58. Both spend free help on eligible hint subjects when p<.85. All policies immediately contest Object except P3 jitter.
P2 uniform prior O1–3. Per subject use buzz propensities aᵢ from arena_sim.rates and quick probabilities f=(.98,.02,.01). Multiply by aᵢfᵢ for Red first within 12 ms, aᵢ(1−fᵢ) if later, 1−aᵢ for silence. Ignore Blue-first races, normalize.
Use local buzz-open to observed first answer-phase arrival as noisy proxy. Q1–4 P2 top-class recall % O1 81.9/97/98.2/99.1, O2 0/0/0/0, O3 62.6/87.4/87.4/87.4. O2 and O3 both labeled O3 87.4% and unknown 12.6% by Q4. Preserve uncertainty.
Let a=posterior mean propensity, q=[4(w₁B+(1−w₁)R)+Red hits]/[4+Red attempts], w₁=O1 posterior. With lead L set U(x)=Φ((L+x)/(.9√Σfuture v²)), D(x)=U(x)−U(0). This approximates future score noise.
Exact conditional comparison with fixed rebound probabilities r (Red), b (Blue), no help costs and same continuation U gives M=rD(−5−v), W=a[qD(−v)+(1−q)bD(v+5)]. Buzz if pD(v)+(1−p)M>W, hence p*=(W−M)/(D(v)−M) for positive denominator.
Here a,q must describe races Blue could win, since earlier Red arrivals cancel. Margin utility and certain mutual pass on yielding give p*=r(v+5)/(v+r(v+5)), .545 for v=10,r=.8. Different continuation or help costs require revaluing branches.
P2 plugs r=clip(q+.06), b=clip(p+.05) directly into comparison, so threshold is implicit. P3 buzz probability clip(.5+edge/.04), edge=left−W, with 0–6 ms uniform jitter. Pre-draw in preview. Prefer P2.
Help on own turn after pick if required. Let d(p)=min(1−p,4p(1−p)G), G=.08/.19/.08/.07/.32/.06/.23. Public leak e=.55d(R) on hint subjects else zero. First gain g=d(p)[v+(v+5)R]−(1−p−d(p))(v+5)e, rebound g=d(p)(v+5).
Paid iff g>5. On .01 grid only first Math .33–.74 and Cast .34–.73 qualify. Free iff g>c, c=F(next,k)−F(next,k−1) with k free remaining. F(i,k)=F(next,k)+E[max(0,min(5,g)−c)], zero terminal or k=0.
reserve() integrates .60 first/.25 rebound/.15 absent and equiprobable difficulty. At Q1 c=4.545 for two left, 4.913 for one. P2 used 1.966 helps vs O1, 15.5% paid at least once. DP optimal only for this opportunity and margin proxy.
Object uses only current 4B top-name confidence p from adjudicated history and score/turn. Generate a balanced yes/no question or one name, no stored candidates. U as above with σ=22 on Q15, exact win plus half tie on Q16.
Set A=D(25), Bₗ=−D(−25), h=min(1,p·2^(1/2.3)), z(x)=.025 below .19 else x, C(x)=(1−z(x))xA−z(x)Bₗ. Guess if pA+(1−p)C(p)≥C(h) or t≥19. This is a one-reply approximation.
Simulation p=clip(.036 × private Uniform(.55,1.45) × 2^(public info/2.3)). Valid ask adds 1 (O6 1.3), inappropriate 5% adds zero, failed guess adds .08. P0/P1 guess at .25, Red base .24, O5 from shared turn 2, O6 .73, all guess by 19.
