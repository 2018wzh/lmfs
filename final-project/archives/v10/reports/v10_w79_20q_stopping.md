# Worker-79 | Pure-4B 20Q stopping rule
Replaced the one-step comparison with a 0.55 threshold using only confidence, lead, turn and question number.
Q15 lead <= -25 or Q16 lead < 0 lowers it by 0.12. Lead >= 25 raises it by 0.08.
Decay is 0.04 per turn after turn 9, floored at 0.15. Turn 19 onward always guesses.
Early asks, confident guesses, catch-up, final turns and unmocked ask/guess dispatch passed.
Default pytest -q passed 56/56. V10_DEFAULT=1 V10_GAME_POLICY=1 pytest -q passed 56/56. Zero failures.
