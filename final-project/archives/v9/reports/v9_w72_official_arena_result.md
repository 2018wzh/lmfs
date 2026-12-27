# W72 Official Arena — blocked before kickoff

Team A **V9 Clean 4B** vs Team B **DeepSeek Flash 基线**  
**No official score.** No match ID, questions, judgments, or export were produced.

- Used ecnu-n100 directly with one fresh seat and a new agent code.
- Baseline reported busy on checks spanning over 60 seconds. One SSH status check timed out at 30 seconds. Subsequent checks still showed busy.
- POST /pk/connect returned HTTP 409 “智能体已被其他对局占用”. The Arena offered no second built-in baseline.
- Q1–Q16 have no buzz, receipt, points, or running score data.
- Peak observed gjzwzh GPU 0 usage was 16,126 MiB. The last sample was also 16,126 MiB.
- Replaced agent PID 1776200 with 1795874. Kept vLLM PID 1774461 and engine PID 1775082 warm pending the match. Post-match cleanup was not triggered.
