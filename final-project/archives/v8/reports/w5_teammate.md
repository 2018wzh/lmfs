# W5 · V8 teammate intake
|Package|Kind|Raw|Admitted|Rejected|Leak hits|Groups|Images / SVG|
|---|---|---:|---:|---:|---:|---:|---:|
|B01|16 ARC, 12 math, 2 cast|30|30|0|0|24|14 / 0|
|B02|cast|447|447|0|0|280|447 / 0|
|B03|ARC|200|197|3|3|50|0 / 0|
|B04|math|400|400|0|0|25|0 / 400|
|B05|code|100|100|0|0|100|0 / 0|
|B06|riddle|100|100|0|0|88|0 / 0|
|B07|picture|300|300|0|0|180|0 / 300|
|Total|source items|1577|1574|3|3|—|461 / 700|

Leak hits count affected items. Two bank52 matches and one additional ARC grid match were quarantined. Admitted bank52_leakage_hits = 0.
Pinned bank52 and v3 prompt/image indexes checked. ARC examples, test and private cases, math result and code tests replayed in isolated 2 s processes.
All images decoded. Inline SVGs rendered with full character coverage. Picture and riddle answers have no independent semantic verification.
5090 root `target5090:/data/lmfs2026/wzhgjz/final_project/v8_work/`
Use `teammate_admitted/` as image root. Shards in rows per file
- `cast.jsonl` 1347 (449 portraits × 3 menus, two visible tiles, #142236 mask, 149–150 per letter)
- `math.jsonl` 824 (MATH/CALC), `picture.jsonl` 300, `arc.jsonl` 426 (GRID/PROGRAM)
- `code.jsonl` 100, `riddle.jsonl` 100, `poem.jsonl` 0 (none supplied)
- Optional `arc_direct.jsonl` 213 uses [ARC] outside the trainer prefix registry. Exclude from default glob.
Keep group_id intact across splits. Portrait training rights unverified.
Audit files under 5090 root include `teammate_inventory.json` (READMEs, groups, scripts, ZIP hashes), `teammate_staged/B01..B07/` and `teammate_rejected.jsonl`.
Text shards (arc, code, riddle, poem) copied through
`D:/Workspace/lmfs/lmfs-champ/v8/data/teammate_admitted/`
to `L40-via-wzh110:/sata/public/zhw/lmfs-v8/teammate_admitted/`.
Archive SHA-256 matched on all three hosts. Local and L40 individual file hashes matched (626 rows).
