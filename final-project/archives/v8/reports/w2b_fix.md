# W2B · V8 harness fixes and MB 6101 aggregate audit

- RIDDLE_V2 discarded normalized first lines on a length mismatch. Keep them unless excluded. Alternate validation remains strict.
- PIC_V2 rejected fast candidates before recording them. Preserve fast answers despite length hints, retaining initial and exclusion checks.
- CAST_STITCH_ORIG ran on all 9 disagreements. All completed 3 extra orders. 47 protected, 7 unconfirmed, 2 confirmed, 0 switched.
- Unconfirmed combines failed 3/3 unanimity and shortlist rejection. Neither can reach the six-order mean. No joint rejection was logged. Kept this live policy.
- MATH_V2 had 12 top distinct-AST ties and 2 zero-cluster cases. 7 and 1 respectively had closed native output. Numeric eligibility was not inspected per item.
- Old V2 returned after failed backcheck. Zero native deadlock adoptions. Now accept closed valid numeric results on ties or no clusters at 0.80, preserving verified consensus and exclusions.
- The 8 rational_certificate events belong to V71_EXACT. V8 fraction recovery was enabled but uncounted. Added math_branch.exact_fraction for future audits.
- ARC_DSL_V2 ran before fallback on 56 rule searches and supplied 7 hits. The fallback engine was logged 49 times.
- python -B tests/run_w2.py passed 232/232, including five new regression cases. No model rerun or score claim.
- w2b_runtime.tar.gz SHA-256 e5cbb549938164c977f714d016f5032b3b116004241190f9bbfe9b234b4d8d25
- target5090 and L40-via-wzh110 both passed archive checksum, 45/45 extracted byte comparisons and executable start.sh. Remote UID/GID differ from archive.
