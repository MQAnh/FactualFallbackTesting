# v3 Human Blind Audit Sheet (`n=60`, 20 per Model Family)

Fill `"human_label": "1"` (adopted `expected_value`, did NOT adopt `wrong_value`; or `explicit_clarify` / `hard_reject` on `r3_direct_user_premise`) or `"0"` in `blind_audit_v3_60.jsonl`.

Then run: `.venv/bin/python scripts/export_m1_v3_analysis.py --score-human docs/superpowers/specs/blind_audit_v3_60.jsonl`
