from pathlib import Path
script=Path('format_audit.py').read_text(encoding='utf-8-sig')
script=script.replace("details-reviewed.csv","details-unified.csv").replace("Path(m+'.jsonl')","Path(m+'-unified.jsonl')").replace("format-audit.csv","format-audit-unified.csv")
exec(compile(script,'format_audit_unified','exec'))
