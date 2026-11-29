"""Record all launcher and audit bytes before the first smoke."""
from common import REFERENCE_SUMMARY, RUN, file_id, need, write_json

paths = [p for p in RUN.iterdir() if p.is_file() and p.suffix in (".py", ".sh")]
paths += [RUN / "data-summary.json", REFERENCE_SUMMARY.with_name("metrics.jsonl")]
need(len(paths) >= 13, "incomplete launcher and CPU audit files")
write_json(RUN / "runner.json", {str(p): file_id(p) for p in sorted(paths)}, replace=True)
