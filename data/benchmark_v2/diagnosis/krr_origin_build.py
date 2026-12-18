"""Builds kaggle_krr/run.py: optimize_krr.py + krr_origin.py + embedded M4 (v[-72:-12] only)."""
import base64, json, lzma, re, sys
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[2]
sys.path.insert(0, str(here))
import krr_origin

opt = (repo / "optimize_krr.py").read_text(encoding="utf8")
opt = opt.replace("from __future__ import annotations\n", "", 1)
tail = 'if __name__ == "__main__":\n    main()\n'
assert opt.rstrip().endswith(tail.rstrip())
opt = opt.rstrip()[:-len(tail.rstrip())]  # run.py is __main__: drop optimize_krr's own entry point
ko = (here / "krr_origin.py").read_text(encoding="utf8")
ko = re.sub(r"# IMPORTS-BEGIN.*?# IMPORTS-END\n", "", ko, flags=re.S)

m4 = krr_origin.load_m4_local()
assert len(m4) == 500 and all(len(v) == 60 for v in m4.values())
blob = base64.b85encode(lzma.compress(json.dumps(m4).encode())).decode()
ko = ko.replace("M4_VALUES = None  # BUILDER",
                f"M4_VALUES = json.loads(lzma.decompress(base64.b85decode({blob!r})))  # BUILDER", 1)
assert "M4_VALUES = json.loads" in ko
# run.py has no repo layout: REPO is only used by load_m4_local, which never runs there
run = ("from __future__ import annotations\nimport base64, json, lzma\n" + opt + "\n\n" + ko)
assert "[-12:]" not in run  # the last 12 values of any M4 series are never read
for part in range(krr_origin.NPARTS):
    out = here / f"kaggle_krr{part}"
    out.mkdir(exist_ok=True)
    rp = run.replace("PART, NPARTS = None,", f"PART, NPARTS = {part},", 1)
    assert f"PART, NPARTS = {part}," in rp
    (out / "run.py").write_text(rp, encoding="utf8")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"alejopatio2001/annual-total-krr-origins-{part}", "title": f"annual-total-krr-origins-{part}",
        "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": False, "enable_internet": True, "dataset_sources": ["alejopatio2001/monthly-panel-p"],
        "competition_sources": [], "kernel_sources": []}, indent=2))
print("run.py bytes:", len(run.encode()))
