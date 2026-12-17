"""ЛР15–16, вариант 7: помощники протокола без тяжёлых ML-зависимостей."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import statistics
import tempfile
from pathlib import Path
from datetime import datetime, timezone

SEEDS = tuple(range(101, 107))
LABELS = tuple(f"{arm}{i}" for arm in "AB" for i in range(1, 7))
ARCHIVE_SHA = "6c67b1df3017b82727a071038dd6f01a09920eb3ce8c4bf1b422d34715b64523"
CRITERIA = ("K1", "K2", "K3")
THREADS, INTEROP = 3, 1

def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def digest(data):
    return hashlib.sha256(data).hexdigest()

def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write(path, value):
    """Атомарная запись JSON (исключает NaN и усечённые файлы)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)

def verify_six(aa, bb, check_object):
    if not isinstance(aa, list) or len(aa) != 6:
        raise ValueError("A: требуется JSON-массив из 6 объектов")
    for i, obj in enumerate(aa, 1):
        issues = check_object(obj)
        if issues:
            raise ValueError(f"A{i}: {', '.join(issues)}")
        if not {"teal", "orange"} <= set(obj["palette"]) or not {"text", "people"} <= set(obj["avoid"]):
            raise ValueError(f"A{i}: потеряна палитра или запрет брифа; проверьте ответ и зафиксируйте исправление в журнале")
    if not isinstance(bb, list) or len(bb) != 6 or not all(isinstance(x,str) and x.strip() for x in bb):
        raise ValueError("B: требуется 6 собственных непустых промптов студента")
    if len({p.strip().casefold() for p in bb}) != 6:
        raise ValueError("B: промпты должны соответствовать шести разным темам")

def accept(score):
    k1, k2, k3 = score
    return 5*k1+2*k2+3*k3 >= 40 and k1>=4 and k3>=4

def load_scores(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ["id", *CRITERIA]:
            raise ValueError("CSV: требуется заголовок id,K1,K2,K3")
        scores = {}
        for row in rows:
            if None in row:
                raise ValueError("CSV: лишние столбцы")
            i = int(row["id"])
            vals = tuple(int(row[k]) for k in CRITERIA)
            if i in scores or not 1<=i<=12 or any(not 1<=v<=5 for v in vals):
                raise ValueError("CSV: проверьте ID 1–12 без повторов и оценки 1–5")
            scores[i] = vals
        if set(scores) != set(range(1,13)):
            raise ValueError("CSV: нужны 12 заполненных строк")
        return scores

def agreement(r1, r2):
    a = [accept(r1[i]) for i in range(1,13)]
    b = [accept(r2[i]) for i in range(1,13)]
    nn = len(a)
    agree = sum(x == y for x,y in zip(a,b))
    expected_num = sum(a)*sum(b)+(nn-sum(a))*(nn-sum(b))
    den = nn*nn - expected_num
    kappa = (agree*nn - expected_num)/den if den else None
    cross = {f"r1_{int(x)}_r2_{int(y)}":sum(u==x and v==y for u,v in zip(a,b)) for x in (False,True) for y in (False,True)}
    return {"n":nn, "contingency":cross, "observed_agreement":agree/nn, "expected_agreement":expected_num/(nn*nn),
            "kappa":kappa, "valid":kappa is not None and kappa>=0.4}

def classify_delta(delta, threshold):
    return "A" if delta>threshold else "B" if delta< -threshold else "no_practical_difference"

def score_by_series(key, r1, r2, repeat_ok, rights_ok):
    if set(key)!=set(map(str,range(1,13))) or set(key.values())!=set(LABELS):
        raise ValueError("Некорректный закрытый ключ")
    stats = {}
    for arm in "AB":
        idx = [int(i) for i,lab in key.items() if lab.startswith(arm)]
        count = sum(accept(r1[i]) and accept(r2[i]) for i in idx)
        stats[arm] = {"accepted_by_both":count,"mean_K1":statistics.mean((r1[i][0]+r2[i][0])/2 for i in idx),
                      "release": bool(count>=5 and repeat_ok and rights_ok)}
    total_k1=lambda arm:sum(r1[int(i)][0]+r2[int(i)][0] for i,l in key.items() if l.startswith(arm))
    delta = (total_k1("A")-total_k1("B"))/12
    released=[k for k in "AB" if stats[k]["release"]]
    if len(released)==2:
        rank=lambda k:(stats[k]["accepted_by_both"],total_k1(k))
        selected=None if rank("A")==rank("B") else max(released,key=rank)
    else: selected=released[0] if released else None
    return {"series":stats,"delta_K1_A_minus_B":delta,
            "K1_practical_winner":"A" if delta>=0.5 else "B" if delta<=-0.5 else "no_practical_difference",
            "series_if_only_one_needed":selected,"both_eligible_tied":len(released)==2 and selected is None}
