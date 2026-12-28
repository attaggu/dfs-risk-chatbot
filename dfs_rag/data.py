"""위험요소 프로파일 CSV를 정제하고, 같은 위험을 하나의 문서로 묶는다."""
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "risk_profile.csv"
EMPTY = {"", "없음", "(해당없음)", "해당없음", "-", "nan"}
KEYS = ["공종", "객체", "작업", "물적피해", "인적피해", "원인"]


def clean(value) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    return "" if text in EMPTY else text


def level(value) -> float:
    """'H(4)' -> 4.0. 형식이 다르면 NaN."""
    m = re.search(r"\((\d+)\)", str(value))
    return float(m.group(1)) if m else float("nan")


def top_values(values, n: int) -> list:
    return [v for v, _ in Counter(v for v in values if v).most_common(n)]


def median(values) -> float:
    valid = [v for v in values if v == v]  # NaN 제외
    return statistics.median(valid) if valid else float("nan")


def load_documents(path: Path = RAW) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="cp949", dtype=str, keep_default_na=False)
    raw = raw[raw["시설물분류(대)"] == "토목"]
    df = pd.DataFrame({
        "시설물": raw["시설물분류(중)"].map(clean),
        "공종": raw["공종분류(중)"].map(clean),
        "객체": raw["위험발생객체분류(중)"].map(clean),
        "작업": raw["작업프로세스명"].map(clean),
        "물적피해": raw["물적피해"].map(clean),
        # '떨어짐(5미터 이상 ~ 10미터 미만)' 같은 세부 구분은 합친다
        "인적피해": raw["인적피해"].map(lambda v: clean(re.sub(r"\(.*", "", v))),
        "원인": raw["사고원인"].map(clean),
        "가능성": raw["사고가능성"].map(level),
        "심각성": raw["사고심각성"].map(level),
        "설계대책": raw["설계단계"].map(clean),
        "시공대책": raw["시공단계"].map(clean),
    })
    df = df[(df["원인"] != "") & ((df["물적피해"] != "") | (df["인적피해"] != ""))]

    groups = defaultdict(list)
    for r in df.to_dict("records"):
        groups[tuple(r[k] for k in KEYS)].append(r)
    rows = []
    for key, g in sorted(groups.items()):
        rows.append({
            **dict(zip(KEYS, key)),
            "건수": len(g),
            **{c: top_values((r[c] for r in g), 3) for c in ("시설물", "설계대책", "시공대책")},
            **{c: median(r[c] for r in g) for c in ("가능성", "심각성")},
        })
    docs = pd.DataFrame(rows)
    docs.insert(0, "id", [f"R{i:05d}" for i in range(len(docs))])
    docs["위험도"] = docs["가능성"] * docs["심각성"]
    docs["text"] = [
        f"{r.공종} {r.객체} {r.작업}: {r.원인} → {' '.join(x for x in (r.물적피해, r.인적피해) if x)}"
        for r in docs.itertuples()
    ]
    return docs
