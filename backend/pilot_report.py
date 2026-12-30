"""Summarize one anonymous aggregate row per consenting participant. No account access."""
import csv
from pathlib import Path
import random
from statistics import mean
import sys
import json

FIELDS="code,completed,personal,baseline,tie,no_pair".split(",")

def report(rows):
    if not rows:raise ValueError("No participants recorded")
    codes=set()
    points=[]
    totals=[0]*4
    complete=zero=0
    for row in rows:
        if set(row)!=set(FIELDS):raise ValueError("Unexpected columns")
        code=row["code"].strip()
        if not code or code in codes:raise ValueError("Missing or duplicate participant")
        codes.add(code)
        done=int(row["completed"])
        counts=[int(row[k]) for k in FIELDS[2:]]
        p,b,t,missing=counts
        n=p+b+t
        if done not in (0,1) or min(counts)<0 or n>10:raise ValueError("Invalid counts")
        complete+=done
        totals=[a+b for a,b in zip(totals,counts)]
        if n:points.append((p+.5*t)/n)
        else:zero+=1
    result=dict(consented_rows=len(rows),completed=complete,with_choices=len(points),
                zero_choices=zero,personal=totals[0],baseline=totals[1],ties=totals[2],
                no_pair_attempts=totals[3],equal_person_score=mean(points) if points else None,
                interval95=None)
    if len(points)>=2:
        rng=random.Random(41)
        estimates=sorted(mean(rng.choices(points,k=len(points))) for _ in range(5000))
        result["interval95"]=[estimates[124],estimates[4874]]
    return result

if __name__=="__main__":
    with Path(sys.argv[1]).open(encoding="utf-8-sig",newline="") as source:
        print(json.dumps(report(list(csv.DictReader(source))),indent=2))

