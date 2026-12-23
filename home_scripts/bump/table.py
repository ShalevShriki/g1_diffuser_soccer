import json,os,numpy as np
O=os.path.expanduser("~/g1_diffusion/bump/out/"); rng=np.random.default_rng(0)
def L(t): 
    p=O+t+".json"; D=dict(at_goal=False,good=False,fell=False,lost=False,bumps=0,plans=[],kicks=[],seconds=0.0,why=""); return {r["seed"]:{**D,**r} for r in json.load(open(p))["rows"]} if os.path.exists(p) else {}
A={k:{**L(k+"_s87"),**L(k+"_s88")} for k in ("base","near","goal","goalfix","roll")}; A.update({k:L(k) for k in ("long6","long6c","long10c")})
ci=lambda d:(lambda b:f"{100*d.mean():+.1f} [{100*b[0]:+.1f},{100*b[1]:+.1f}]")(np.percentile(d[rng.integers(0,len(d),(20000,len(d)))].mean(1),[2.5,97.5]))
for k,R in A.items():
    if not R: continue
    v=list(R.values()); n=len(v); print(f"{k:8s} n {n} at goal (no fall) {sum(r['at_goal'] for r in v)} ({np.mean([r['at_goal'] for r in v]):.0%}) | old 'good' {sum(r['good'] for r in v)} | fell {sum(r['fell'] for r in v)} lost {sum(r['lost'] for r in v)} refused {sum(bool(r['why']) for r in v)} | bumps replanned {sum(r['bumps'] for r in v)} | plans {np.mean([len(r['plans']) for r in v]):.1f} taps {np.mean([r['n_taps'] for r in v]):.1f} kicks {np.mean([len(r['kicks']) for r in v]):.1f} | seconds p50 {np.median([r['seconds'] for r in v]):.0f} | by thr {[(int(t),sum(r['at_goal'] for r in v if r['thr']==t),sum(r['thr']==t for r in v)) for t in sorted({r['thr'] for r in v})]}")
    w=[r["why"][:90] for r in v if r["why"]]; print("      ",w[:3]) if w else None
def cmp(a,b):
    k=sorted(set(A[a])&set(A[b]))
    if len(k)>90: print(f"{a} - {b} (n {len(k)}): at goal",ci(np.array([float(A[a][i]["at_goal"])-float(A[b][i]["at_goal"]) for i in k])),"fell",ci(np.array([float(A[a][i]["fell"])-float(A[b][i]["fell"]) for i in k])))
for x in (("near","base"),("goal","near"),("goal","base"),("goalfix","goal"),("roll","goal"),("goalfix","base")): cmp(*x)
