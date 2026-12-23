import json,os,numpy as np
O=os.path.expanduser("~/g1_diffusion/bump/out/"); rng=np.random.default_rng(0); D=dict(at_goal=False,good=False,fell=False,lost=False,plans=[],kicks=[],seconds=0.0,why="",outcome="none",kick_speed=0.0,n_taps=0)
def L(t):
    p=O+t+".json"; return {r["seed"]:{**D,**r} for r in json.load(open(p))["rows"]} if os.path.exists(p) else {}
A={k:{**L(f"{k}_s{a}"),**L(f"{k}_s{b}")} for k,a,b in (("final14",90,91),("final4",90,91),("k14both",92,93),("k4",92,93),("k6",92,93),("k14kick",92,93))}; A["stand14"]=L("stand14_s94")
ci=lambda d:(lambda b:f"{100*d.mean():+.1f} [{100*b[0]:+.1f},{100*b[1]:+.1f}]")(np.percentile(d[rng.integers(0,len(d),(20000,len(d)))].mean(1),[2.5,97.5]))
for k,R in A.items():
    v=list(R.values()); n=len(v)
    if n: print(f"{k:8s} n {n} at goal {sum(r['at_goal'] for r in v)} ({np.mean([r['at_goal'] for r in v]):.0%}) | strict kick first try {sum(bool(r['kicks']) and r['kicks'][0]['outcome']=='kick' for r in v)} | fell {sum(r['fell'] for r in v)} lost {sum(r['lost'] for r in v)} refused {sum(bool(r['why']) for r in v)} | plans {np.mean([len(r['plans']) for r in v]):.1f} taps {np.mean([r['n_taps'] for r in v]):.1f} kicks {np.mean([len(r['kicks']) for r in v]):.1f} seconds p50/90 {np.percentile([r['seconds'] for r in v],[50,90]).round(0)}")
for a,b in (("final14","final4"),("k14both","k4"),("k14both","k6"),("k6","k4"),("k14kick","k14both"),("k14kick","k4")):
    k=sorted(set(A[a])&set(A[b]))
    if len(k)>=90: print(a,"-",b,len(k),"at goal",ci(np.array([float(A[a][i]["at_goal"])-float(A[b][i]["at_goal"]) for i in k])),"strict",ci(np.array([float(bool(A[a][i]["kicks"]) and A[a][i]["kicks"][0]["outcome"]=="kick")-float(bool(A[b][i]["kicks"]) and A[b][i]["kicks"][0]["outcome"]=="kick") for i in k])))
