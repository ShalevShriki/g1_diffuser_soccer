import pickle,glob,sys,os,numpy as np
sys.path.insert(0,"/home/projects/crml-prj10844/g1_4d_mlp")
from g1_4d.features import touch_steps
from g1_4d.gen_dribble_kick import rest_point
from multiprocessing import Pool
def one(f):
    if os.path.getsize(f)>2e7: return None
    r=pickle.load(open(f,"rb"))
    if "_arrays" not in r: return None
    A=r["_arrays"]; X=A["states"]; seg=A["seg"]; P=A["pelvis_sim"]; out=[]
    sys.path.insert(0,"/home/projects/crml-prj10844/g1_4d_mlp")
    for i,x in enumerate(A["plan10"]):
        m=np.flatnonzero(seg==i)
        if not len(m): continue
        g=x[0,4:6]; b0=np.array(r["plans"][i]["ball"]); u=(g-b0)/np.linalg.norm(g-b0); bp=X[m,11:13]; mv=np.linalg.norm(bp-b0,axis=1)
        ts=touch_steps(x[:,2:4],x[:,:2]); t=ts[0] if ts else len(x)-1
        pre=max(1,t*5-25); early=np.flatnonzero(mv[:pre]>.08); pl=x[:,:2]; k=max(1,t-10)
        clear=np.linalg.norm(pl[:k]-b0,axis=1).min()                     # planned clearance until 1 s before the touch
        out.append(dict(i=i,act=r["plans"][i]["act"],touch=t/10,early=len(early)>0,early_t=(early[0]/50 if len(early) else np.nan),early_moved=mv[min(pre,len(mv)-1)],
            clear=clear,along=(bp[-1]-b0)@u,planned=(x[-1,2:4]-b0)@u,touched=bool(mv.max()>.05),rb=r["plans"][i]["robot_ball"],path=np.linalg.norm(np.diff(pl[:t+1],axis=0),axis=1).sum(),
            side=abs(np.array([-u[1],u[0]])@(bp[-1]-b0)),n=len(x)/10))
    end=rest_point(X[-1,11:13],X[-1,14:16]); g=A["plan10"][0][0,4:6]
    b=X[:,11:13]; a=b[-1]; d=end-a; s=np.clip(((g-a)@d)/max(d@d,1e-9),0,1); near=min(r["min_goal_dist"],np.linalg.norm(a+s*d-g))
    return dict(good=r["good"],thr=r["thr"],outcome=r["outcome"],speed=r["kick_speed"],fell=r["fell"],lost=r["lost"],near=near,sw=r["switch_dist"],plans=out,seconds=r["seconds"],start=r["start_dist"])
if __name__=="__main__":
    fs=[f for s in range(78,87) for f in sorted(glob.glob(f"runs/ms_eval/h14v4_80k_s{s}.npz.parts/*.pkl"))]
    with Pool(12) as p: R=[r for r in p.map(one,fs,chunksize=8) if r]
    pickle.dump(R,open(os.path.expanduser("~/g1_diffusion/bump/all.pkl"),"wb")); print(len(fs),len(R))
