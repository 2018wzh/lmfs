"""W75 paired Monte Carlo. No model or question files. python -B arena_sim.py"""
import numpy as np
from scipy.special import ndtr,softmax
from scipy.optimize import linprog
from itertools import product
from functools import lru_cache

V=[10]*10+[15]*4+[25]*2
B=np.array([14,45,52,30,30,49.5,32])/56
R=np.array([.46,.85,.95,.68,.72,.92,.70])
MED=[3.98,1.24,1.86,.45,5.36,4.15,.27]
G=[.08,.19,.08,.07,.32,.06,.23]
H=(1,2,4,6)
# cutoff, base milliseconds, object mode, DP help, strength, rebound increment
reds=[(0,2,'base',0,B,.04),(.68,18,'base',0,R,.06),(.82,30,'base',0,R,.08),
      (.53,12,'base',1,B,.05),(.54,10,'fast',0,B,.05),(.54,10,'info',0,B,.05)]
reds.extend((*x,1,R,.08) for x in product([0,.35,.55,.75,.92],[1,40],['fast','base','info']))
reds.extend([(c,1,o,1,R,.08) for c,o in product([.35,.55,.75],["fast","base","info"])])
rates=np.array([[.995]*7,[.02,.85,.96,.50,.57,.94,.51],[.01,.55,.90,.20,.26,.75,.24]])
fast=np.array([.98,.02,.01])
def cap(x):
    return np.clip(x,0,1)

def delta(p,s,k):
    return np.minimum(1-p,4*k*G[s]*p*(1-p))

def gain(i,p,q,k,second):
    s,v=i//2,V[i]
    d=delta(p,s,k)
    if second:
        return d*(v+5)
    leak=.55*delta(q,s,k) if s in H else 0
    return d*(v+(v+5)*q)-(1-p-d)*(v+5)*leak

@lru_cache(None)
def reserve(mu,k):
    # Free hint saves at most 5 relative to a paid optimum.
    f=np.zeros((15,3))
    for i in reversed(range(14)):
        s=i//2
        p=mu[s]+min(.2,mu[s],1-mu[s])*np.array([-1,1])
        for j in (1,2):
            c=f[i+1,j]-f[i+1,j-1]
            f[i,j]=f[i+1,j]
            for second,w in enumerate([.6,.25]):
                g=gain(i,p,R[s],k,second)
                f[i,j]+=w*np.maximum(0,np.minimum(5,g)-c).mean()
    return np.diff(f,axis=1)

def buzz(i,p,L,post,hits,n,policy,u):
    s,v=i//2,V[i]
    if policy==0:
        return p>=0
    if policy==1:
        return p>=[.4,.62,.70,.55,.52,.67,.58][s]
    q=(4*(post[:,0]*B[s]+(1-post[:,0])*R[s])+hits)/(4+n)
    a=post@rates[:,s]
    def U(x):
        return ndtr((L+x)/(.9*np.linalg.norm(V[i+1:])))
    miss=cap(q+.06)*(U(-5-v)-U(0))
    wait=a*(q*(U(-v)-U(0))+(1-q)*cap(p+.05)*(U(v+5)-U(0)))
    edge=p*(U(v)-U(0))+(1-p)*miss-wait
    return edge>0 if policy==2 else u<cap(.5+edge/.04)

def objects(score,start,draw,policy,mode,scale,final):
    # Public evidence drives a simulated 4B posterior, never an answer table.
    info=np.zeros(len(start))
    strength=.55+.9*np.array([draw(),draw()])
    live=start>=0
    L=score[0]-score[1]
    def U(x):
        return (L+x>0)+.5*(L+x==0) if final else ndtr((L+x)/22)
    win,loss=U(25)-U(0),U(0)-U(-25)
    def C(x):
        risk=np.where(x>=.19,x,.025)
        return (1-risk)*x*win-risk*loss
    for t in range(1,21):
        who=(start+t-1)%2
        p=cap(.036*scale*strength[who,np.arange(len(who))]*2**(info/2.3))
        blue=p>=.25 if policy<2 else p*win+(1-p)*C(p)>=C(cap(p*2**(1/2.3)))
        red=t>=2 if mode=='fast' else p>=(.73 if mode=='info' else .24)
        guess=np.where(who==0,blue,red)|(t>=19)
        hit=live & guess & (draw()<p)
        for j in (0,1):
            score[j]+=25*(hit & (who==j))
        live &= ~hit
        info+=live*np.where(guess,.08,(draw()>.05)*np.where((who==1)&(mode=='info'),1.3,1))
    score-=5*live

def run(policy,o,seed=7501,m=1000,sep=.20,k=1.,scale=1.,lat=1.,audit=False,jitter=6):
    assert m%2==0
    cut,delay,mode,dp,mu,bonus=reds[o]
    rng=np.random.default_rng(seed)
    seat=np.arange(m)%2
    def draw():
        return rng.random(m//2).repeat(2)
    score=np.zeros((2,m),int)
    used=np.zeros_like(score)
    log=np.zeros((m,3))
    hits=np.zeros(m)
    n=np.zeros(m)
    passes=np.zeros(m)
    labels,history=[],[]
    for i,v in enumerate(V):
        s=i//2
        bt=2+5*draw()+seat+jitter*draw()*(policy==3)
        rt=delay+5*draw()+1-seat
        if i>=14:
            objects(score,(rt<bt).astype(int),draw,policy,mode,scale,i==15)
            continue
        # Only process last card's passive telemetry in new preview.
        if i:
            r=rates[:,(i-1)//2]
            like=np.where(quick[:,None],r*fast,r*(1-fast))
            log+=np.where(no[:,None],np.log(1-r),np.where(redfirst[:,None],np.log(like),0))
            passes+=no
            hits+=right
            n+=seen
            if i<=4:
                labels.append(np.where(np.ptp(log,axis=1)==0,3,log.argmax(axis=1)))
        common=draw()<.5
        probs=[]
        for a in (B[s],mu[s]):
            easy=np.where(draw()<.65,common,draw()<.5)
            probs.append(a+min(sep,a,1-a)*np.where(easy,1,-1))
        ready=rng.lognormal(np.log(MED[s]*lat),.37,m//2).repeat(2)<4.85
        phat=np.where(ready,probs[0],B[s])
        history.append((phat,probs[0],ready))
        blue=buzz(i,phat,score[0]-score[1],softmax(log,axis=1),hits,n,policy,draw())
        # Last nine O7 variants exploit repeated mutual passes by lowering cutoff.
        target=np.where(passes>=2,cut-.25,cut) if o>=36 else cut
        red=probs[1]>=target
        no=~(blue|red)
        redfirst=red & (~blue | (rt<bt))
        quick=rt<=12
        score-=5*no
        active=redfirst.astype(int)
        live=~no
        inherited=np.zeros(m,bool)
        for turn in range(2):
            helped=np.zeros(m,bool)
            correct=np.zeros(m,bool)
            for j in (0,1):
                playing=live & (active==j)
                # Cast probabilities integrate mandatory pick; second sees previous tile.
                p=cap(probs[j]+turn*((bonus if j else .05)+.04*(s==6)))
                p=cap(p+inherited*.55*delta(p,s,k))
                eligible=playing & (~inherited | (s==6))
                if (dp if j else policy>=2):
                    future=reserve(tuple(mu if j else B),k)[i+1,np.maximum(0,1-used[j])]
                    use=eligible & (gain(i,p,B[s] if j else R[s],k,turn)>np.where(used[j]>=2,5,future))
                else:
                    use=eligible & (used[j]<2) & (s in H) & (p<.85)
                helped|=use
                score[j]-=5*(use & (used[j]>=2))
                used[j]+=use
                timely=rng.lognormal(np.log(MED[s]*lat),.37,m//2).repeat(2)<(30 if s==5 else 10)+10*use-.15
                hit=playing & timely & (draw()<p+use*delta(p,s,k))
                score[j]+=v*hit-5*(playing & ~hit)
                correct|=hit
                if j and not turn:
                    seen,right=playing.copy(),hit.copy()
                elif j:
                    seen|=playing
                    right|=hit
            inherited=helped & (s in H)
            live &= ~correct
            active=1-active
    if audit:
        print('detect',o+1,[int(sum(l==o)) for l in labels],np.bincount(labels[-1],minlength=3),'helps',used.mean(axis=1),(used>2).mean(axis=1))
        if o==0:
            x,y,w=np.array(history).transpose(1,0,2).reshape(3,7,-1)
            print('ready',w.mean(axis=1),'auc',np.round([auc(a,b) for a,b in zip(x,y)],3))
    return score[0]-score[1]

def auc(x,y):
    # Expected concordance under Bernoulli(y), half credit for ties.
    pos=neg=area=0
    for t in np.unique(x):
        z=y[x==t]
        area+=z.sum()*(neg+.5*(1-z).sum())
        pos+=z.sum()
        neg+=(1-z).sum()
    return area/(pos*neg)

def points(d):
    return (d>0)+.5*(d==0)

def solve(u):
    reg=u.max(axis=0)-u
    opt=linprog([0,0,0,0,1],np.c_[reg.T,-np.ones(len(reg.T))],np.zeros(len(reg.T)),
                [[1,1,1,1,0]],[1])
    assert opt.success
    print('pure regret',reg.max(axis=1),'mix and regret',opt.x)
    return opt.x[:4]

def main():
    assert sum(V)==210
    def matrix(seed):
        return np.array([[run(p,o,seed) for o in range(len(reds))] for p in range(4)])
    train=points(matrix(751)).mean(axis=2)
    mix=solve(train)
    idx=train[:,6:].argmin(axis=1)+6
    print('best responses',idx,[reds[j][:3] for j in idx])
    test=matrix(7501)
    u=points(test).mean(axis=2)
    solve(u)
    print('frozen regret',max(u.max(axis=0)-mix@u))
    for j in range(7):
        row=[test[p,j if j<6 else idx[p]] for p in range(4)]
        print(j+1,' '.join(f'{sum(d>0)}/{sum(d==0)}/{d.mean():+.3f}' for d in row))
    for j in sorted(set(idx)):
        print('cross',reds[j][:3],u[:,j])
    for j in range(3):
        run(2,j,audit=True)
    for kw in (dict(sep=.05),dict(k=.5),dict(scale=.5),dict(lat=1.4)):
        print(kw,np.array([points(run(p,idx[p],**kw)).mean() for p in range(4)]))
    for p,j in enumerate(idx):
        d=test[p,j]
        pair=points(d).reshape(-1,2).mean(1)
        print('paired halfwidth',p,1.96*pair.std(ddof=1)/np.sqrt(len(pair)))
    for j in [0,6,12]:
        d=test[2,j]
        a=run(3,j,jitter=0)
        print('seats P2, jitter-free P3',j,(d[::2]>0).mean(),(d[1::2]>0).mean(),points(a).mean())
    for s in range(7):
        p=np.arange(101)/100
        for turn in [0,1]:
            x=p[gain(s*2,p,R[s],1,turn)>5]
            if len(x):
                print('paid',s,turn,x.min(),x.max())
    print('coupon',reserve(tuple(B),1.)[1::2])
if __name__=='__main__':
    main()
