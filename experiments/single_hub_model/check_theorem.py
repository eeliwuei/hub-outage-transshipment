# random check of the sharper Theorem 1(iii): with a_q<=0, all-store order optimal on [0,theta], not above (n>=2); one-store set is [theta,p1]
import numpy as np
rng=np.random.default_rng(1); M=2001; P=np.linspace(0,1,M); bad=0; tight=0
for k in range(300):
    n=int(rng.integers(2,12)); a,b=rng.uniform(.05,3,2); h,r=rng.uniform(.01,.45,2); be=rng.uniform(.3,.98); eps=rng.uniform(0,1,3); co=rng.uniform(0.001,1,3)*min(a,b); aq=-co*rng.uniform(0,1,3)
    V=np.zeros(M); phi=P*(1-r)+(1-P)*h
    for _ in range(4000):
        I=lambda x:np.interp(x,P,V); Vh,Vc=I(h),I(1-r); Q=[be*I(phi)]+[j*((1-P)*a-P*b)+be*((1-P)*Vh+P*Vc) for j in range(1,n+1)]
        for e,c,g in zip(eps,co,aq):
            z=P+(1-P)*e; t=P/np.maximum(z,1e-300); Q.append((1-P)*g-P*c+be*((1-P)*(1-e)*Vh+z*I(t*(1-r)+(1-t)*h)))
        W=np.max(Q,0); d=abs(W-V).max(); V=W
        if d<1e-10: break
    Q=np.array(Q); th=a/(a+b); lo=P<=th; bad+=(V-Q[n])[lo].max()>1e-7; bad+=bool((P>th+1e-9).any() and (V-Q[n])[P>th+1e-9].min()<=0)
    s=np.nonzero((V-Q[1]<1e-9)&(P>=th))[0]; bad+=len(s)>0 and len(s)!=s[-1]-s[0]+1
print('violations',bad,'of 300')
