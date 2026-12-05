import numpy as np, sys
from scipy.special import expit
from bt import fit, laplacian, mle_exists
rng=np.random.default_rng(int(sys.argv[1]))
def hess_g(N,th,i,j):
    n=len(th); L=laplacian(N,th); Lp=np.linalg.pinv(L)
    D=th[:,None]-th[None,:]; s=expit(D); s1=s*(1-s); s2=s1*(1-2*s)
    H=np.zeros((n,n))
    # second derivative of theta(W) in direction pair (x,y): d2th = -Lp q, q_c = sum_b N_cb s2_cb (v_c-v_b)(w_c-w_b)
    E=np.eye(n)
    V=Lp  # columns: dtheta/dW_k = Lp[:,k]
    for x in range(n):
        for y in range(n):
            v=V[:,x]; w=V[:,y]
            q=(N*s2*((v[:,None]-v[None,:])*(w[:,None]-w[None,:]))).sum(1)
            d2=-Lp@q
            H[x,y]=d2[i]-d2[j]
    return H
cnt=0; neg=0; worst=0
for _ in range(300):
    n=rng.integers(3,8)
    N=np.zeros((n,n),int)
    for a in range(n):
        for b in range(a+1,n):
            if rng.random()<0.7: N[a,b]=N[b,a]=rng.integers(1,6)
    t0=rng.normal(0,1.5,n); Wm=np.zeros((n,n),int)
    for a in range(n):
        for b in range(a+1,n):
            w=rng.binomial(N[a,b],expit(t0[a]-t0[b])); Wm[a,b]=w; Wm[b,a]=N[a,b]-w
    if not mle_exists(Wm): continue
    th=fit(N,Wm.sum(1),tol=1e-13)
    for i in range(n):
        for j in range(n):
            if i!=j and th[i]>th[j]:
                H=hess_g(N,th,i,j); 
                # restrict to sum-zero subspace of W changes
                P=np.eye(n)-np.ones((n,n))/n; ev=np.linalg.eigvalsh(P@((H+H.T)/2)@P)
                cnt+=1
                if ev.min()< -1e-9*max(1,abs(ev).max()): neg+=1; worst=min(worst,ev.min()/max(abs(ev).max(),1e-12))
print("pairs",cnt,"hessian of g=th_i-th_j not PSD on {g>0}:",neg,"worst rel min eig",worst)
# finite-difference check of hess_g
n=5; rng=np.random.default_rng(7)
N=np.array([[0,3,2,4,1],[3,0,2,2,3],[2,2,0,3,1],[4,2,3,0,2],[1,3,1,2,0]])
W=np.array([7.3,6.1,3.9,4.4,2.3])*1.0; W=W/W.sum()*N.sum()/2
th=fit(N,W,tol=1e-14); i,j=np.argsort(-th)[:2]
H=hess_g(N,th,i,j)
h=1e-3
B=np.zeros((n,n-1))
for x in range(n-1): B[x,x]=1; B[n-1,x]=-1
def g(Wx): t=fit(N,Wx,tol=1e-13); return t[i]-t[j]
Hf=np.zeros((n-1,n-1))
for x in range(n-1):
    for y in range(n-1):
        ex=B[:,x]*h; ey=B[:,y]*h
        Hf[x,y]=(g(W+ex+ey)-g(W+ex-ey)-g(W-ex+ey)+g(W-ex-ey))/(4*h*h)
Ha=B.T@H@B
print("FD check max abs diff",np.abs(Ha-Hf).max(),"scale",np.abs(Hf).max())
print("eig FD",np.linalg.eigvalsh((Hf+Hf.T)/2))
