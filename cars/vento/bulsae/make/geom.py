"""Surface tools in construction coordinates (aft, up, driver's left), in metres."""
import numpy as np
from scipy.interpolate import PchipInterpolator

def unit(v):
    v=np.asarray(v,float)
    return v/np.maximum(1.e-14,np.linalg.norm(v,axis=-1,keepdims=True))

def facing(out,P):
    return np.broadcast_to(np.asarray(out(P) if callable(out) else out,float),P.shape)

def mesh(role,P,F,out=None,N=None):
    P=np.asarray(P,float).reshape(-1,3)
    F=np.asarray(F,int).reshape(-1,3)
    a,b,c=P[F].transpose(1,0,2)
    nn=np.cross(b-a,c-a)
    ok=np.linalg.norm(nn,axis=1)>1e-11
    nn=nn[ok];F=F[ok]
    if out is not None and np.sum(nn*facing(out,P)[F].mean(1))<0: F=F[:,::-1];nn=-nn
    if N is None:
        N=np.zeros_like(P)
        for j in range(3):np.add.at(N,F[:,j],nn)
    N=unit(np.asarray(N).reshape(-1,3))
    bad=np.linalg.norm(N,axis=1)<.9
    if bad.any():
        N[bad]=[0,1,0]
        for j in range(3):
            k=bad[F[:,j]]; N[F[k,j]]=unit(nn[k])
    return dict(role=role,P=P,F=F,N=N)

def grid(role,G,out=None,closed=False,across=False):
    G=np.asarray(G,float);n,m=G.shape[:2]
    k=np.arange(n*m).reshape(n,m)
    if closed:k=np.vstack([k,k[:1]])
    if across:k=np.hstack([k,k[:,:1]])
    a,b,c,d=k[:-1,:-1],k[1:,:-1],k[1:,1:],k[:-1,1:]
    F=np.stack([a,b,c,a,c,d],-1).reshape(-1,3)
    deriv=lambda i,loop: np.roll(G,-1,i)-np.roll(G,1,i) if loop else np.gradient(G,axis=i)
    N=unit(np.cross(deriv(0,closed),deriv(1,across))).reshape(-1,3)
    if out is not None and np.sum(N*facing(out,G.reshape(-1,3)))<0: F=F[:,::-1];N=-N
    return mesh(role,G,F,N=N)

def patch(role,points,out=None):
    P=np.asarray(points,float)
    return mesh(role,P,[(0,i-1,i) for i in range(2,len(P))],out)

def box(role,c,half):
    c=np.asarray(c,float);r=np.broadcast_to(half,(3,));P=[];F=[];N=[]
    for i in range(3):
        a,b,d=np.roll(np.eye(3),-i,axis=0)
        for s in [-1,1]:
            k=len(P);P.extend(c+(a*s+np.array([-b-d,b-d,b+d,-b+d])*1)*r)
            N.extend([a*s]*4); F.extend(k+np.array([[0,1,2],[0,2,3]])[:,::s])
    return mesh(role,P,F,N=N)

def rod(role,a,b,r,n=7,r2=None):
    a,b=np.array(a,float),np.array(b,float)
    v=unit(b-a); u=unit(np.cross(v,np.eye(3)[np.argmin(abs(v))])); w=np.cross(v,u)
    t=np.arange(n)*2*np.pi/n; radial=np.outer(np.cos(t),u)+np.outer(np.sin(t),w)
    return grid(role,np.stack([a+radial*r,b+radial*(r if r2 is None else r2)]),lambda P:P-a-np.outer((P-a)@v,v),across=True)

def pair(L):
    m=np.array([1,1,-1])
    return list(L)+[dict(q,P=q['P']*m,N=q['N']*m,F=q['F'][:,::-1]) for q in L]

def path(q,n):
    q=np.asarray(q,float);t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    return PchipInterpolator(t,q)(np.linspace(0,t[-1],n))

def tube(role,q,r,n=9,guide=(0,0,1),oval=1):
    q=np.asarray(q,float);d=unit(np.gradient(q,axis=0))
    u=unit(np.cross(d,guide));w=np.cross(d,u)
    t=np.arange(n)*2*np.pi/n
    G=q[:,None,:]+np.asarray(r).reshape(-1,1,1)*(np.cos(t)[:,None]*u[:,None,:]+np.sin(t)[:,None]*w[:,None,:]*oval)
    return grid(role,G,lambda P:P-np.repeat(q,n,axis=0),across=True)
