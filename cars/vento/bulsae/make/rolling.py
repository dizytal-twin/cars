"""Slicks, wheel shrouds and open-wheel suspension. Metres, aft/up/left."""
import numpy as np
from geom import unit, mesh, patch, grid, rod, pair

TAU = 2*np.pi

def _lace(n,m):
    """Join two co-axial polygons, allowing a coarser count towards the centre."""
    i=j=0
    while i<n or j<m:
        a,b=i%n,n+j%m
        if (2*i+1)*m <= (2*j+1)*n:
            i+=1
            if n>1: yield a,i%n,b
        else:
            j+=1
            if m>1: yield a,n+j%m,b

def _lathe(profile):
    """Profile entries hold radius, depth, resolution, and finish of the incoming strip."""
    q=np.array([p[:2] for p in profile])
    tangent=unit(np.diff(q,axis=0))
    bisector=unit(np.vstack([tangent[0],tangent[1:]+tangent[:-1],tangent[-1]]))
    rings=[]; out=[]
    for (r,z,n,mat),(dr,dz) in zip(profile,bisector):
        t=TAU*np.arange(n)/n
        v=np.column_stack([np.cos(t),np.sin(t),np.zeros(n)])
        normal=v*dz-[0,0,dr] if n>1 else np.array([[0.,0.,float(np.sign(-dr))]])
        rings.append((v*r+[0,0,z],normal))
    for ((a,b),(c,d)),(_,_,_,mat) in zip(zip(rings,rings[1:]),profile[1:]):
        if mat is None: continue
        P=np.vstack([a,c]); N=np.vstack([b,d]); F=np.array(list(_lace(len(a),len(c))))
        if mat=='stripe':
            # Two long sidewall markings, with short matching registration dashes.
            # Use the same sector for both triangles making up one dash.
            x,y,_=np.repeat((a+np.roll(a,-1,axis=0))*.5,2,axis=0).T
            u=np.arctan2(abs(y),abs(x))
            mask=(u<.73) | ((u>1.13)&(u<1.31))
            for name,k in [('yellow',mask),('tyre',~mask)]:
                inds,ff=np.unique(F[k].ravel(),return_inverse=True)
                if len(ff): out.append(mesh(name,P[inds],ff,N=N[inds]))
        else:
            out.append(mesh(mat,P,F,N=N))
    return out

def _vents(z):
    """An annulus with seven recessed ports and an enlarged valve aperture."""
    out=[]
    for i in range(8):
        a=(i+.5)*TAU/8
        u=np.array([np.cos(a),np.sin(a),0.])
        v=np.array([-u[1],u[0],0.])
        t=np.linspace(-np.pi/8,np.pi/8,9)
        ray=np.outer(np.cos(t),u)+np.outer(np.sin(t),v)
        # Share boundaries with the 64-point rings on both sides.
        edges=np.vstack([.151*ray,.193*ray[::-1]])+[0,0,z]
        h=-np.deg2rad([107,119,135,156,180,204,225,241,253])
        h=np.r_[h,h-np.pi]
        port=.172*u+[0,0,z]
        rim=np.outer(np.cos(h),u)+np.outer(np.sin(h),v)
        size=.015 if i==6 else .009
        lip=port+size*rim
        bed=port+(size-.002)*rim-[0,0,.006]
        out.append(grid('red',[edges,lip],[0,0,1],across=True))
        out.append(grid('dark',[lip,bed],lambda P:port-P,across=True))
        out.append(patch('void',bed,[0,0,1]))
    return out

def wheel(h,k):
    """One complete left wheel about (0,0,0), outside at positive Z."""
    b=.1525 if h=='F' else .2025
    if k==2:
        return _lathe([(0,-b,1,None),(.36,-b+.015,12,'tyre'),(.36,b-.015,12,'tyre'),
                       (.229,b,8,'tyre'),(.197,b-.012,8,'carbon'),(.078,b-.011,8,'red'),(0,b-.022,1,'dark')])
    if k==1:
        return _lathe([(0,-b,1,None),(.323,-b,16,'dark'),(.36,-b+.027,16,'tyre'),
                       (.36,b-.027,16,'tyre'),(.327,b-.002,16,'tyre'),(.309,b,16,'tyre'),
                       (.29,b,16,'stripe'),(.227,b-.018,12,'tyre'),(.193,b-.013,12,'carbon'),
                       (.099,b-.009,10,'red'),(.083,b-.009,10,'yellow'),(0,b-.033,1,'dark')])
    if k==0:
        return _lathe([(0,-b+.006,1,None),(.218,-b+.012,16,'dark'),(.323,-b,24,'tyre'),
                       (.36,-b+.029,24,'tyre'),(.36,b-.042,24,'tyre'),
                       (.356,b-.018,24,'tyre'),(.33,b-.002,24,'tyre'),(.315,b,24,'tyre'),
                       (.296,b,24,'stripe'),(.234,b-.016,24,'tyre'),(.201,b-.022,16,'carbon'),
                       (.19,b-.012,16,'dark'),(.118,b-.008,16,'red'),(.108,b-.008,16,'yellow'),
                       (.096,b-.008,16,'red'),(.084,b-.008,16,'white'),(.035,b-.033,10,'dark'),
                       (.021,b-.012,10,'silver'),(0,b-.009,1,'yellow')])
    # Show model. A rounded, nearly flat running band, a bulged sidewall
    # with a rolled bead, and a sunken central locking nut under the cap.
    out=_lathe([(0,-b+.012,1,None),(.143,-b+.012,32,'dark'),(.181,-b+.014,48,'carbon'),
                (.22,-b+.017,64,'carbon'),
                (.278,-b+.002,64,'tyre'),(.318,-b,64,'tyre'),(.341,-b+.005,64,'tyre'),
                (.354,-b+.016,64,'tyre'),(.36,-b+.048,64,'tyre'),
                (.36,b-.048,64,'tyre'),(.359,b-.031,64,'tyre'),(.354,b-.016,64,'tyre'),
                (.341,b-.005,64,'tyre'),
                (.32,b,64,'tyre'),(.301,b,64,'stripe'),(.274,b-.003,64,'tyre'),
                (.24,b-.011,64,'tyre'),(.232,b-.016,64,'tyre'),
                (.222,b-.013,64,'carbon'),(.216,b-.032,64,'dark'),
                (.204,b-.032,64,'void'),(.2,b-.018,64,'carbon'),(.193,b-.011,64,'red'),
                (.151,b-.011,64,None),(.121,b-.008,56,'red'),(.111,b-.008,56,'yellow'),
                (.1,b-.008,56,'red'),(.088,b-.008,56,'white'),
                (.079,b-.015,48,'red'),(.065,b-.044,40,'carbon'),(.043,b-.046,32,'void'),
                (.04,b-.04,32,'dark'),(.04,b-.031,32,'silver'),(.032,b-.029,24,'carbon'),
                (.029,b-.029,12,'dark'),(.026,b-.018,12,'silver'),(.022,b-.016,12,'silver'),
                (.018,b-.013,18,'red'),(.012,b-.009,18,'silver'),(.01,b-.007,16,'yellow'),
                (0,b-.007,1,'yellow')])
    return out+_vents(b-.011)


# Inboard ends, upright ends, half chord and thickness radius. Top and
# bottom wishbones carry different anti-dive angles. The last two links
# at the front are the pushrod and track rod, and at the back the pullrod
# and toe link. One shaft below the rear arm takes drive to the hub.
_FRONT = [
    ((-.131,.42,.061),(-.041,.468,.671),.039,.0135),
    (( .44,.402,.134),( .033,.465,.671),.034,.013),
    ((-.12,.296,.049),(-.041,.246,.671),.037,.014),
    (( .39,.252,.062),( .037,.246,.671),.034,.013),
    (( .148,.465,.056),( .005,.274,.669),.023,.012),
    ((-.057,.369,.105),(-.108,.358,.675),.024,.012),
]
_REAR = [
    ((3.201,.435,.111),(3.553,.464,.576),.032,.013),
    ((3.85,.405,.076),(3.637,.465,.576),.027,.012),
    ((3.267,.196,.10),(3.559,.246,.576),.037,.013),
    ((3.85,.205,.072),(3.646,.25,.576),.034,.012),
    ((3.411,.157,.106),(3.58,.453,.576),.024,.013),
    ((3.856,.308,.072),(3.716,.321,.576),.026,.011),
]

def _link(k,a,b,c,r):
    """Aerofoil-section arm, with larger bonded ends on the display car."""
    a,b=np.asarray(a),np.asarray(b); v=unit(b-a)
    w=unit(np.cross(v,[1,0,0]))
    u=np.cross(w,v)
    n=[7,5,3,12][k]
    t=TAU*np.arange(n)/n
    profile=np.outer(c*np.cos(t),u)+np.outer(r*np.sin(t)*(1-.38*np.cos(t)),w)
    stations=[(0,1.07),(1,.93)]
    if k==3: stations=[(0,1.23),(.155,1.13),(.19,1),(.837,.92),(.885,1.12),(1,1.15)]
    G=np.array([a+(b-a)*s+profile*scale for s,scale in stations])
    out=[grid('carbon',G,lambda p:p-a-np.outer((p-a)@v,v),across=True)]
    if k==3:
        for s in [.166,.868]:
            p=a+s*(b-a)
            out.append(grid('dark',[p+1.133*profile,p+1.133*profile+.007*v],
                            lambda q:q-a-np.outer((q-a)@v,v),across=True))
    return out

def _upright(k,x,z):
    """Carbon brake shroud and a narrow scoop with a recessed throat."""
    n=[12,8,0,26][k]
    t=TAU*np.arange(n)/n
    rings=[(.149,.018),(.158,-.036),(.135,-.062)]
    if k==1: rings=rings[::2]
    if k==3: rings=[(.156,.02),(.159,-.021),(.155,-.049),(.15,-.055),(.134,-.059),(.095,-.062)]
    G=np.array([np.column_stack([x+r*np.cos(t),.36+r*np.sin(t),np.full(n,z+d)]) for r,d in rings])
    out=[grid('carbon',G,lambda p:(p-[x,.36,z])*[1,1,0],across=True),patch('dark',G[-1],[0,0,-1])]
    if k==1: return out
    n=10 if k==0 else 24
    t=TAU*np.arange(n)/n
    u,v=[np.sign(a)*abs(a)**.77 for a in (np.cos(t),np.sin(t))]
    # A single path folds around the intake lip to meet a dark back wall.
    mouth=[(-.033,.075,.052),(-.165,.062,.041),(-.165,.052,.032),(-.14,.05,.031)]
    if k==3:
        mouth=[(-.03,.071,.050),(-.112,.073,.048),(-.161,.064,.042),(-.167,.06,.04),
               (-.167,.055,.035),(-.163,.052,.032),(-.141,.05,.031)]
    G=np.array([np.column_stack([x+d+.009*u,.381+h*u,z-.064+w*v+.006*u]) for d,h,w in mouth])
    out.extend([grid('carbon',G,lambda p:(p-[x,.381,z-.064])*[0,1,1],across=True),
                patch('void',G[-1],[-1,0,0])])
    if k==3:
        for i in range(-2,3):
            p=np.array([x-.156+.003*i,.381+.018*i,z-.064+.002*i])
            h=[.028,.036,.036][2-abs(i)]
            out.append(rod('dark',p-[0,0,h],p+[0,0,h],.0013,5))
        for i in [-1,0,1]:
            p=np.array([x-.151,.381,z-.064+.016*i])
            d=np.array([.009,.05,.005])
            out.append(rod('dark',p-d,p+d,.0013,5))
    return out

def _deflector(k,front):
    # Height, lateral position, leading and trailing edge. The front
    # deflector curls over the tyre in a diminishing quarter-ellipse.
    if front:
        q=np.array([[.115,.646,-.055,.067],[.166,.631,-.084,.095],
                    [.299,.623,-.128,.135],[.458,.622,-.119,.133],
                    [.622,.625,-.11,.111],[.68,.637,-.091,.087],
                    [.722,.666,-.080,.079],[.752,.731,-.069,.064],
                    [.757,.793,-.061,.049]])
        if k==1:q=q[[0,2,4,6,8]]
        if k==0:q=np.insert(q,7,[.74,.695,-.076,.073],axis=0)
        if k==3:
            from scipy.interpolate import PchipInterpolator
            q=PchipInterpolator(np.arange(len(q)),q)(np.linspace(0,8,31))
    else:
        q=np.array([[.111,.571,3.513,3.805],[.16,.553,3.477,3.834],
                    [.293,.551,3.421,3.834],[.458,.554,3.448,3.797],
                    [.55,.563,3.536,3.747],[.591,.576,3.617,3.704]])
        if k==1:q=q[::2]
        if k==3:
            from scipy.interpolate import PchipInterpolator
            q=PchipInterpolator(np.arange(len(q)),q)(np.linspace(0,5,17))
    y,z,a,b=q.T
    normals=unit(np.column_stack([a*0,np.gradient(z),-np.gradient(y)]))
    # Closed contour from the nose along the inboard face and back.
    sections=[(0,0),(.049, .0025),(.99,0),(.049,-.0025)]
    if k==3:
        sections=[(0,0),(.026,.002),(.25,.005),(.8,.002),(.995,0),(.8,-.002),(.25,-.005),(.026,-.002)]
    if k==1: sections=[(0,0),(.28,.005),(1,0),(.28,-.005)]
    G=np.array([np.column_stack([a+s*(b-a),y,z])+normals*d for s,d in sections])
    out=[]
    for i in range(len(G)):
        role='white' if front and k!=1 and i in (0,len(G)-1) else 'carbon'
        out.append(grid(role,G[[i,(i+1)%len(G)]],normals.mean(0)*(1 if i<len(G)//2 else -1)))
    if k==3:
        for i in (0,-1):out.append(patch('carbon',G[:,i],(G[:,i]-G[:,1 if i==0 else -2]).mean(0)))
    return out

def _vanes(k,front):
    if k!=3 and front:return []
    x,z=(0,.648) if front else (3.6,.553)
    out=[]
    # Staggered cascades on the inboard face of the brake fence.
    for i in range(3 if front else (8 if k==3 else 3)):
        y=.144+.032*i if i<4 else .41+.035*(i-4)
        c=x+(.036 if front else .09)
        s=.062 if front else .076
        p=np.array([c,y,z+.012]); d=np.array([.102,.021,0])
        if k==3:
            t=TAU*np.arange(8)/8
            foil=np.outer(np.cos(t),d)+np.outer(np.sin(t),[0,.004,0])
            G=np.array([p+foil,p+foil-[0,.013,s*.85],p+foil*.82+[.011,-.018,-s]])
            out.append(grid('carbon',G,lambda v:v-np.repeat(G.mean(axis=1),8,axis=0),across=True))
            out.append(patch('carbon',G[-1],[0,0,-1]))
        else:
            e=np.array([0,.018,s])
            q=[p-d,p+d,p+d-e,p-d-e]
            out.extend([patch('carbon',q,[0,1,0]),patch('carbon',q,[0,-1,0])])
    return out

def suspension(k):
    side=[]
    for links in (_FRONT,_REAR):
        for i,args in enumerate(links):
            if k==2 and i==5:continue
            side.extend(_link(k,*args))
    if k==2:
        side.append(rod('carbon',(3.6,.36,.12),(3.6,.36,.62),.029,4))
        return pair(side)
    side.append(rod('carbon',(3.6,.36,.115),(3.6,.36,.617),.022,[8,5,0,20][k]))
    if k==3:
        for d,s in [(.155,1),(.527,-1)]:
            for j,(r,r2) in enumerate([(.035,.035),(.035,.042),(.042,.035),(.035,.039),(.039,.026)]):
                p=np.array([3.6,.36,d+s*j*.013])
                side.append(rod('dark' if j!=1 else 'carbon',p,p+[0,0,s*.013],r,14,r2))
    for front,x,z in [(True,0,.6925),(False,3.6,.5925)]:
        side.extend(_upright(k,x,z))
        side.extend(_deflector(k,front))
        if k!=1: side.extend(_vanes(k,front))
    return pair(side)
