"""Open-wheel chassis. Dimensions are metres in the construction frame (aft, up, left).
Every line of the monocoque, inlet, rear deck and floor is built from stations below.
"""
from geom import *
UP=[0,1,0]; SIDE=[0,0,1]; FORE=[-1,0,0]; AFT=[1,0,0]

def spline(data,x):
    data=np.array(data)
    return PchipInterpolator(data[:,0],data[:,1:],extrapolate=True)(x)

def smooth(p,n):
    p=np.asarray(p)
    if n==1:return p
    return PchipInterpolator(np.arange(len(p)),p,axis=0)(np.arange(n*(len(p)-1)+1)/n)

def strip(role,G,out,n=1,mid=False):
    G=np.array(G)
    if n>1:
        G=smooth(G,n)
        G=smooth(G.transpose(1,0,2),n).transpose(1,0,2)
    t=grid(role,G,out)
    if mid:
        m=abs(t['P'][:,2])<1.e-6
        t['N'][m,2]=0;t['N']=unit(t['N'])
    return t

def sections(q,*options):
    """Give adjacent finishes the same normal at their common edge."""
    f=q['F']; i=np.arange(len(f))
    for role,pick in options:
        a=f[pick(i)] if pick else f
        u,loc=np.unique(a.ravel(),return_inverse=True)
        if len(u): yield dict(role=role,P=q['P'][u],N=q['N'][u],F=loc.reshape(-1,3))
def divide(q,fields,colour):
    """Cut the actual triangles on a scalar contour, preserving their vertex normals.
    The stripes and the exposed carbon share edges with the red panels."""
    values=np.column_stack([q['P'],q['N'],*fields])
    bins={}
    for f in q['F']:
        chunks=[values[f]]
        for j in range(6,values.shape[1]):
            group=[]
            for p in chunks:
                if p[:,j].min()>=-1.e-8 or p[:,j].max()<=1.e-8:group.append(p);continue
                left=[];right=[]
                for a,b in zip(p,np.roll(p,-1,0)):
                    if a[j]<=1.e-8:left.append(a)
                    if a[j]>=-1.e-8:right.append(a)
                    if abs(a[j])>1.e-8 and abs(b[j])>1.e-8 and (a[j]>0)!=(b[j]>0):
                        v=a+(b-a)*(a[j]/(a[j]-b[j]));left.append(v);right.append(v)
                for poly in [left,right]:
                    if len(poly)>2:group.append(np.array(poly))
            chunks=group
        for p in chunks:
            c=colour(*p[:,6:].mean(0))
            bins.setdefault(c,[]).extend([p[[0,i-1,i],:6] for i in range(2,len(p))])
    for c,T in bins.items():
        data,F=np.unique(np.array(T).reshape(-1,6).round(8),axis=0,return_inverse=True)
        yield mesh(c,data[:,:3],F.reshape(-1,3),N=unit(data[:,3:]))

def ruled(role,G,d,x0,x1,margin):
    """Lay an accent across a curved panel at a different station for each rail."""
    q=[]
    for j in range(G.shape[1]):
        p=G[:,j]; v=np.broadcast_to(d,(G.shape[1],3))[j]
        q.append([[t,*[np.interp(t,p[:,0],p[:,i]) for i in (1,2)]]+v*margin for t in (x0[j],x1[j])])
    return grid(role,q,lambda P:P-[1,.27,0])

def numbers(k,panels,nose=False):
    """Project the original race digits onto each surface triangle. No font or artwork."""
    if k==2:return []
    strokes=[
        [(-.703,.78),(-.703,.9),(-.603,1),(-.154,1),(-.052,.9),(-.052,.78)],
        [(-.258,.78),(-.052,.78),(-.052,.575),(-.258,.575)],
        [(-.258,.575),(-.052,.575),(-.143,.448),(-.475,.248),(-.703,.248),(-.626,.359)],
        [(-.703,0),(-.703,.248),(-.475,.248),(-.475,.207),(-.052,.207),(-.052,0)],
        [(.04,.436),(.32,1),(.547,1),(.277,.436)],
        [(.04,.436),(.04,.247),(.706,.247),(.706,.436)],
        [(.417,.436),(.417,.71),(.622,.71),(.622,.436)],[(.417,.247),(.622,.247),(.622,0),(.417,0)]]
    # Split the one concave base into rectangles.
    strokes[3]=[(-.703,0),(-.703,.248),(-.475,.248),(-.475,0)]
    strokes.append([(-.475,.207),(-.052,.207),(-.052,0),(-.475,0)])
    A=[]
    def clipped(poly,ia,ib):
        a,b=ia,ib
        su=(poly[:,6]-a[0])*(b[1]-a[1])-(poly[:,7]-a[1])*(b[0]-a[0])
        if su.max()<=1.e-9:return poly[:0]
        if su.min()>=-1.e-9:return poly
        out=[]
        for i,p in enumerate(poly):
            if su[i-1]*su[i]<-1.e-15:out.append(p+(poly[i-1]-p)*(su[i]/(su[i]-su[i-1])))
            if su[i]>=0:out.append(p)
        return np.asarray(out)
    for sign in ([1] if nose else [1,-1]):
        for q in panels:
            if q['role']!='red':continue
            x,y,z=q['P'].T
            if nose: U=(x-.011)/.244; V=z/.161
            else: U=(y-.284+.098*(x-2.04))/.214;V=sign*(x-2.022)/.205
            uv=np.c_[V-.152*(U-.5),U];uvf=uv[q['F']]
            front=q['N'][:,1]>.52 if nose else (z*sign>.627)&(q['N'][:,2]*sign>.35)
            use=(uvf[:,:,0].min(1)<.72)&(uvf[:,:,0].max(1)>-.72)&(uvf[:,:,1].min(1)<1.001)&(uvf[:,:,1].max(1)>-.001)&front[q['F']].any(1)
            if nose:use&=(q['P'][q['F'],1].mean(1)>.436)
            if not use.any():continue
            data=np.c_[q['P'],q['N'],uv]
            tris=[]
            for seq in strokes:
                S=np.array(seq)
                if np.sum(S[:,0]*np.roll(S[:,1],-1)-S[:,1]*np.roll(S[:,0],-1))>0:S=S[::-1]
                for t in data[q['F'][use]]:
                    p=t
                    for a,b in zip(S,np.roll(S,-1,axis=0)):
                        p=clipped(p,a,b)
                        if len(p)<3:break
                    for i in range(2,len(p)):tris.append(p[[0,i-1,i],:6])
            if tris:
                v,f=np.unique(np.array(tris).reshape(-1,6).round(8),axis=0,return_inverse=True)
                r=unit(v[:,3:])
                A.append(mesh('white',v[:,:3]+r*.0031,f.reshape(-1,3),N=r))
    return A

def tub(k):
    # x, half span, crown, keel, cockpit opening
    stations=[[-1.058,.033,.180,.165,0],[-1.043,.08,.199,.154,0],[-1.009,.123,.226,.151,0],
        [-.969,.135,.258,.154,0],[-.88,.14,.309,.182,0],[-.67,.137,.358,.207,0],
        [-.36,.139,.422,.236,0],[0,.157,.493,.238,0],[.28,.202,.55,.195,0],
        [.395,.213,.597,.162,0],[.49,.219,.609,.109,0],[.80,.244,.62,.069,0],
        [.915,.255,.625,.065,0],[.971,.27,.638,.062,.113],[1.033,.288,.647,.063,.151],
        [1.14,.31,.65,.063,.169],[1.49,.33,.651,.063,.169],[1.649,.334,.654,.063,.158],
        [1.707,.334,.657,.063,.129],[1.744,.333,.668,.063,0],[1.85,.331,.68,.063,0],
        [2.09,.341,.679,.063,0],[2.42,.352,.66,.063,0],[2.86,.327,.648,.07,0],
        [3.2,.289,.634,.078,0],[3.53,.237,.596,.112,0],[3.68,.22,.558,.148,0]]
    idx=[range(len(stations)),[0,2,4,6,7,8,10,12,14,16,18,19,21,23,25,26],
         [0,4,7,10,12,14,17,19,22,25,26],range(len(stations))][k]
    s=smooth([stations[i] for i in idx],4 if k==3 else 1)
    G=[]
    for x,w,h,b,f in s:
        t=h-b
        # lower half drops away aft of the front axle
        d=np.interp(x,[-1,-.2,.2,.5,1.5,2.8,3.7],[.7,.71,.64,.3,.26,.37,.42])
        profile=[[h,f],[h-.01*t,f+.53*(w-f)],[h-.054*t,f+.844*(w-f)],[h-.13*t,f+.971*(w-f)],
                 [h-.214*t,w],[h-d*t,w*.991],[b+.29*t,w*.92],[b+.132*t,w*.83],[b+.035*t,w*.595],[b,0]]
        if k==1:profile=[profile[i] for i in [0,2,3,5,7,9]]
        if k==2:profile=[profile[i] for i in [0,3,5,9]]
        G.append([[x,y,z] for y,z in smooth(profile,3 if k==3 else 1)])
    G=np.array(G)
    q=strip('red',G,SIDE,mid=True);m=G.shape[1]-1
    cutoff=[5,3,2,15][k]
    red=lambda i:(i//2%m)<cutoff
    a=list(sections(q,('red',red),('carbon',lambda i:~red(i))))
    for v,n,role in [(G[0],FORE,'red'),(G[-1],AFT,'void')]:a.append(patch(role,v,n))
    # No roof over the seat. Rounded gasket, deep side walls and padded head surround.
    L=G[(s[:,0]>=.915-1.e-6)&(s[:,0]<=1.74401),0]
    shrink=lambda f,y: np.c_[1.344+(L[:,0]-1.344)*f,L[:,1]*0+y,L[:,2]*(f*.998)]
    a+=[grid('interior',[L,shrink(.95,.617),shrink(.89,.254)] if k!=2 else [L,shrink(.89,.254)],[-.2,0,-1]),
        patch('void',shrink(.89,.254),UP)]
    if k!=2:
        r=L.copy();r[:,2]*=1.135;r[:,1]+=.003
        a.append(grid('dark',[L+[0,.003,0],r],UP))
        a.append(tube('dark',L+[0,.004,0],.006, [5,3,0,12][k],guide=UP))
    # Body bands across the front suspension bulkhead.
    if k!=2:
        g=G[:,:[7,4,3,16][k]]
        D=unit(g[np.searchsorted(s[:,0],.46)]-[.46,.452,0]);D[:,0]=0;D=unit(D)
        # band bends very slightly around the side
        t=.369+.026*(D[:,2]**4)
        for role,l,h in [('yellow',0,.034),('white',.046,.083)]:
            a.append(ruled(role,g,D,t+l,t+h,.0065))
    a=pair(a)
    return a+numbers(k,a,True)

def pods(k):
    # Core width, outer shoulder, crown, base and height of the scalloped underside.
    stations=[[1.097,.283,.674,.598,.433,.01],[1.158,.274,.711,.608,.409,.043],
              [1.32,.263,.757,.623,.34,.093],[1.515,.265,.779,.625,.24,.147],
              [1.735,.27,.779,.611,.17,.161],[1.96,.287,.764,.594,.141,.133],
              [2.22,.301,.731,.564,.139,.082],[2.512,.302,.657,.493,.143,.035],
              [2.762,.269,.577,.398,.142,.018],[3.01,.213,.493,.311,.137,.006],
              [3.16,.185,.424,.247,.129,0],[3.25,.156,.377,.208,.124,0]]
    ix=[range(12),[0,1,2,3,5,6,8,9,11],[0,2,4,6,8,11],range(12)][k]
    G=[]
    for x,c,w,h,b,und in smooth([stations[j] for j in ix],5 if k==3 else 1):
        t=h-b
        sink=np.interp(x,[1.097,1.55,1.95,2.4,2.9,3.25],[0,0,.038,.103,.098,.03])
        # Raised outer shoulder and sloping tunnel towards the gearbox
        a=[[h+.006,c-.036],[h-.2*sink,c+.112*(w-c)],[h-sink,c+.338*(w-c)],
           [h-.72*sink,c+.597*(w-c)],[h-.225*sink,c+.802*(w-c)],[h-.023*t,c+.883*(w-c)],
           [h-.075*t,c+.945*(w-c)],[h-.178*t,c+.982*(w-c)],[h-.32*t,w],
           [h-.519*t,w-.017*(w-c)],[b+.294*t,w-.063*(w-c)],[b+.176*t,w-.165*(w-c)],
           [b+.077*t,w-.31*(w-c)-und*.28],[b+.015*t,w-.522*(w-c)-und*.34],[b,c-.018]]
        prof=[range(15),[0,1,3,4,6,8,10,12,14],[0,3,6,9,12,14],range(15)][k]
        G.append([[x,y,z] for y,z in smooth([a[i] for i in prof],3 if k==3 else 1)])
    G=np.array(G);a=[]; m=G.shape[1]-1
    q=strip('red',G,SIDE)
    if k==2:
        a.extend(sections(q,('carbon',lambda i:(i//2%m)>=4),('red',lambda i:(i//2%m)<4)))
    else:
        u=np.tile(np.array(prof) if k==1 else np.linspace(0,14,m+1),len(G))
        p=q['P'][:,0]
        onset=np.interp(u,[0,1,2,3,4,5,6,7,8,9,10,11,14],
            [2.924,2.221,2.009,1.796,1.635,1.565,1.515,1.493,1.459,1.406,1.384,1.355,1.369])
        # turn the stripes into a fine pinstripe towards the rear
        d=(p-onset)/np.interp(u,[0,1,2,4,10,11,14],[.8,1.1,1,1,1,.95,.01])
        # elliptical leading edge tapering into a long carbon ramp
        w=np.interp(p,[1.097,1.75,1.829,1.936,2.28,2.65,3,3.25],[-6,-.6,.32,1.208,1.506,1.36,1.2,.78])
        center=np.interp(p,[1.097,1.77,2.27,3.25],[3,3,2.112,1.73])
        feature=w-abs(u-center)
        def choose(bottom,line,y1,y2,w1,w2,cf):
            if bottom>0:return 'carbon'
            if y1>0 and y2<0:return 'yellow'
            if w1>0 and w2<0:return 'white'
            return 'carbon' if cf>0 and line>0 else 'red'
        a.extend(divide(q,[u-11,d-.128,d,d-.046,d-.06,d-.106,feature],choose))
    a.append(patch('carbon',G[-1],AFT))
    # Mouth with an extended lower lip. Reveal a deep, recessed black throat.
    L=G[0]; n=len(L); u=np.linspace(0,14,n)
    if k==1:u=np.array(prof)
    if k==2:u=np.array(prof)
    edge=np.c_[np.interp(u,[0,5,7,9,10,13,14],[1.082,1.084,1.076,1.025,.985,.951,.934]),
               np.interp(u,[0,4,5,6,7,8,9,10,11,12,14],[.578,.577,.574,.563,.545,.519,.497,.485,.477,.467,.461]),
               np.interp(u,[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14],[.248,.32,.415,.501,.57,.599,.612,.621,.625,.621,.604,.578,.524,.43,.25])]
    mid=edge*.71+L*.29;mid[:,0]-=.016;mid[:,2]+=.007*(u>4)*(u<11)
    a.append(grid('red',[L,mid,edge] if k!=2 else [L,edge],FORE))
    inset=edge.copy();inset[:,0]+=np.interp(u,[0,7,14],[.115,.17,.27]); inset[:,1]=.52+.7*(edge[:,1]-.52);inset[:,2]=.433+.871*(edge[:,2]-.433)
    if k!=2:
        a.append(grid('dark',[edge,inset],lambda P:[0,.52,.45]-P+[1.16,0,0]))
        a.append(patch('void',inset,FORE))
    else:a.append(patch('void',edge,FORE))
    a=pair(a)
    return a+numbers(k,a)

def cover(k):
    # Main intake, the convex shoulders of the plenum and the narrow dorsal fin
    sta=[[1.804,.868,.071,.65,.016],[1.835,.894,.096,.643,.015],
         [1.935,.895,.126,.628,.014],[2.14,.869,.178,.619,.011],
         [2.38,.825,.207,.609,.009],[2.73,.757,.221,.592,.008],
         [3.1,.693,.186,.565,.006],[3.43,.632,.148,.507,.005],[3.633,.566,.116,.433,.005]]
    idx=[range(9),[0,1,2,4,6,7,8],[0,2,4,6,8],range(9)][k]
    G=[]
    for x,h,w,b,f in smooth([sta[j] for j in idx],4 if k==3 else 1):
        t=h-b; q=np.interp(x,[1.8,1.93,2.53,3.1,3.6],[0,.045,.115,.136,.025])
        prof=[[h,0],[h-.004,f],[h-.022-q,f*1.3],[h-.021-q,.38*w],
              [b+t*.59-q*.36,.69*w],[b+t*.365,.87*w],[b+.025,w],[b-.031,w*1.06]]
        if k==1:prof=[prof[j] for j in (0,2,3,5,7)]
        if k==2:prof=[prof[j] for j in (0,4,7)]
        G.append([[x,y,z] for y,z in smooth(prof,3 if k==3 else 1)])
    G=np.array(G)
    a=[strip('red',G,SIDE,mid=True),patch('carbon',G[-1],AFT)]
    edge=G[0];v=np.linspace(0,1,len(edge))
    bezel=np.c_[1.786-.026*v,np.interp(v,[0,.2,.68,.85,1],[.856,.845,.774,.74,.734]),np.interp(v,[0,.18,.6,.75,.90,1],[0,.019,.052,.059,.045,0])]
    a.append(grid('red',[edge,bezel],FORE))
    a.append(patch('void',bezel,FORE))
    # Cooling louvres cut visually into the shoulders of the engine cover
    if k!=2:
        for i in range(4):
            x=2.363+.104*i
            u=np.linspace(0,1,[5,3,0,16][k]); t=x-.053*u
            b=np.c_[t, np.interp(t,[2.25,2.42,2.86],[.674,.66,.648])-.057*u**2,
                     np.interp(t,[2.25,2.42,2.86],[.343,.352,.327])*(.561+.428*u)]
            # Conform the slots to the two chamfers on the red spine
            def height(offset):
                xv=t+offset
                h=np.interp(xv,[2.09,2.42,2.86],[.679,.66,.648])
                w=np.interp(xv,[2.09,2.42,2.86],[.341,.352,.327])
                y=h-(h-.065)*np.interp(b[:,2]/w,[0,.53,.844,.971,1],[0,.01,.054,.13,.214])
                return np.c_[xv,y+.009,b[:,2]]
            a.append(grid('dark',[height(0),height(.042)],UP))
            if k!=1:a.append(grid('red',[height(-.026),height(.007)+[0,.009,0]],UP))
            if k==3:a.append(grid('carbon',[height(.007)+[0,.009,0],height(.007)],AFT))
        a.append(box('carbon',[1.928,.924,.09],[.069,.022,.09]))
        if k!=1:
            a+=[box('dark',[1.917,.719,.175],[.095,.009,.089]),
                box('carbon',[1.929,.764,.136],[.047,.017,.035]),
                box('yellow',[1.858,.925,.157],[.004,.012,.016])]
    a=pair(a)
    a.append(box('red',[1.93,.902,0],[.038,.026,.021]))
    if k!=2:
        a.append(rod('dark',[1.943,.94,0],[1.943,.963,0],.009,5))
    return a

def cabin(k):
    # Halo rakes up to front crosspiece, with a single central post
    n=[8,6,4,18][k]
    curve=[[.875,.770,0],[.899,.768,.111],[.987,.759,.22],[1.109,.745,.279],
           [1.25,.728,.299],[1.517,.716,.302],[1.731,.697,.293],[1.836,.642,.274]]
    arc=path(curve,[14,8,5,46][k])
    rad=np.interp(arc[:,0],[.875,.966,1.17,1.63,1.842],[.026,.027,.024,.024,.042])
    a=[tube('red',arc,rad,n,UP,1.07)]
    if k==3 or k==0:
        arc2=path(curve,[11,0,0,40][k]); arc2[:,1]+=.022
        a.append(tube('carbon',arc2,.005,5 if k==0 else 10,UP,.94))
        a.append(tube('dark',[[1.237,.699,.29],[1.623,.681,.29],[1.718,.665,.274]],.009,n))
    # high-mounted mirrors and their twin stays
    if k==2:
        a.append(box('red',[1.054,.675,.591],[.039,.028,.099]))
    else:
        ring=np.arange([12,8,0,28][k])*2*np.pi/[12,8,1,28][k]
        fun=lambda z:np.sign(z)*abs(z)**.51
        pts=np.c_[ring*0,.030*fun(np.cos(ring)),.103*fun(np.sin(ring))]
        sh=[(1.011,.21),(1.02,.757),(1.042,1),(1.083,.988),(1.091,.946),(1.091,.831)]
        if k==1:sh=sh[::2]
        coords=np.array([pts*r+[x,.675,.591] for x,r in sh])
        a+=[grid('red',coords,lambda p:p-[1.055,.675,.591],across=True),
            patch('red',coords[0],FORE),patch('mirror',coords[-1],AFT)]
    a.extend([
              rod('red',[1.054,.654,.541],[1.059,.65,.256],.012,n)])
    if k!=2:
        a.extend([
                  rod('carbon',[1.055,.664,.593],[1.04,.529,.597],.008,n),
                  rod('carbon',[1.042,.616,.42],[1.074,.582,.282],.007,n)])
    # cockpit surround, removable headrest and harness
    if k!=2:
        a += [box('interior',[1.633,.472,.108],[.044,.159,.061]),
              box('interior',[1.605,.625,.139],[.118,.041,.038])]
        if k!=1:
            a.append(tube('dark',[[1.244,.302,.051],[1.5,.414,.07],[1.586,.57,.083],[1.592,.631,.085]],.007,n,oval=3.3))
            a.append(box('silver',[1.571,.55,.083],[.008,.009,.023]))
    a=pair(a)
    P=[[.922,.601,0],[.907,.647,0],[.884,.732,0],[.878,.772,0]]
    a.append(tube('red',P,[.037,.021,.018,.03],n,oval=.73))
    if k!=2:
        a+=[box('interior',[1.63,.46,0],[.038,.178,.117]),
            box('dark',[1.434,.265,0],[.157,.024,.135]),
            rod('carbon',[.944,.542,0],[1.168,.55,0],.018,n)]
        if k!=1:
            a.append(rod('dark',[.531,.603,0],[.525,.815,0],.003,6,.0017))
            a.append(rod('dark',[.738,.61,0],[.724,.706,0],.004,6,.002))
    return a

def steering(k):
    a=[box('carbon',[1.162,.552,0],[.021,.061,.099]),box('void',[1.185,.565,0],[.004,.03,.061])]
    if k!=2:
        b=[tube('dark',[[1.166,.492,.076],[1.165,.499,.12],[1.164,.545,.135],
                         [1.166,.604,.115],[1.165,.608,.069]],.014,[6,4,3,12][k],guide=AFT)]
        if k!=1:
            b+=[box('yellow',[1.186,.539,.078],[.005,.006,.007]),box('red',[1.186,.581,.076],[.005,.006,.007])]
            if k==3:
                b+=[rod('silver',[1.184,.51,.051],[1.194,.51,.051],.012,12),
                    box('dark',[1.123,.54,.083],[.006,.052,.026])]
                for j in range(6):b.append(box('yellow' if j<3 else 'red',[1.188,.602,.006+j*.01],[.004,.003,.003]))
        a+=pair(b)
    return a

def lower(k):
    # Ground-effect tunnels, broad turned-up leading edge and contoured diffuser
    s=[[.353,.257,.099,.063,.062],[.495,.431,.218,.057,.049],[.575,.584,.348,.047,.042],
       [.675,.68,.372,.041,.038],[.799,.735,.35,.038,.035],[.986,.78,.251,.038,.035],
       [1.213,.795,.147,.038,.035],[1.553,.798,.094,.038,.035],[2.262,.797,.088,.038,.035],
       [2.845,.743,.111,.038,.035],[3.16,.681,.151,.041,.035],[3.21,.583,.169,.051,.035],
       [3.5,.548,.207,.084,.041],[3.829,.528,.271,.146,.065],[4.013,.485,.289,.186,.073]]
    ix=[range(15),[0,2,4,5,7,8,10,11,13,14],[0,3,7,10,11,14],range(15)][k]
    G=[];A=[]
    for x,w,h,b,m in smooth([s[j] for j in ix],4 if k==3 else 1):
        q=[[x,h+.004,0],[x,h,.25*w],[x,h,.64*w],[x,h-.014,.956*w],[x,h-.028,w],
           [x,b+.015,w],[x,b,w*.981],[x,b,w*.89],[x,h*.81,w*.85],[x,h*.84,w*.39],
           [x,m,.305*w],[x,m,0]]
        if k==1:q=[q[i] for i in (0,2,4,6,9,10,11)]
        if k==2:q=[q[i] for i in (0,4,6,11)]
        G.append(q)
    G=np.array(G);A.append(strip('carbon',G,UP,mid=True))
    A.extend([patch('void',G[0],FORE),patch('void',G[-1],AFT)])
    if k!=2:
        for u in ([.43,.611,.82,.997] if k!=1 else [.6,.997]):
            q=G[(G[:,0,0]>.51)&(G[:,0,0]<1.3)]
            base=np.c_[q[:,0,0]-.08*(1-u),q[:,0,1]*0+.053,q[:,:,2].max(1)*u]
            upper=base.copy();upper[:,1]=q[:,0,1]-.023;upper[:,2]*=.973
            A.append(grid('carbon',[base,upper],SIDE))
            A.append(grid('carbon',[upper,base],-np.array(SIDE)))
        # floor edge wing
        q=G[(G[:,0,0]>.9)&(G[:,0,0]<3.19)]
        ra=np.c_[q[:,0,0],np.interp(q[:,0,0],[.9,1.5,2.84,3.19],[.175,.091,.092,.138]),q[:,:,2].max(1)+.019]
        A.append(grid('carbon',[ra+[0,-.012,-.057],ra,ra+[0,.032,.008]],UP))
        if k!=1:
            for z in (.126,.325,.459):
                A.append(box('dark',[3.835,.153,z],[.187,.104,.006]))
            for i in range(3):
                x=1.273+i*.113
                A.append(patch('carbon',[[x,.095,.797],[x-.024,.164,.79],[x+.132,.096,.80]],SIDE))
    A=pair(A)
    A.extend([box('carbon',[3.536,.295,0],[.368,.193,.155]),box('carbon',[3.962,.255,0],[.254,.077,.079])])
    n=[16,9,5,44][k]
    A.append(rod('alloy',[3.65,.435,0],[4.074,.435,0],.076,n,.057))
    if k!=2:
        A.append(rod('dark',[4.078,.435,0],[4.071,.435,0],.054,n,.059))
    t=np.arange(n)*2*np.pi/n
    A.append(patch('void',np.c_[t*0+4.076,.435+.054*np.cos(t),.054*np.sin(t)],AFT))
    A.append(box('dark',[4.222,.26,0],[.014,.072,.061]))
    if k in (3,0):
        for y in np.linspace(.214,.306,5):
            for z in [-.033,0,.033]:
                A.append(patch('light_tail',[[4.237,y+dy,z+dz] for dy,dz in [(-.009,-.011),(.009,-.011),(.009,.011),(-.009,.011)]],AFT))
    else:A.append(box('light_tail',[4.237,.26,0],[.002,.058,.048]))
    return A
