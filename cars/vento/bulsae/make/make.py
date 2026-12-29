"""Build from this folder in dizytal-twin/cars. No downloads or input art."""
from pathlib import Path
import sys, json
from collections import defaultdict
from geom import *
import body, rolling, aero
HERE=Path(__file__).resolve().parent
MADE=next(p/'domains/vehicles/_module/pipeline/made' for p in HERE.parents if (p/'domains').is_dir())
sys.path.insert(0,str(MADE))
import glb
KEY='made-vento-bulsae'
BY='YunhoKim21'
LIC='CC-BY-4.0'
MID=1.5875
glb.ROLE.update(red=((.707,.006,.016),.32,.24,1),carbon=((.021,.022,.026),.35,.41,.55),
                white=((.95,.942,.878),.29,.11,.6),yellow=((1,.64,.005),.32,.16,.8),
                tyre=((.021,.02,.021),.8,0,0),light_tail=((.59,.005,.007),.18,.18,1),
                dark=((.009,.009,.012),.51,.1,.3),void=((.002,.002,.003),.94,0,0))
for c in ['red','carbon','white','yellow']:glb.AS[c]='trim'
def game(P):
    return np.asarray(P)[...,[2,1,0]]*[1,1,-1]
def at(q):
    return np.round(game(q)+[0,0,MID],6).tolist()
# Tuned for the game. Shared driving values with the first Bulsae.
drive=dict(powerKw=735,torqueNm=680,redline=13500,idle=1500,gears=[4.8,3.65,2.94,2.48,2.16,1.93,1.74,1.58],
           reverse=10,final=3.3,drag=.98,frontShare=.45,centre=[0,.23,-.3925],
           down=dict(area=3.4,front=.44),grip=dict(dry=1.65,loose=.5),
           motor=dict(cylinders=6,bank=90,litres=1.6,turbo=True,pipe=1.05,tail=.29,intake=.34,open=.95))
joint=dict(name='flap',at=at([4.338,.903,0]),axis=[-1,0,0],limits=[0,.422],speed=2.4,by={'hand':'drs'},
           gives={'drag':[[0,0],[.422,-.10]],'down':[[0,0],[.422,-.48]]})
steer=dict(at=at([1.162,.552,0]),rest=[0,0,0,1],axis=[0,0,1],radius=.149)
lamp=dict(name='tail',colour=[1,.035,.02],power=[4.2,4.6],
          by=[dict(of='tail',table=[[0,0],[1,.22]]),dict(of='brake',table=[[0,0],[1,1]])],
          glare=[dict(at=at(p),to=[0,0,-1],cd=70) for p in [[4.237,.26,0],[4.341,.587,.558],[4.341,.587,-.558]]])
wheels=[]
for h,x,u,w in [('F',0,.845,.305),('R',3.6,.795,.405)]:
    for j in 'LR':
        wheels.append(dict(name='wheel_'+h+j,at=at([x,.36,u if j=='L' else -u]),radius=.36,width=w,
             steer=h=='F',drive=h=='R',right=j=='R',look='wheel_'+h+'L',brake=3 if h=='F' else 2.64,
             spring=dict(hz=4.5,damping=.66,rises=.13)))
info=dict(kind=KEY,size=dict(length=5.625,width=2,height=.963,mirrors=2),wheelbase=3.6,track=[1.69,1.59],
    box=dict(centre=[0,.502,0],half=[1,.46,2.8125]),mass=798,drive='rear',steer=22,wheels=wheels,doors=[],
    seats=[dict(name='driver',side='centre',hip=at([1.44,.265,0]),floor=.088,feet={'l':at([.524,.284,.08]),'r':at([.524,.284,-.08])})],
    steering=steer,joints=[joint],controls=[dict(name='drs',says='DRS',kind='switch')],lights=[lamp],
    pieces=[dict(name=p) for p in ['shell','bumper_F','bumper_R']+[w['name'] for w in wheels]],driving=drive)
def group(items,pivot=(0,0,0),pieces=True):
    bins=defaultdict(list)
    for j,L in enumerate(items):
        for q in L:bins[q['role']].append((j,q))
    out=[]
    for r,lst in bins.items():
        P=[];N=[];F=[];ix=0;J=[]
        for j,q in lst:
            if not len(q['F']): continue
            verts,f=np.unique(q['F'].ravel(),return_inverse=True)
            P.append(q['P'][verts]);N.append(q['N'][verts]);F.append(f.reshape(-1,3)+ix);ix+=len(verts)
            if J and J[-1][0]==j:J[-1][1]+=len(f)//3
            else:J.append([j,len(f)//3])
        if P:
            out.append(dict(role=r,P=game(np.vstack(P))+[0,0,MID]-pivot,N=game(np.vstack(N)),F=np.vstack(F),pieces=J if pieces else None))
    return out
def named(k):
    back,flap=aero.rear_wing(k)
    return dict(monocoque=body.tub(k), sidepods=body.pods(k), airbox=body.cover(k),
           floor=body.lower(k), cockpit=body.cabin(k), suspension=rolling.suspension(k),
           front_wing=aero.front_wing(k), rear_wing=back, flap=flap, steering=body.steering(k),
           wheel_FL=rolling.wheel('F',k), wheel_RL=rolling.wheel('R',k))

def right(parts):
    flip=np.array([-1,1,-1])
    return [dict(q,P=q['P']*flip,N=q['N']*flip) for q in parts]

def placed(L,w):
    d=np.array(w['at'])-[0,0,MID]
    return [dict(q,P=q['P']+np.array([-d[2],d[1],d[0]])) for q in L]

def editable(parts):
    shapes={name:group([L],pieces=False) for name,L in parts.items() if not name.startswith('wheel')}
    for w in wheels:
        shape=parts[w['look']]
        shapes[w['name']]=group([placed(right(shape) if w['right'] else shape,w)],pieces=False)
    return shapes

def write_parts(filename):
    f=glb.File(BY,LIC)
    for key,L in editable(named(3)).items():
        f.J['scenes'][0]['nodes'].append(f.node(name=key,mesh=f.mesh(key,L)))
    f.J.pop('extensionsUsed')
    f.write(str(filename))

def edits():
    """Read hand edits in world coordinates. Both sides share each axle's wheel."""
    import alter
    start=editable(named(3)); now=alter.read(HERE/'parts.glb')
    change=alter.Changes(start,now)
    if change.gone or change.new:raise ValueError('Keep object names: '+str((change.gone,change.new)))
    for key in set(change.moved)|set(change.anew):
        if key in ('wheel_FR','wheel_RR'):raise ValueError('Edit the left wheel only: '+key)
        if any(q['role'] not in glb.ROLE for q in now[key]):raise ValueError('Unknown material on '+key)
    def apply(L,k):
        if not (change.moved or change.anew):return L
        before=editable(L)
        for key in set(change.moved)|set(change.anew):
            new=now[key] if k==3 else change.level(key,before[key],now[key])
            pivot=next((w['at'] for w in wheels if w['name']==key),[0,0,MID])
            inv=lambda a:a[:,[2,1,0]]*[-1,1,1]
            L[key]=[dict(role=q['role'],P=inv(q['P']-pivot),N=inv(q['N']),F=q['F']) for q in new]
        return L
    return apply

apply_edits=None
def built(k):
    items=named(k)
    if apply_edits:items=apply_edits(items,k)
    main=[q for name in ('monocoque','sidepods','airbox','floor','cockpit','suspension') for q in items[name]]
    nose,back,flap,stick=(items[key] for key in ('front_wing','rear_wing','flap','steering'))
    W={w['look']:items[w['look']] for w in wheels if not w['right']}
    if k==2:
        fixed=[main+stick,nose,back+flap]
        for w in wheels:
            wparts=W[w['look']]
            fixed.append(placed(right(wparts) if w['right'] else wparts,w))
        return group(fixed)
    return (group([main,nose,back]),group([[],[],flap],joint['at']),group([stick],steer['at']),
            {key:group([val],[0,0,MID],False) for key,val in W.items()})
def distant():
    # Very distant, flat-colour silhouette. The sides of the tyres are pentagons.
    A=[]
    for w in wheels:
        x,y,z=w['at'];d=w['width']/2;t=np.arange(5)*np.pi*.4
        a,b=[np.c_[t*0+x+k,y+.36*np.cos(t),z+.36*np.sin(t)] for k in [-d,d]]
        A.extend([grid('tyre',[a,b],lambda p:p-[x,y,z],across=True),patch('dark',a,[-1,0,0]),patch('dark',b,[1,0,0])])
    G=[]
    for z,w,h in [(-2.38,.204,.426),(-1.02,.664,.665),(-.29,.725,.931),(.89,.241,.642),(2.66,.116,.232)]:
        G.append([[-w,.051,z],[w,.051,z],[0,h,z]])
    G=np.array(G)
    for a,b,role,normal in [(0,1,'carbon',[0,-1,0]),(1,2,'red',[1,0,0]),(2,0,'red',[-1,0,0])]:
        A.append(grid(role,G[:,[a,b]],normal))
    A+=[patch('carbon',G[0],[0,0,-1]),patch('red',G[-1],[0,0,1])]
    for w,z,y,bz,by in [(1,2.175,.301,2.787,.079),(.552,-2.763,.93,-2.308,.695)]:
        t=[[-w,y,z],[-w,by,bz],[w,by,bz],[w,y,z]]
        for sign in [1]:A.append(patch('carbon',t,[0,sign,0]))
        for x in [-w,w]: A.append(patch('red',[[x,y,z],[x,by,bz],[x,.04 if y<.7 else .39,z]],[x,0,0]))
    A+=[patch('carbon',[[-.4,.08,-2.15],[.4,.08,-2.15],[0,.8,-2.5]],[0,0,-1]),
        patch('red',[[-.26,.755,.113],[.26,.755,.113],[0,.591,.733]],[0,1,0])]
    T=np.vstack([q['P'][q['F']] for q in A]); n=unit(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]))
    tint=np.vstack([np.tile([*glb.ROLE[q['role']][0],0],(len(q['F'])*3,1)) for q in A])
    return [dict(role='far',P=T.reshape(-1,3),N=n.repeat(3,0),F=np.arange(len(T)*3).reshape(-1,3),far=tint)]
def save(folder,detail=False):
    levels,flap,stick,W=zip(*(built(k) for k in ([3] if detail else [0,1])))
    target=folder/'bulsae.glb';where=folder/'bulsae.json'
    meta=dict(info)
    if not detail and where.is_file():
        old=json.loads(where.read_text())
        if old.get('driving')==drive:meta.update({k:old[k] for k in ('engine','levels') if k in old})
    print(glb.save(str(target),KEY,list(levels)+([] if detail else [built(2),distant()]),meta,
        {key:[val[key] for val in W] for key in W[0]},moving=[dict(joint,levels=flap),dict(steer,name='steering',levels=stick)],by=BY,licence=LIC))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('detail',nargs='?',type=Path,help='Output folder for standalone, high-detail GLB')
    parser.add_argument('--edit',action='store_true',help='Use manual edits in parts.glb')
    parser.add_argument('--parts',action='store_true',help='Generate a new editable copy only')
    args=parser.parse_args()
    if args.parts:
        dst=HERE/'parts.glb'
        if dst.exists():raise SystemExit('Move the existing parts.glb aside to keep any manual edits.')
        write_parts(dst)
    else:
        if args.edit:apply_edits=edits()
        save(args.detail if args.detail else HERE.parent,bool(args.detail))
