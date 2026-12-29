"""A set of slotted wings for the single seater, in the car's build frame.

Station positions are in metres. Each section's chord line runs from the nose
to the trailing edge. Open the separate DRS group around HINGE, AXIS.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from geom import grid, patch, rod, box, pair, path, tube, unit

HINGE = (4.338, .903, 0.)
AXIS = (0, 0, -1)
OPEN = .422
UP, LEFT = (0,1,0), (0,0,1)

# Leading edge and the four successive slot edges, in plan and elevation.
# Dipped middle, loaded inboard sections and a strong twist off the tyre.
_FRONT = np.array([
#   z    main x   y      red x y      mid x  y     aft x  y     exit x y
[.000, -1.221,.087, -1.048,.130, -.888,.175, -.825,.217, -.783,.254],
[.075, -1.209,.090, -1.033,.133, -.869,.180, -.813,.219, -.770,.255],
[.146, -1.184,.104, -1.005,.145, -.829,.194, -.762,.231, -.720,.264],
[.240, -1.145,.130,  -.949,.164, -.767,.208, -.685,.249, -.628,.283],
[.372, -1.102,.147,  -.867,.178, -.699,.220, -.601,.265, -.545,.299],
[.500, -1.048,.158,  -.794,.189, -.629,.241, -.526,.289, -.468,.322],
[.570, -1.022,.163,  -.757,.196, -.597,.249, -.485,.294, -.435,.326],
[.695,  -.971,.169,  -.703,.201, -.538,.247, -.442,.287, -.389,.310],
[.800,  -.931,.168,  -.672,.190, -.513,.231, -.420,.263, -.371,.282],
[.878,  -.901,.165,  -.649,.186, -.507,.225, -.416,.253, -.376,.270],
[.923,  -.883,.167,  -.647,.187, -.514,.220, -.428,.241, -.394,.250],
[.947,  -.871,.174,  -.645,.191, -.521,.222, -.431,.235, -.399,.246],
[.961,  -.860,.193,  -.644,.206, -.519,.235, -.432,.246, -.401,.255],
[.967,  -.854,.222,  -.643,.248, -.518,.273, -.437,.278, -.405,.287],
])
_front = PchipInterpolator(_FRONT[:,0], _FRONT[:,1:])


def _segment(i, z):
    line = _front(z).reshape(5,2)
    # Overlap the trailing edge of the previous foil; leave a daylight slot.
    a = line[i] + [(-.0, -.019, -.017, -.013)[i], (0,.018,.015,.014)[i]]
    b = line[i+1].copy()
    if i==1:
        # Nest the leading edge into the underside of the monocoque.
        a[1]+=.007*np.exp(-(z/.123)**2)
        b[1]+=.004*np.exp(-(z/.123)**2)
    dz = (1.0 - max(0., (z-.78)/.22)*.41)
    return a, b, (.016,.011,.008,.006)[i]*dz, (.016,.013,.009,.007)[i]*dz


def _sample(section, t, side):
    """Inverted, cambered section with round nose and sharp trailing edge."""
    a,b,h,c = section
    # Maximum half-depth at one quarter chord.
    x,y = a + (b-a)*t
    y += (side*h*(3.0792*np.sqrt(t)*(1-t)) - c*(4*t*(1-t)))
    return x,y


def _foil(role, sections, knots, cap=False, fit=None):
    """Build the entire closed chord loop so normals turn around the nose.

    Split the trailing edge vertex to keep its bevel sharp. Span stations are
    traversed in increasing z, irrespective of which half of the wing is built.
    """
    u = [(-1,t) for t in knots[::-1]] + [(1,t) for t in knots[1:]]
    g=np.array([[(*_sample(section,t,s),z) for s,t in u] for z,section in sections])
    if fit: fit(g)
    skin=grid(role,g)
    if g[0,0,2]==0:
        skin['N'][:len(u),2]=0
        skin['N']=unit(skin['N'])
    # Aft-going chord on the upper side: +span cross +chord = +up.
    result=[skin]
    if cap:
        end=g[0 if fit else -1]
        m=len(knots)
        result.append(grid(role,[end[m-1::-1],end[m-1:]],(0,0,-1) if fit else LEFT))
    return result


def _ribbon(role, rows, out):
    """Thin rigid doubler or vertical vane, visible from both faces."""
    q=grid(role,rows,out)
    return [q, dict(q,N=-q['N'],F=q['F'][:,::-1])]


def _wingtip(k):
    # Outside of the front endplate. Sweep the lip ahead of the main spar.
    hi = k == 3
    plan=np.array([[-.862,.203,.203],[-.842,.172,.239],[-.786,.164,.297],
                   [-.727,.165,.342],[-.653,.167,.377],[-.533,.171,.404],
                   [-.448,.173,.414],[-.398,.175,.415]])
    xx=plan[[0,2,4,7] if k==2 else ([0,1,3,5,7] if k==1 else slice(None)),0]
    if hi: xx=np.unique(np.r_[xx, np.linspace(-.859,-.398,11)])
    edges=PchipInterpolator(plan[:,0],plan[:,1:])
    def point(x,y,d=0):
        return np.array([x,y,.969-.006*((x+.614)/.28)**2-.003*(y-.29)+d])
    def tip(x,t,d=0):
        lo,up=edges(x)
        return point(x,lo+(up-lo)*t,d)
    result=[]
    # The narrow lower plinth is bare carbon. The inside is bare throughout.
    for role,lo,up in [('carbon',0,.245),('red',.245,1)]:
        result.append(grid(role,[[tip(x,t) for t in (lo,up)] for x in xx],LEFT))
    result.append(grid('carbon',[[tip(x,t,-.006) for t in (0,1)] for x in xx],(0,0,-1)))
    if k!=2:
        for t,normal in [(0,(0,-1,0)),(1,UP)]:
            result.append(grid('carbon',[[tip(x,t,d) for d in (0,-.006)] for x in xx],normal))
        result.append(patch('carbon',[tip(xx[-1],t,d) for d,t in
                           [(0,0),(0,1),(-.006,1),(-.006,0)]],(1,0,0)))
        # Outwash flick on the outer face. The tip never exceeds 1 metre.
        curve=[[-.786,.236,.012],[-.721,.242,.026],[-.601,.253,.029],
               [-.498,.271,.027],[-.404,.308,.007]]
        tab=path(curve,13) if hi else np.array(curve)
        result+=_ribbon('carbon',[[point(x,y,-.001),point(x,y+.013,d)] for x,y,d in tab],UP)
        # Fine continuation of the paint scheme on the vanes.
        for role,a,b in [('yellow',.265,.309),('white',.328,.381)]:
            result.append(grid(role,[[tip(x,t,.0028) for t in [a,b]] for x in xx[2:]],LEFT))
        if hi:
            result.append(tube('dark',[point(x,y+.013,d) for x,y,d in tab],.00175,5))
    return result


def front_wing(k):
    hi = k==3
    zs = [[0,.09,.18,.31,.52,.69,.813,.917,.951,.967],
          [0,.169,.33,.568,.81,.925,.967],
          [0,.245,.58,.917,.967],
          np.unique(np.r_[_FRONT[:,0], np.linspace(0,.92,19)])][k]
    knots = [[0,.205,.605,1],[0,.29,1],[0,.29,1],[0,.024,.104,.21,.38,.58,.79,.926,1]][k]
    result=[]
    for i,role in enumerate(['carbon','red','carbon','carbon']):
        if k==2 and i==2: continue
        span=[z for z in zs if i<2 or z>.085]
        if i>=2 and k!=0: span=[.094]+[z for z in span if z>.1]
        sections=[(z,_segment(i,z)) for z in span]
        if k==2 and i==3:
            sections=[(z,(_segment(2,z)[0],*sec[1:])) for z,sec in sections]
        result+=_foil(role,sections,knots)
    # Pin line under the nose. Offset by interpolating the actual faces to
    # keep the narrow bands over the chord at every tessellation level.
    if k!=2:
        def foilpoint(i,z,t,dy=0):
            section=_segment(i,z)
            x=[_sample(section,u,1) for u in knots]
            return np.array([*(np.interp(t,knots,data) for data in zip(*x)),z])+[0,dy,0]
        for role,lo,up in [('yellow',.05,.083),('white',.092,.11)]:
            if k==1 and role=='white': continue
            result.append(grid(role,[[foilpoint(0,z,u,.0026) for u in (lo,up)] for z in zs],UP))
        # Slotted struts are independent of the vanes, with captive bolts in
        # the display mesh. The innermost pair ties the black plane to the nose.
        for i,span in enumerate([[.102,.525,.781],[.212,.499,.832],[.213,.391,.695,.822]]):
            if k==1 and i: continue
            for z in span:
                thick=.003 if hi else .004
                # Start inside each foil, not in the clear air between them.
                central=i==0 and z<.2
                a=foilpoint(i,z,.782 if central else .882,-.003)
                b=foilpoint(i+1,z+(.009 if central else .002),.112,.001)
                result.append(rod('silver',a,b,thick,7 if hi else 3))
                if hi:
                    result.extend([box('dark',b,[.013,.0016,.010]),
                                   rod('silver',b,np.array(b)+[0,.003,0],.0048,7)])
            if i>0 and k!=1:
                result.append(grid('silver',[[foilpoint(i,z,t,.0017) for t in knots] for z in [.209,.215]],UP))
        if hi:
            # Adjustable split at the outboard chord with a return lip.
            for i in (1,2,3):
                result.append(grid('dark',[[foilpoint(i,z,t,.0015) for t in knots] for z in [.828,.836]],UP))
                result.append(tube('carbon',[foilpoint(i,z,.997) for z in zs[2:]],.0015,5,(1,0,0)))
    return pair(result+_wingtip(k))

# Rear endplates taper in plan below the rain lights. A swept crook above
# them carries the bearings; it is part of the car and never rotates.
_PANEL = np.array([
# height     LE       TE    halfspan
 [.225,    3.987,   4.132, .474],
 [.306,    3.958,   4.164, .481],
 [.395,    3.944,   4.289, .495],
 [.483,    3.936,   4.310, .517],
 [.580,    3.914,   4.334, .555],
 [.661,    3.875,   4.359, .589],
 [.714,    3.855,   4.378, .603],
 [.756,    3.863,   4.390, .606],
 [.782,    3.977,   4.395, .606],
 [.815,    4.177,   4.381, .606],
 [.863,    4.238,   4.366, .604],
 [.913,    4.309,   4.352, .601],
])
_panel=PchipInterpolator(_PANEL[:,0],_PANEL[:,1:])


def _rear_panel(k):
    hi = k==3
    def edge(y,t,d=0):
        le,te,z = _panel(y)
        return np.array([le+(te-le)*t, y, z+d])
    h=_PANEL[:,0]
    if k==2: h=h[[0,2,5,7,9,11]]
    if k==1: h=h[[0,1,2,3,5,7,8,9,11]]
    if hi: h=np.unique(np.r_[h,(h[:-1]+h[1:])/2])
    result=[]
    for a,b,role in [(.225,.661,'carbon'),(.661,.756,'red'),(.756,.913,'carbon')]:
        height=h[(h>=a)&(h<=b)]
        result.append(grid(role,[[edge(y,t) for t in (0,1)] for y in height],LEFT))
    result.append(grid('carbon',[[edge(y,t,-.010) for t in (0,1)] for y in h],(0,0,-1)))
    if k!=2:
        for t,s in [(0,-1),(1,1)]:
            result.append(grid('dark',[[edge(y,t,d) for d in (0,-.010)] for y in h],(s,0,0)))
        # Bearing bosses in the vertical cheek and a small chordwise teardrop.
        result.append(rod('dark',[4.338,.903,.562],[4.338,.903,.609],.012,12 if hi else 5))
        if hi:
            result.append(rod('silver',[4.338,.903,.609],[4.338,.903,.612],.007,8))
            result.append(patch('silver',[(4.338+.007*np.cos(t),.903+.007*np.sin(t),.612)
                                          for t in np.arange(8)*np.pi/4],LEFT))
        lip=[.673,.714,.746] if k!=1 else [.673,.746]
        result.append(grid('white',[[edge(y,t,.0016) for y in lip] for t in (.922,.941)],LEFT))
        result.append(grid('yellow',[[edge(y,t,.0016) for y in lip] for t in (.951,.968)],LEFT))
    # Separate LED cells in the showcase mesh. At race distances the array
    # reads as one luminous bar aligned to the trailing edge.
    def back(y,d):
        return edge(y,1,d)+[.0049,0,0]
    if hi:
        for y in np.linspace(.493,.680,17):
            result.append(grid('light_tail',[[back(y+offset,d) for d in (-.009,-.001)]
                                              for offset in (-.0044,.0044)],(1,0,0)))
    else:
        result.append(grid('light_tail',[[back(y,d) for d in (-.013,.003)]
                                          for y in [.492,.58,.681]],(1,0,0)))
    return result


# The rear mainplane and its independent rotating element are spoon-shaped.
# Their roots are lower than the outboard shoulders. The red mainplane rolls
# into the cheeks while the carbon flap finishes inside each bearing.
def _fit_to_cheeks(g):
    # Vary the last span station over the chord to meet the canted cheek
    # between its two skins. This prevents lifting surfaces sticking out.
    tip=g[-1]
    le,te,z=_panel(tip[:,1]).T
    tip[:,0]=np.clip(tip[:,0],le+.002,te-.002)
    tip[:,2]=z-.005
    if len(g)>2:
        for i in range(len(g)-2,0,-1):
            g[i,:,2]=np.minimum(g[i,:,2],g[i+1,:,2]-.002)


_rise=PchipInterpolator([0,.235,.38,.475,.525,.565,.586,.597,.602],
                        [0,.010,.028,.048,.053,.050,.041,.019,-.012])


def _main(z):
    shape=_rise(z)
    a=np.array([3.853+.019*(1-1.85*z)**2,.699+shape])
    b=np.array([4.182+.024*(z/.6)**3,.784+shape*.48])
    return a,b,.0215,.025


def _flap(z):
    a=np.array([4.157+.012*(z/.57)**3, .801+.025*(z/.57)**2])
    b=np.array([4.350,.923-.007*np.exp(-(z/.065)**2)])
    return a,b,.012,.007


def _trim_rear(span,knots,hi):
    """Concentric hairpins following the red mainplane's pressure surface."""
    result=[]
    def pt(z,t):
        zz=[_sample(_main(z),u,1) for u in knots]
        x,y=[np.interp(t,knots,data) for data in zip(*zz)]
        return np.array([x,y+.0045,z])
    for role,t0,t1,z0,z1 in [('yellow',.174,.220,.499,.515),('white',.269,.319,.468,.485)]:
        span_in=[z for z in span if z < z0-.026]
        line=[[pt(z,t0),pt(z,t1)] for z in span_in]
        theta=np.linspace(0,np.pi/2,8 if hi else 3)
        for a in theta:
            line.append([pt(z0-.026+(.026+z-z0)*np.sin(a), t1+.081-(.081+t1-t)*np.cos(a))
                         for z,t in [(z1,t0),(z0,t1)]])
        for t in knots[1:-1]:
            if t>t1+.11: line.append([pt(z1,t),pt(z0,t)])
        line.append([pt(z1,.982),pt(z0,.982)])
        result.append(grid(role,line,UP))
    return result


def _beams(k):
    hi=k==3
    span=[[.063,.135,.315,.454,.510],[.063,.26,.510],[.063,.510],
          [.063,.091,.134,.236,.360,.452,.480,.510]][k]
    knots=[[0,.24,1],[0,.32,1],[0,.32,1],[0,.05,.21,.42,.68,.89,1]][k]
    result=[]
    for i in range(1 if k==2 else 2):
        def section(z):
            # The pair of lower wings flanks the centre exhaust and rain light.
            opening=np.exp(-((z-.065)/.062)**2)
            root=.336+.032*opening+.044*(z/.51)**2
            if i==0:
                return np.array([4.001,root]),np.array([4.172,root+.053]),.010,.015
            return np.array([4.148,root+.069]),np.array([4.273,root+.108]),.007,.009
        result+=_foil('carbon',[(z,section(z)) for z in span],knots,hi,fit=_fit_to_cheeks)
        if hi:
            lip=np.array([[*section(z)[1],z] for z in span]); lip[-1,2]=_panel(lip[-1,1])[2]-.005
            result.append(tube('dark',lip,.0017,5,(1,0,0)))
    return result


def _supports(k):
    # Twin legs flank the exhaust before converging to a swan neck.
    # Stations sweep around a tight U-turn to keep the pressure face clear.
    # Each section is defined by the outer and inner profile points, followed
    # by the offset from the vehicle centre plane.
    sections=[[3.767,.328,4.002,.328,.078],
              [3.793,.432,3.977,.432,.085],
              [3.823,.529,3.962,.529,.083],
              [3.822,.589,3.943,.589,.055],
              [3.789,.642,3.893,.639,.012],
              [3.775,.708,3.845,.663,.010],
              [3.801,.747,3.854,.688,.010],
              [3.890,.730,3.894,.687,.010],
              [3.984,.696,3.973,.680,.010]]
    if k==2: sections=[sections[i] for i in [0,2,4,6]]
    if k==1: sections=[sections[i] for i in [0,2,4,5,6,8]]
    # Centre spar forms a closed streamlined section around each rail.
    out=[]
    profile=[(0,0),(.35,-.011),(1,0),(.35,.011)]
    if k==3: profile=[(0,0),(.09,-.009),(.26,-.012),(.64,-.007),(1,0),(.64,.007),(.26,.012),(.09,.009)]
    for a,y,b,w,z in sections:
        out.append([[a+(b-a)*t,y+(w-y)*t,z+d] for t,d in profile])
    return [grid('carbon',out,lambda p:p-np.repeat(np.mean(out,axis=1),len(profile),axis=0),across=True)]


def _actuator(k):
    if k==2: return []
    # Hydraulic fairing on the fixed spar; the thin linkage spans the gap.
    C=[[3.833,.724,0],[3.865,.752,0],[3.957,.778,0],[4.052,.803,0],[4.102,.821,0]]
    n=(6,4,0,12)[k]
    result=[tube('dark',C,[.017,.029,.020,.014,.006],n,oval=.63),
            rod('silver',C[-1],[4.162,.805,0],.0038,n)]
    if k==3:
        result.append(rod('carbon',[4.152,.815,-.009],[4.152,.815,.009],.0065,9))
    return result


def rear_wing(k):
    hi=k==3
    span=[[0,.17,.35,.475,.525,.568,.59,.602],[0,.315,.46,.56,.602],
          [0,.47,.602],np.r_[np.linspace(0,.475,10),.50,.525,.547,.565,.578,.586,.592,.597,.602]][k]
    fspan=[[0,.064,.275,.464,.573],[0,.23,.48,.573],[0,.573],
           [0,.019,.043,.073,.115,.19,.27,.365,.44,.50,.54,.573]][k]
    knots=[[0,.19,.50,.78,1],[0,.23,.68,1],[0,.35,1],
           [0,.021,.065,.128,.178,.26,.344,.427,.514,.618,.744,.858,.932,1]][k]
    fixed=_foil('red',[(z,_main(z)) for z in span],knots,fit=_fit_to_cheeks)
    # The double line is inset from both ends of the stationary rear foil.
    if k!=2: fixed+=_trim_rear(span,knots,hi)
    fixed+=_rear_panel(k)+_beams(k)+_supports(k)
    flap=_foil('carbon',[(z,_flap(z)) for z in fspan],knots,True)
    if k!=2:
        # Pivot cheek sits just inside the endplate and carries the shaft.
        flap+=_ribbon('dark', [[[4.308,.891,.574],[4.317,.885,.574]],
                               [[4.346,.920,.574],[4.350,.900,.574]]], LEFT)
        # Fine red gurney at the back edge. Rotates with the flap.
        flap+=_ribbon('red',[[[*_flap(z)[1],z],[*(_flap(z)[1]+[.002,.009]),z]] for z in fspan],(1,0,0))
    return pair(fixed)+_actuator(k),pair(flap)


def wings(k):
    fixed,flap=rear_wing(k)
    return front_wing(k)+fixed,flap
