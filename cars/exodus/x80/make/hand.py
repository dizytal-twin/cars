"""The car as objects one can alter by hand in Blender, and back again (notes.md says how).
  write(path, L0, wheels, info)      what the scripts made (LOD0) as parts.glb: objects by name, materials named after the role. Of what is the same on both sides there is the left one, and its mirror image shares its mesh: altered once, both change
  read(path)                         such a file -> { object: [parts] }, also after Blender has written it
  altered(objects, L)                the levels of the car with what was changed in them. An object nobody touched keeps the levels the scripts cut for it. Where points were only moved, the coarser levels go along; where triangles came or went they are made by Blender's Decimate"""
import json
import struct
import numpy as np
from scipy.spatial import cKDTree

# object -> what its parts are called in the scripts (the name says what it moves with, made/car.py piece) and which piece of their own they are
OBJECTS = dict(hood=('hood', None), fender=('fender', None), door_front=('doorF', None), door_rear=('doorR', None), side=('side', None), roof=('roof', None), windscreen=('shield', None), rear_window=('back', None), boot_lid=('lid', None), cowl=('cowl', None),
               bumper_front=('front', None), grille=('front', None), bumper_rear=('rear', None), headlamp=('front', 'lamp'), taillamp=('side', 'lamp'), taillamp_lid=('lid', 'lamp'), mirror=('doorF', 'mirror'), plate_front=('front', 'plate'), plate_rear=('rear', 'plate'),
               wipers=('wiper', None), fin=('fin', None), underneath=('under', None), cabin=('cabin', None), steering=('steering', None))
PANELS = ('hood', 'fender', 'door_front', 'door_rear', 'side', 'boot_lid', 'bumper_front', 'bumper_rear')  # their paint meets edge to edge: thinned one by one they would part
TWIN = '_mirrored'


def object_of(p):
    n, own = p['name'], p.get('piece')
    if own in ('lamp', 'mirror', 'plate'): return next(o for o, q in OBJECTS.items() if q == (n, own))
    if n == 'front': return 'bumper_front' if p['role'] in ('paint', 'trim') or p['P'][:, 1].max() < .30 else 'grille'
    return next((o for o, q in OBJECTS.items() if q == (n, None)), 'underneath')


def halves(L):
    """the parts of a level -> [(part, whether there is one like it on the right)], the left ones and those in the middle"""
    key = lambda p: (p['name'], p['role'], len(p['P']), round(float(np.abs(p['P'][:, 0]).sum()), 2)); twins = {key(p) for p in L if p.get('right')}; return [(p, key(p) in twins) for p in L if not p.get('right')]


# ---- the file
TYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; WIDE = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)


def write(path, L0, wheels, info, roles):
    B, J = bytearray(), dict(asset=dict(version='2.0', generator='parts of a car'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[]); known = {}

    def put(a, kind, target):
        B.extend(b'\0' * (-len(B) % 4)); J['bufferViews'].append(dict(buffer=0, byteOffset=len(B), byteLength=a.nbytes, target=target)); B.extend(a.tobytes()); d = dict(bufferView=len(J['bufferViews']) - 1, componentType=5126 if a.dtype.kind == 'f' else 5125, count=a.size if kind == 'SCALAR' else len(a), type=kind); d.update(dict(min=a.min(0).tolist(), max=a.max(0).tolist()) if kind == 'VEC3' and target == 34962 else {}); J['accessors'].append(d); return len(J['accessors']) - 1

    def material(r):
        if r not in known: c, rough, metal, _ = roles[r]; known[r] = len(J['materials']); J['materials'].append(dict(name=r, pbrMetallicRoughness=dict(baseColorFactor=[*c, .4 if r == 'glass' else 1], metallicFactor=metal, roughnessFactor=rough), **(dict(alphaMode='BLEND') if r == 'glass' else {})))
        return known[r]

    def mesh(name, parts):
        out = []
        for r in sorted({p['role'] for p in parts}):
            G = [p for p in parts if p['role'] == r]; k = np.cumsum([0] + [len(p['P']) for p in G]); A = dict(POSITION=put(np.concatenate([p['P'] for p in G]).astype('<f4'), 'VEC3', 34962), NORMAL=put(np.concatenate([p['N'] for p in G]).astype('<f4'), 'VEC3', 34962))
            if any(p.get('uv') is not None for p in G): A['TEXCOORD_0'] = put(np.concatenate([p['uv'] if p.get('uv') is not None else np.full((len(p['P']), 2), 9.) for p in G]).astype('<f4'), 'VEC2', 34962)
            out.append(dict(attributes=A, indices=put(np.concatenate([p['F'] + i for p, i in zip(G, k)]).ravel().astype('<u4'), 'SCALAR', 34963), material=material(r), mode=4))
        J['meshes'].append(dict(name=name, primitives=out)); return len(J['meshes']) - 1

    def node(**k): J['nodes'].append(k); J['scenes'][0]['nodes'].append(len(J['nodes']) - 1)
    groups = {}; [groups.setdefault((object_of(p), two), []).append(p) for p, two in halves(L0)]
    for (o, two), parts in sorted(groups.items(), key=lambda q: list(OBJECTS).index(q[0][0])):
        n = o if two or (o, True) not in groups else o + '_middle'; m = mesh(n, parts); node(name=n, mesh=m)
        if two: node(name=n + TWIN, mesh=m, scale=[-1, 1, 1])
    for e, n in (('F', 'wheel_front'), ('R', 'wheel_rear')): node(name=n, mesh=mesh(n, wheels[e][0]), translation=next(w['at'] for w in info['wheels'] if w['name'] == f'wheel_{e}L'))
    B.extend(b'\0' * (-len(B) % 4)); J['buffers'] = [dict(byteLength=len(B))]; j = json.dumps(J, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4); open(path, 'wb').write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(j) + len(B), len(j), 0x4E4F534A) + j + struct.pack('<II', len(B), 0x004E4942) + bytes(B)); return len(B)


def read(path):
    """{ object: [{ role, P, N, F, uv, right }] } in the frame of the car (a wheel: in its own)"""
    raw = open(path, 'rb').read(); n = struct.unpack_from('<I', raw, 12)[0]; J = json.loads(raw[20:20 + n]); B = raw[28 + n:]; out = {}

    def get(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(TYPES[a['componentType']]); w = WIDE[a['type']]; at = v.get('byteOffset', 0) + a.get('byteOffset', 0); step = v.get('byteStride') or t.itemsize * w
        x = np.ndarray((a['count'], w), t, B, at, (step, t.itemsize)); x = np.array(x); return x / np.iinfo(t).max if a.get('normalized') else x

    def matrix(q):
        if 'matrix' in q: return np.array(q['matrix'], float).reshape(4, 4).T
        x, y, z, w = q.get('rotation', (0, 0, 0, 1)); M = np.eye(4); M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(q.get('scale', (1, 1, 1)), float); M[:3, 3] = q.get('translation', (0, 0, 0)); return M

    def walk(i, M):
        q = J['nodes'][i]; M = M @ matrix(q); name = q.get('name', 'added')
        if 'mesh' in q:
            wheel = name.startswith('wheel_'); T = M.copy(); T[:3, 3] = 0 if wheel else T[:3, 3]; A = T[:3, :3]; flip = np.linalg.det(A) < 0; back = np.linalg.inv(A).T
            for p in J['meshes'][q['mesh']]['primitives']:
                a = p['attributes']; P = get(a['POSITION']).astype(float); F = get(p['indices']).reshape(-1, 3).astype(int) if 'indices' in p else np.arange(len(P)).reshape(-1, 3); N = get(a['NORMAL']).astype(float) @ back.T if 'NORMAL' in a else np.zeros_like(P)
                N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]; role = J['materials'][p['material']]['name'].split('.')[0] if 'material' in p else 'paint'
                out.setdefault(name, []).append(dict(role=role, P=P @ A.T + T[:3, 3], N=N, F=F[:, ::-1] if flip else F, right=TWIN in name or flip, **(dict(uv=get(a['TEXCOORD_0']).astype(float)) if 'TEXCOORD_0' in a else {})))
        for k in q.get('children', []): walk(k, M)
    for i in J['scenes'][J.get('scene', 0)]['nodes']: walk(i, np.eye(4))
    return out


# ---- back into the car
def same(A, B):
    """whether two lists of parts are one shape: Blender may have put its points in another order"""
    if sorted({p['role'] for p in A}) != sorted({p['role'] for p in B}) or sum(len(p['F']) for p in A) != sum(len(p['F']) for p in B): return False
    for r in {p['role'] for p in A}:
        a, b = (np.concatenate([p['P'][p['F']].mean(1) for p in L if p['role'] == r]) for L in (A, B)); c, d = (np.concatenate([p['P'] for p in L if p['role'] == r]) for L in (A, B))
        if len(a) != len(b) or max(cKDTree(q).query(p)[0].max() for p, q in ((a, b), (b, a), (c, d), (d, c))) > 2e-4: return False
    return True


def thinned(parts, many, weld=3e-4):
    """parts (any roles, any objects) thinned together to about `many` triangles: where they share an edge they go on sharing it"""
    import bpy
    k = np.cumsum([0] + [len(p['P']) for p in parts]); P = np.concatenate([p['P'] for p in parts]); F = np.concatenate([p['F'] + i for p, i in zip(parts, k)]); of = np.repeat(np.arange(len(parts)), [len(p['F']) for p in parts]); UV = np.concatenate([p['uv'] if p.get('uv') is not None else np.full((len(p['P']), 2), 9.) for p in parts])
    tree = cKDTree(P); one = np.arange(len(P))  # points that lie on one another become one
    for a, b in tree.query_pairs(weld): one[max(a, b)] = min(one[max(a, b)], one[min(a, b)])
    while (one != one[one]).any(): one = one[one]
    G = one[F]; ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2]); F, G, of = F[ok], G[ok], of[ok]; _, first = np.unique(np.sort(G, 1), axis=0, return_index=True); first.sort(); F, G, of = F[first], G[first], of[first]; used, G2 = np.unique(G, return_inverse=True)
    m = bpy.data.meshes.new('thin'); m.from_pydata(P[used].tolist(), [], G2.reshape(-1, 3).tolist()); [m.materials.append(bpy.data.materials.new(f'k{i}')) for i in range(len(parts))]; m.polygons.foreach_set('material_index', of.astype('i4')); m.polygons.foreach_set('use_smooth', np.ones(len(G), bool)); uv = m.uv_layers.new(name='far'); uv.data.foreach_set('uv', UV[F.ravel()].astype('f4').ravel()); o = bpy.data.objects.new('thin', m); bpy.context.scene.collection.objects.link(o)
    d = o.modifiers.new('fewer', 'DECIMATE'); d.ratio = min(1., many / len(G)); d.use_collapse_triangulate = True; e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); t = e.to_mesh(); t.calc_loop_triangles(); n = len(t.loop_triangles); read_ = lambda seq, key, w, dt: (lambda a: (seq.foreach_get(key, a), a.reshape(-1, w))[1])(np.zeros(len(seq) * w, dt))
    V = read_(t.vertices, 'co', 3, 'f4').astype(float); L = read_(t.loop_triangles, 'loops', 3, 'i4'); W = read_(t.loops, 'vertex_index', 1, 'i4')[:, 0]; S = read_(t.loop_triangles, 'material_index', 1, 'i4')[:, 0]; U = read_(t.uv_layers[0].data, 'uv', 2, 'f4').astype(float); T = W[L]; e.to_mesh_clear(); bpy.data.objects.remove(o); bpy.data.meshes.remove(m)
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = np.zeros_like(V); [np.add.at(N, T[:, i], f) for i in range(3)]; N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]; out = []
    for i, p in enumerate(parts):  # each of them back, with points of its own
        on = S == i
        if not on.any(): continue
        c = np.c_[T[on].ravel(), np.round(U[L[on].ravel()] * 1e4)]; _, first, back = np.unique(c, axis=0, return_index=True, return_inverse=True); v = T[on].ravel()[first]; out.append(dict({k: q for k, q in p.items() if k not in ('P', 'N', 'F', 'uv', 'tint', 'size')}, P=V[v], N=N[v], F=back.reshape(-1, 3), **(dict(uv=U[L[on].ravel()[first]]) if p.get('uv') is not None else {})))
    return out


def filed(L0):
    """level 0 as `write` lays it into the file: { object: { role: corners of its triangles (n, 3, 3), their directions } }"""
    G = {}; [G.setdefault((object_of(p), two), []).append(p) for p, two in halves(L0)]; out = {}
    for (o, two), parts in G.items():
        n = o if two or (o, True) not in G else o + '_middle'; out[n] = corners(parts)
        if two: out[n + TWIN] = {r: (P[:, ::-1] * [-1, 1, 1], N[:, ::-1] * [-1, 1, 1]) for r, (P, N) in out[n].items()}
    return out


def corners(parts): return {r: tuple(np.concatenate([p[k][p['F']] for p in parts if p['role'] == r]) for k in 'PN') for r in {p['role'] for p in parts}}


def moves(old, new):
    """what was only moved, bent or scaled still has the same triangles in the same order: { name: corners } twice -> where the points were, how far they went, how their directions turned. None if triangles came or went"""
    out = []
    for n, A in old.items():
        B = new.get(n)
        if B is None or set(A) != set(B): return None
        for r in A:
            (P, N), (Q, M) = A[r], B[r]
            if len(P) != len(Q): return None
            q, one = np.unique(P.reshape(-1, 3).round(5), axis=0, return_inverse=True); one = one.reshape(-1); at = np.zeros((len(q), 3)); at[one] = Q.reshape(-1, 3)
            if np.abs(at[one] - Q.reshape(-1, 3)).max() > .004: return None  # points that lay on one another went apart: not the same triangles
            out.append(np.concatenate([P, Q - P, M - N], 2).reshape(-1, 9))
    a = np.unique(np.concatenate(out).round(6), axis=0); return cKDTree(a[:, :3]), a[:, 3:6], a[:, 6:]


def carried(p, how):
    """a part of a coarser level (or bare points) taken along with the finest one"""
    tree, D, T = how; P = p['P'] if isinstance(p, dict) else p; d, k = tree.query(P, k=min(4, tree.n)); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1, keepdims=True); Q = P + (D[k] * w[..., None]).sum(1)
    if not isinstance(p, dict): return Q
    N = p['N'] + (T[k] * w[..., None]).sum(1); return dict(p, P=Q, N=N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None])


def altered(objects, L):
    """objects: what the file holds (read); L: the levels the scripts made, both sides -> (levels, the names of what was changed, what takes points of the outline along)"""
    base = lambda n: n.removesuffix(TWIN).removesuffix('_middle'); known = lambda n: next((o for o in sorted(OBJECTS, key=len, reverse=True) if base(n) == o or base(n).startswith(o + '_') or base(n).startswith(o + '.')), 'underneath'); G, extra = {}, {}
    for n, parts in objects.items():
        if n.startswith('wheel_'): continue
        o = known(n); name, own = OBJECTS[o]; mine = [dict(p, name=name, right=bool(p['right']), **(dict(piece=own) if own else {}), **(dict(seam=True) if p.get('uv') is not None and p['role'] == 'paint' else {})) for p in parts]; (G if base(n) == o else extra).setdefault(o, []).extend(mine)
    old = [{o: [p for p in A if object_of(p) == o] for o in OBJECTS} for A in L]; new = [o for o in OBJECTS if (G.get(o) or old[0][o]) and not same(G.get(o, []), old[0][o])]; more = [o for o in OBJECTS if o in extra]
    if not new and not more: return L, [], None
    was = filed(L[0]); now = {n: corners(q) for n, q in objects.items()}; how = {o: moves({n: c for n, c in was.items() if base(n) == o}, now) for o in new}
    count = lambda L_: sum(len(p['F']) for p in L_); out = [[p for o in OBJECTS for p in (G.get(o, []) if o in new else old[0][o]) + extra.get(o, [])]]; far = lambda p: dict(p, role='bright') if p['role'] == 'chrome' else p
    for k in (1, 2):
        A = []; painted = [o for o in new if o in PANELS and not how[o]]; metal = lambda o, p: bool(painted) and o in PANELS and p['role'] == 'paint'
        if painted: A += thinned([p for o in PANELS for p in (G.get(o, []) if o in new else old[0][o]) if p['role'] == 'paint'], sum(count([p for p in old[k][o] if p['role'] == 'paint']) for o in PANELS))  # the metal as one piece
        for o in OBJECTS:
            rest = [p for p in old[k][o] if not metal(o, p)]
            if o not in new: A += rest
            elif how[o]: A += [carried(p, how[o]) for p in rest]
            else: mine = [far(p) for p in G.get(o, []) if not metal(o, p)]; room = max(count(rest), 8 if k == 2 else 24); A += [] if not mine or not (rest or k == 1) else thinned(mine, room) if count(mine) > room else mine
            if o in extra: mine = [far(p) for p in extra[o]]; room = max(12, count(mine) // (3 if k == 1 else 12)); A += thinned(mine, room) if count(mine) > room else mine
        out.append(A)
    body = [how[o] for o in new if o in PANELS and how[o]]
    def outline(P):
        if not body: return P
        near = np.stack([h[0].query(P)[0] for h in body]); best = near.argmin(0); Q = P.copy()
        for i, h in enumerate(body): m = (best == i) & (near[i] < .08); Q[m] = carried(P[m], h) if m.any() else Q[m]
        return Q
    return out, new + [o + ' +' for o in more], outline


def wheels_of(objects, W):
    """the wheels of the file, where they were changed: from near and at LOD1 its own, far away the scripts' """
    out = dict(W); new = []
    for e, n in (('F', 'wheel_front'), ('R', 'wheel_rear')):
        L = next((q for k, q in objects.items() if k == n or k.startswith(n + '.')), None)
        if L is None or same(L, W[e][0]): continue
        near = [dict(p, name='wheel') for p in L]; how = moves({n: corners(W[e][0])}, {n: corners(L)}); out[e] = [near] + ([[carried(p, how) for p in q] for q in W[e][1:]] if how else [thinned(near, 420), W[e][2]]); new.append(n)
    return out, new
