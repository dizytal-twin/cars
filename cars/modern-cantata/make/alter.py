"""The car as a file to be changed by hand, and back. make.py writes make/parts.glb: every part under its own name, as it is from near by, the left half of what there is on both sides. Whoever changes it (in Blender, say) exports it over the same file and runs make.py again.
  write(path, objects, looks, other)       objects: { name: [parts] } in the frame of the file (metres, y up, z forward, x left); looks: role -> colour, roughness, metal; other: parts of the other half, only to be looked at
  read(path)                               -> { name: [parts] }
  Changes(before, after)                   what was changed, taken away or added; .level(name, parts, k): the same change on a coarser level of the part
What was only pushed about keeps its triangles: the coarser levels are then pushed the same way. What was built anew is thinned out to the number of triangles the coarser level had."""
import json
import re
import struct
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

OTHER, HALF = 'other_side_only_to_look_at', '_half'
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def write(path, objects, looks, other):
    J = dict(asset=dict(version='2.0', generator='make/alter.py'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[]); B = bytearray(); mats = {}

    def put(a, kind, target):
        a = np.ascontiguousarray(a); B.extend(b'\0' * (-len(B) % 4)); J['bufferViews'].append(dict(buffer=0, byteOffset=len(B), byteLength=a.nbytes, target=target)); B.extend(a.tobytes()); J['accessors'].append(dict(bufferView=len(J['bufferViews']) - 1, componentType=5126 if a.dtype == np.float32 else 5125, count=len(a), type=kind, **(dict(min=a.min(0).tolist(), max=a.max(0).tolist()) if kind == 'VEC3' and target == 34962 else {}))); return len(J['accessors']) - 1

    def material(role):
        if role not in mats: c, rough, metal = looks(role); mats[role] = len(J['materials']); J['materials'].append(dict(name=role, pbrMetallicRoughness=dict(baseColorFactor=[*c, .45 if role == 'glass' else 1], roughnessFactor=rough, metallicFactor=metal), **(dict(alphaMode='BLEND') if role == 'glass' else {})))
        return mats[role]
    for name, L in [*objects.items(), (OTHER, other)]:
        prims = []
        for role in dict.fromkeys(p['role'] for p in L):
            Q = [p for p in L if p['role'] == role]; n = np.cumsum([0] + [len(p['P']) for p in Q]); at = dict(POSITION=put(np.concatenate([p['P'] for p in Q]).astype(np.float32), 'VEC3', 34962), NORMAL=put(unit(np.concatenate([p['N'] for p in Q])).astype(np.float32), 'VEC3', 34962))
            if all(p.get('uv') is not None for p in Q): at['TEXCOORD_0'] = put(np.concatenate([p['uv'] for p in Q]).astype(np.float32), 'VEC2', 34962)
            prims.append(dict(attributes=at, indices=put(np.concatenate([p['F'] + k for p, k in zip(Q, n)]).ravel().astype(np.uint32), 'SCALAR', 34963), material=material(role)))
        J['meshes'].append(dict(name=name, primitives=prims)); J['nodes'].append(dict(name=name, mesh=len(J['meshes']) - 1)); J['scenes'][0]['nodes'].append(len(J['nodes']) - 1)
    J['buffers'] = [dict(byteLength=len(B))]; B.extend(b'\0' * (-len(B) % 4)); text = json.dumps(J, separators=(',', ':')).encode(); text += b' ' * (-len(text) % 4)
    Path(path).write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(B)) + struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(B), b'BIN\0') + bytes(B))


def read(path):
    b = Path(path).read_bytes(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); B = b[28 + n:]; out = {}; plain = lambda s: re.sub(r'\.\d{3}$', '', s or '')
    if set(J.get('extensionsRequired', [])) & {'KHR_draco_mesh_compression', 'EXT_meshopt_compression'}: raise SystemExit(f'{path}: 압축된 GLB는 읽지 못합니다. Blender에서 내보낼 때 Compression을 끄세요.')

    def take(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype({5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1', 5122: '<i2', 5120: 'i1'}[a['componentType']]); k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]; q = np.ndarray((a['count'], k), t, B, v.get('byteOffset', 0) + a.get('byteOffset', 0), (v.get('byteStride') or t.itemsize * k, t.itemsize)).astype(float)
        return q / np.iinfo(t).max if a.get('normalized') else q

    def walk(i, M):
        d = J['nodes'][i]
        if 'matrix' in d: M = M @ np.array(d['matrix']).reshape(4, 4).T
        else: x, y, z, w = d.get('rotation', [0, 0, 0, 1]); R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]); A = np.eye(4); A[:3, :3] = R * d.get('scale', [1, 1, 1]); A[:3, 3] = d.get('translation', [0, 0, 0]); M = M @ A
        if 'mesh' in d:
            m = J['meshes'][d['mesh']]
            for p in m['primitives']:
                if p.get('mode', 4) != 4: continue
                a = p['attributes']; P = take(a['POSITION']) @ M[:3, :3].T + M[:3, 3]; F = (take(p['indices']) if 'indices' in p else np.arange(len(P))).astype(int).reshape(-1, 3); F = F[:, ::-1] if np.linalg.det(M[:3, :3]) < 0 else F; q = J['materials'][p['material']] if 'material' in p else dict(name='trim'); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
                if 'NORMAL' in a: N = unit(take(a['NORMAL']) @ np.linalg.inv(M[:3, :3]))
                else: N = np.repeat(unit(f), 3, 0); P = P[F.ravel()]; F = np.arange(len(P)).reshape(-1, 3)
                part = dict(role=plain(q.get('name')), P=P, N=N, F=F, look=q.get('pbrMetallicRoughness', {}))
                if 'TEXCOORD_0' in a and 'NORMAL' in a: part['uv'] = take(a['TEXCOORD_0'])
                out.setdefault(plain(d.get('name')), []).append(part)
        for k in d.get('children', []): walk(k, M)
    for i in J['scenes'][J.get('scene', 0)]['nodes']: walk(i, np.eye(4))
    out.pop(OTHER, None); return out


def corners(L):
    """the triangles of an object by role, in their order: { role: (m, 3, 3) }, and the same of the normals"""
    R = {}; [R.setdefault(p['role'], []).append(p) for p in L]; return {r: (np.concatenate([p['P'][p['F']] for p in Q]), np.concatenate([p['N'][p['F']] for p in Q])) for r, Q in R.items()}


def thinned(L, many):
    """an object with about so many triangles (Blender's edge collapse)"""
    import bpy
    T = corners(L); all_ = sum(len(t) for t, _ in T.values())
    if all_ <= many: return [dict(p) for p in L]
    names = list(T); X = np.concatenate([T[r][0] for r in names]).reshape(-1, 3); V, I = np.unique((X * 1e5).round(), axis=0, return_inverse=True); F = I.reshape(-1, 3); of = np.repeat(np.arange(len(names)), [len(T[r][0]) for r in names]); ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); F, of = F[ok], of[ok]
    m = bpy.data.meshes.new('part'); m.from_pydata((V / 1e5).tolist(), [], F.tolist()); m.validate(); [m.materials.append(bpy.data.materials.new(n)) for n in names]
    if len(m.polygons) == len(of): m.polygons.foreach_set('material_index', of)
    o = bpy.data.objects.new('part', m); bpy.context.scene.collection.objects.link(o); d = o.modifiers.new('thin', 'DECIMATE'); d.ratio = many / len(F); d.use_collapse_triangulate = True; e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); q = e.to_mesh(); P = np.array([v.co[:] for v in q.vertices]); G = np.array([p.vertices[:] for p in q.polygons if len(p.vertices) == 3]); k = np.array([p.material_index for p in q.polygons if len(p.vertices) == 3]); e.to_mesh_clear(); bpy.data.objects.remove(o); bpy.data.meshes.remove(m); out = []
    for i, r in enumerate(names):
        g = G[k == i]
        if len(g): P_, N_, F_ = smooth(P, g); like = {a: b for a, b in next(p for p in L if p['role'] == r).items() if a not in ('uv', 'seam', 'P', 'N', 'F')}; out.append(dict({a: np.full(len(P_), np.median(b)) if isinstance(b, np.ndarray) else b for a, b in like.items()}, P=P_, N=N_, F=F_))
    return out


def smooth(P, F, angle=38):
    """normals: at each corner the mean of the faces round the point that are turned by less than `angle`"""
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); u = unit(n); N = np.zeros((len(F), 3, 3)); at = [[] for _ in range(len(P))]; c = np.cos(np.radians(angle)); [at[v].append(i) for i, f in enumerate(F) for v in f]
    for i, f in enumerate(F):
        for j, v in enumerate(f): q = np.array(at[v]); q = q[u[q] @ u[i] > c]; N[i, j] = n[q].sum(0) if len(q) else n[i]
    N = unit(N.reshape(-1, 3)); N[np.linalg.norm(N, axis=1) < .5] = [0, 1, 0]; Q, back = np.unique(np.c_[F.ravel(), (N * 1e3).round()], axis=0, return_inverse=True); first = np.zeros(len(Q), int); first[back] = np.arange(F.size); return P[F.ravel()[first]], N[first], back.reshape(-1, 3)


class Changes:
    def __init__(s, before, after):
        s.was, s.now, s.moved, s.anew, s.gone, s.new = before, after, {}, [], [n for n in before if n not in after], [n for n in after if n not in before]
        for n in before:
            if n not in after: continue
            a, b = corners(before[n]), corners(after[n]); same = set(a) == set(b) and all(len(a[r][0]) == len(b[r][0]) for r in a)
            if same:
                A, B = (np.concatenate([q[r][0] for r in a]).reshape(-1, 3) for q in (a, b)); d = B - A
                if np.abs(d).max() < 1e-4: continue
                _, I = np.unique((A * 1e4).round(), axis=0, return_inverse=True); I = I.ravel(); low = np.full((I.max() + 1, 3), np.inf); high = -low; np.minimum.at(low, I, d); np.maximum.at(high, I, d); same = ((high - low).max(1) < 1e-3).mean() > .98  # the same triangles in the same order: what met before still meets
                if same: s.moved[n] = (A, d, *(np.concatenate([q[r][1] for r in a]).reshape(-1, 3) for q in (a, b))); continue
            s.anew.append(n)

    def push(s, P, N, names):
        """points of a coarser level, moved as the points of these objects next to them"""
        A, D, U, V = [], [], [], []
        for n in names:
            if n in s.moved: a, d, u, v = s.moved[n]
            elif n in s.anew: a = np.concatenate([p['P'] for p in s.was[n]]); u = v = np.concatenate([p['N'] for p in s.was[n]]); q = np.concatenate([t.mean(1) for t, _ in corners(s.now[n]).values()] + [p['P'] for p in s.now[n]]); d = q[cKDTree(q).query(a)[1]] - a; d[np.linalg.norm(d, axis=1) < .01] = 0
            else: a = np.concatenate([p['P'] for p in s.was[n]]); u = v = np.concatenate([p['N'] for p in s.was[n]]); d = 0 * a
            A.append(a); D.append(d); U.append(u); V.append(v)
        A, D, U, V = map(np.concatenate, (A, D, U, V)); far, i = cKDTree(A).query(P, k=min(8, len(A))); w = 1 / (far ** 2 + 1e-8); w /= w.sum(1, keepdims=True); return P + (D[i] * w[..., None]).sum(1), unit(N + ((V - U)[i] * w[..., None]).sum(1))

    def touched(s, n): return n in s.moved or n in s.anew

    def level(s, name, parts, now):
        """a coarser level of an object that was changed. parts: that level as it was; now: the object as it is, from near by"""
        if name in s.moved: return [dict(p, **dict(zip('PN', s.push(p['P'], p['N'], [name])))) for p in parts]
        return thinned(now, sum(len(p['F']) for p in parts))
