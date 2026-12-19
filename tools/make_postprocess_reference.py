"""
Reference data for the GLB post-process tests of tools.doji.blip-3d (PostProcessTest.cs).

CuMesh, the mesh library of TRELLIS.2, only runs on CUDA. This script computes its steps with NumPy on the mesh of the
tiny shape decoder, written from the CUDA kernels and remeshing.py of CuMesh, with brute-force searches in place of the
hash maps and the BVH. The inpaint reference comes from OpenCV itself.

  postprocess_filled_*     the mesh after fill_holes
  postprocess_shell_*      the shell of remesh_narrow_band_dc around it, on a 64³ grid
  postprocess_simple_*     the shell after simplify
  postprocess_charts       the chart of each face of the simplified shell after compute_charts
  postprocess_inpaint_*    an image with unknown pixels, and cv2.inpaint of it with radius 3 and 1

Faces are sorted, each from its smallest vertex, so the order in which a step writes them does not matter. The files go
to Tests/Editor/Resources. Needs numpy and opencv-python:

  python tools/make_postprocess_reference.py
"""
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESOURCES = os.path.join(ROOT, "tools.doji.blip-3d", "Tests", "Editor", "Resources")
RESOLUTION = 64
TARGET_FACES = 2000
# The tiny mesh is 8 times coarser than a real one, so the limit that fills its one-voxel holes is 8 times larger.
MAX_HOLE_PERIMETER = 8 * 3e-2
F = np.float32


def load(name, columns):
    with open(os.path.join(RESOURCES, name + ".txt"), encoding="utf-8") as file:
        return np.array(file.read().split(","), dtype=np.float64).reshape(-1, columns)


def save(name, values):
    values = np.asarray(values)
    form = "%d" if values.dtype.kind in "iub" else "%.9g"
    with open(os.path.join(RESOURCES, name + ".txt"), "w", encoding="utf-8", newline="") as file:
        file.write(",".join(form % v for v in values.reshape(-1)))


def canonical(faces):
    first = np.argmin(faces, axis=1)
    rows = np.arange(len(faces))
    faces = np.stack([faces[rows, (first + k) % 3] for k in range(3)], axis=1)
    return faces[np.lexsort(faces.T[::-1])]


def edges_of(faces):
    """The unique sorted edges and their number of faces."""
    pairs = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(pairs, axis=0, return_counts=True)


def faces_of_vertices(faces, count):
    result = [[] for _ in range(count)]
    for f, face in enumerate(faces):
        for v in face:
            result[v].append(f)
    return result


def fill_holes(vertices, faces, limit):
    edges, counts = edges_of(faces)
    boundaries = edges[counts == 1]
    at_vertex = {}
    for b, edge in enumerate(boundaries):
        for v in edge:
            at_vertex.setdefault(v, []).append(b)
    blocked = set(edges[counts > 2].reshape(-1))
    group = list(range(len(boundaries)))
    changed = True
    while changed:
        changed = False
        for v, around in at_vertex.items():
            if v in blocked or len(around) > 2:
                continue
            low = min(group[b] for b in around)
            for b in around:
                if group[b] != low:
                    group[b] = low
                    changed = True
    new_vertices, new_faces = [], []
    for g in sorted(set(group)):
        members = [b for b in range(len(boundaries)) if group[b] == g]
        loop = all(any(c != b and group[c] == g for c in at_vertex[v]) for b in members for v in boundaries[b])
        ends = vertices[boundaries[members]]
        if not loop or np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).sum() >= limit:
            continue
        center = len(vertices) + len(new_vertices)
        new_vertices.append(ends.mean(axis=(0, 1)))
        new_faces += [[boundaries[b][1], boundaries[b][0], center] for b in members]
    print(f"filled {len(new_vertices)} holes of {len(set(group))} boundary groups")
    if not new_vertices:
        return vertices, faces
    return np.concatenate([vertices, np.array(new_vertices, F)]), np.concatenate([faces, np.array(new_faces)])


def segment_distance_sq(p, a, b):
    ab = b - a
    t = np.clip(((p[:, None] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-30), 0, 1)
    return ((p[:, None] - (a + t[..., None] * ab)) ** 2).sum(-1)


def distances(points, triangles, chunk=512):
    """The distance of each point to the closest triangle: to its plane inside its prism, or to its sides."""
    a, b, c = (triangles[:, k].astype(np.float64) for k in range(3))
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1)
    flat = length < 1e-14
    n /= np.where(flat, 1, length)[:, None]
    result = np.empty(len(points))
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk].astype(np.float64)
        best = np.minimum(np.minimum(segment_distance_sq(p, a, b), segment_distance_sq(p, b, c)), segment_distance_sq(p, c, a))
        inside = ~flat[None].repeat(len(p), 0)
        for u, v in ((a, b), (b, c), (c, a)):
            inside &= (np.cross(v - u, p[:, None] - u) * n).sum(-1) >= 0
        plane = ((p[:, None] - a) * n).sum(-1) ** 2
        result[start:start + chunk] = np.sqrt(np.where(inside, plane, best).min(axis=1))
    return result


NEIGHBORS = np.array([[[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
                      [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
                      [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]])
OFFSETS = np.array([[k & 1, k >> 1 & 1, k >> 2] for k in range(8)])


def remesh(vertices, faces, resolution, band=1):
    scale = (resolution + 3 * band) / resolution
    eps = band * scale / resolution
    triangles = vertices[faces]
    size = resolution
    while size > 32:
        size //= 2
    coords = np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"), -1).reshape(-1, 3)
    while True:
        d = distances(((coords + 0.5) / size - 0.5) * scale, triangles)
        coords = coords[np.abs(d - eps) < 0.87 * scale / size]
        if size >= resolution:
            break
        size *= 2
        coords = (2 * coords[:, None] + OFFSETS).reshape(-1, 3)
    corners, inverse = np.unique((coords[:, None] + OFFSETS).reshape(-1, 3), axis=0, return_inverse=True)
    values = (distances((corners / resolution - 0.5) * scale, triangles) - eps)[inverse.reshape(-1)].reshape(-1, 8)
    index = {tuple(c): i for i, c in enumerate(coords.tolist())}
    dual, quads = [], []
    for i, cell in enumerate(coords):
        points = []
        for axis in range(3):
            others = [k for k in range(3) if k != axis]
            for corner in range(8):
                if corner >> axis & 1:
                    continue
                a, b = values[i][corner], values[i][corner | 1 << axis]
                if (a < 0) == (b < 0):
                    continue
                p = cell + OFFSETS[corner].astype(np.float64)
                p[axis] += -a / (b - a)
                points.append(p)
                if all(corner >> k & 1 for k in others):
                    quad = [index.get(tuple(c), -1) for c in (cell + NEIGHBORS[axis]).tolist()]
                    if min(quad) >= 0:
                        quads.append((quad, 1 if a < 0 else -1))
        dual.append(np.mean(points, axis=0) if points else cell + 0.5)
    used = np.unique([q for q, _ in quads])
    place = np.full(len(coords), -1)
    place[used] = np.arange(len(used))
    result = []
    for quad, direction in quads:
        a, b, c, d = place[quad]
        # The comparison of the two ways to split a quad in remeshing.py always picks the first one.
        result += [[a, c, b], [a, d, c]] if direction == 1 else [[a, b, c], [a, c, d]]
    return ((np.array(dual)[used] / resolution - 0.5) * scale).astype(F), np.array(result)


def simplify(vertices, faces, target):
    threshold = 1e-8
    steps = 0
    while len(faces) > target:
        edges, counts = edges_of(faces)
        around = faces_of_vertices(faces, len(vertices))
        boundary = np.zeros(len(vertices), bool)
        boundary[edges[counts == 1].reshape(-1)] = True
        p = vertices.astype(np.float64)
        n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        n /= np.linalg.norm(n, axis=1)[:, None]
        planes = np.concatenate([n, -(n * p[faces[:, 0]]).sum(-1, keepdims=True)], axis=1)
        quadrics = np.zeros((len(vertices), 4, 4))
        for k in range(3):
            np.add.at(quadrics, faces[:, k], planes[:, :, None] * planes[:, None])
        costs, targets = np.full(len(edges), np.inf), np.empty((len(edges), 3))
        for e, (i, j) in enumerate(edges):
            w = 0.5 if boundary[i] == boundary[j] else 1.0 if boundary[i] else 0.0
            targets[e] = goal = w * p[i] + (1 - w) * p[j]
            skinny = []
            for vertex, other in ((i, j), (j, i)):
                for f in around[vertex]:
                    if other in faces[f]:
                        continue
                    old = p[faces[f]]
                    new = np.where((faces[f] == vertex)[:, None], goal, old)
                    before, after = np.cross(old[1] - old[0], old[2] - old[0]), np.cross(new[1] - new[0], new[2] - new[0])
                    if before @ after < 0:
                        skinny = None
                        break
                    sides = max(((new - np.roll(new, 1, axis=0)) ** 2).sum(), 1e-12)
                    skinny.append(1 - min(2 * np.sqrt(3) * np.linalg.norm(after) / sides, 1))
                if skinny is None:
                    break
            if skinny is None:
                continue
            length = ((p[i] - p[j]) ** 2).sum()
            h = np.append(goal, 1)
            costs[e] = h @ (quadrics[i] + quadrics[j]) @ h + 1e-2 * length + (1e-3 * np.mean(skinny) * length if skinny else 0)
        rank = np.empty(len(edges), int)
        rank[np.lexsort((np.arange(len(edges)), costs))] = np.arange(len(edges))
        lowest = np.full(len(faces), len(edges))
        for e, (i, j) in enumerate(edges):
            for f in around[i] + around[j]:
                lowest[f] = min(lowest[f], rank[e])
        vertices, faces = vertices.copy(), faces.copy()
        gone, removed = np.zeros(len(vertices), bool), np.zeros(len(faces), bool)
        for e, (i, j) in enumerate(edges):
            if costs[e] > threshold or any(lowest[f] != rank[e] for f in around[i] + around[j]):
                continue
            vertices[i] = targets[e]
            gone[j] = True
            for f in around[j]:
                if i in faces[f]:
                    removed[f] = True
                faces[f][faces[f] == j] = i
        place = np.cumsum(~gone) - 1
        before = len(faces)
        vertices, faces = vertices[~gone], place[faces[~removed]]
        steps += 1
        if len(faces) > target and (before - len(faces)) / before < 1e-2:
            threshold *= 10
    print(f"simplified to {len(faces)} faces in {steps} steps, threshold {threshold:.0e}")
    return vertices, faces, steps


def cluster(vertices, faces):
    p = vertices.astype(np.float64)
    n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    length = np.linalg.norm(n, axis=1)
    normals, areas = n / length[:, None], length / 2
    sides = {}
    for f, face in enumerate(faces):
        for k in range(3):
            sides.setdefault(tuple(sorted((face[k], face[(k + 1) % 3]))), []).append(f)
    links = [(pair, np.linalg.norm(p[e[0]] - p[e[1]])) for e, pair in sides.items() if len(pair) == 2]
    charts = np.arange(len(faces))
    while True:
        border = {}
        for (f, g), size in links:
            a, b = sorted((charts[f], charts[g]))
            if a != b:
                border[a, b] = border.get((a, b), 0) + size
        if not border:
            break
        pairs = sorted(border)
        count = charts.max() + 1
        axis = np.zeros((count, 3))
        np.add.at(axis, charts, normals)
        axis /= np.maximum(np.linalg.norm(axis, axis=1), 1e-300)[:, None]
        area = np.bincount(charts, areas, count)
        angles = np.arccos(np.clip((axis[charts] * normals).sum(-1), -1, 1))
        half = np.array([angles[charts == c].max() for c in range(count)])
        perimeter = np.zeros(count)
        for a, b in pairs:
            perimeter[a] += border[a, b]
            perimeter[b] += border[a, b]
        best = [(np.inf, -1)] * count
        costs = []
        for e, (a, b) in enumerate(pairs):
            angle = np.arccos(np.clip(axis[a] @ axis[b], -1, 1))
            cost = (max(half[a], angle + half[b]) - min(-half[a], angle - half[b])) / 2
            cost += 0.1 * (area[a] + area[b])
            cost += 1e-4 * (perimeter[a] + perimeter[b] - 2 * border[a, b]) ** 2 / (area[a] + area[b])
            costs.append(cost)
            best[a], best[b] = min(best[a], (cost, e)), min(best[b], (cost, e))
        place = np.arange(count)
        for e, (a, b) in enumerate(pairs):
            if costs[e] <= np.pi / 2 and best[a][1] == e and best[b][1] == e:
                place[b] = a
        if (place == np.arange(count)).all():
            break
        charts = np.unique(place[charts], return_inverse=True)[1]
    first = {}
    for c in charts:
        first.setdefault(c, len(first))
    print(f"{len(first)} charts of {len(faces)} faces")
    return np.array([first[c] for c in charts])


def inpaint():
    rng = np.random.default_rng(0)
    size = 64
    y, x = np.mgrid[0:size, 0:size]
    image = np.stack([4 * x, 4 * y, 128 + 100 * np.sin(x / 5) * np.cos(y / 7)], -1) + rng.integers(-20, 20, (size, size, 3))
    image = np.clip(image, 0, 255).astype(np.uint8)
    # Two charts with ragged borders, one of them at the edge of the image, and a few lone known pixels.
    known = ((x - 20) ** 2 + (y - 22) ** 2 < 15 ** 2) | ((x > 40) & (y > 30) & (x + y < 110)) | (rng.random((size, size)) < 0.003)
    known &= rng.random((size, size)) > 0.02
    image[~known] = 0
    save("postprocess_inpaint_image", image)
    save("postprocess_inpaint_known", known)
    for radius in (3, 1):
        save(f"postprocess_inpaint_{radius}", cv2.inpaint(image, (~known).astype(np.uint8), radius, cv2.INPAINT_TELEA))
    print(f"inpaint with OpenCV {cv2.__version__}, {known.mean():.0%} known")


def main():
    vertices = load("tiny_shape_dec_mesh_vertices", 3).astype(F)
    faces = load("tiny_shape_dec_mesh_faces", 3).astype(int)
    inpaint()
    vertices, faces = fill_holes(vertices, faces, MAX_HOLE_PERIMETER)
    save("postprocess_filled_vertices", vertices)
    save("postprocess_filled_faces", canonical(faces))
    vertices, faces = remesh(vertices, faces, RESOLUTION)
    print(f"shell of {len(vertices)} vertices, {len(faces)} faces")
    save("postprocess_shell_vertices", vertices)
    save("postprocess_shell_faces", canonical(faces))
    vertices, faces, steps = simplify(vertices, faces, TARGET_FACES)
    save("postprocess_simple_vertices", vertices)
    save("postprocess_simple_faces", faces)
    save("postprocess_simple_steps", np.array([steps]))
    save("postprocess_charts", cluster(vertices, faces))


if __name__ == "__main__":
    main()
