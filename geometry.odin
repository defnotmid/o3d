package o3d

import "base:runtime"
import "core:math"
import "core:math/linalg"
import "core:slice"

// Geometry: indexed triangles with a normal and uv per vertex, made once and
// referred to by id. Every geometry's vertices and indices live in two
// shared arrays (`Geometries.vertices`, `.indices`); a geometry is its
// ranges in them, its indices counting from its first vertex. The
// primitives take three.js's geometry parameters (BoxGeometry,
// SphereGeometry, PlaneGeometry, CylinderGeometry, TorusGeometry,
// CircleGeometry, RingGeometry, the RoundedBoxGeometry addon), are made
// by the `PRIMITIVES` table from their `Geometry_Key`, and the same key gives
// the same id, so a frame may ask for `box(1, 1, 1)` every time without
// making it again.
//
// Geometry is kept for the life of `Geometries` (never freed, so ids stay
// valid and the GPU uploads each mesh once). A shape that changes over time
// changes through the draw's transform, as three.js animates mesh.scale
// rather than geometry parameters: `sphere(geos, 1)` scaled by `compose`,
// not `sphere(geos, radius(t))`, which makes a new mesh every frame it
// differs. `geometries_made` lets a host notice that: it should stop
// growing once every shape has been seen.

Vertex :: struct {
	position: Vec3,
	normal:   Vec3,
	uv:       Vec2,
	uv1:      Vec2,
	// Its colour (sRGB) and alpha, read by a `.Vertex_Colors` material
	// (three.js's `color` attribute, glTF's COLOR_0; `vertex_color` makes
	// one); zero (black, clear) where none was given.
	color:    [4]u8,
}

// A vertex colour from an sRGB colour and alpha (0..1).
vertex_color :: proc "contextless" (c: Vec4) -> [4]u8 {
	return {u8(math.round(clamp(c.r, 0, 1) * 255)), u8(math.round(clamp(c.g, 0, 1) * 255)), u8(math.round(clamp(c.b, 0, 1) * 255)), u8(math.round(clamp(c.a, 0, 1) * 255))}
}

// A skinned vertex's four joint indices (into the draw's joint matrices) and
// weights (normalized to sum to 1), kept in `Geometries.skin_vertices` so
// unskinned meshes stay as they are.
Skin_Vertex :: struct {
	joints:  [4]u16,
	weights: Vec4,
}

MAX_MORPH_TARGETS :: 8

// A morph target's vertex delta (kept in `Geometries.morph_deltas`, target by
// target, `vertex_count` deltas per target, so meshes without morphs pay
// nothing). Padded to 16-byte vectors so the GPU's storage buffer layout
// matches across Vulkan and Metal.
Morph_Delta :: struct {
	position: [4]f32,
	normal:   [4]f32,
}
#assert(size_of(Morph_Delta) == 32)

// A non-zero morph target active on a draw: `base` is the target's first
// delta in `Geometries.morph_deltas` (`first_morph + target * vertex_count`).
Active_Morph :: struct {
	base:   u32,
	weight: f32,
}

// Selects up to `MAX_MORPH_TARGETS` non-zero morph targets for `geo` from
// `weights` (the strongest when more than `MAX_MORPH_TARGETS` are non-zero,
// kept in target order), shared by the software vertex stage and the GPU.
active_morphs :: proc "contextless" (geo: Geometry, weights: []f32, out: ^[MAX_MORPH_TARGETS]Active_Morph) -> int {
	limit := min(int(geo.morph_targets), len(weights))
	if limit <= 0 || geo.vertex_count == 0 {
		return 0
	}
	n := 0
	for t in 0 ..< limit {
		w := weights[t]
		if w == 0 {
			continue
		}
		base := geo.first_morph + u32(t) * geo.vertex_count
		if n < MAX_MORPH_TARGETS {
			out[n] = {base, w}
			n += 1
			continue
		}
		min_idx := 0
		for k in 1 ..< MAX_MORPH_TARGETS {
			if abs(out[k].weight) < abs(out[min_idx].weight) {
				min_idx = k
			}
		}
		if abs(w) > abs(out[min_idx].weight) {
			for k in min_idx ..< MAX_MORPH_TARGETS - 1 {
				out[k] = out[k + 1]
			}
			out[MAX_MORPH_TARGETS - 1] = {base, w}
		}
	}
	return n
}

// Applies morph target deltas `active` to `v` (vertex `vi` within its
// geometry) in local space, before skinning, the same math as
// shaders/o3d.vert's.
morph_vertex :: #force_inline proc "contextless" (v: Vertex, vi: u32, deltas: []Morph_Delta, active: []Active_Morph) -> (pos, norm: Vec3) {
	pos, norm = v.position, v.normal
	for a in active {
		d := deltas[a.base + vi]
		pos += Vec3{d.position.x, d.position.y, d.position.z} * a.weight
		norm += Vec3{d.normal.x, d.normal.y, d.normal.z} * a.weight
	}
	return
}

// Applies linear blend skinning from `joints` to `v` in the draw's local
// space, the same math as shaders/o3d.vert's `skin_matrix`.
skin_vertex :: #force_inline proc "contextless" (v: Vertex, sv: Skin_Vertex, joints: []Mat4) -> (pos, norm: Vec3) {
	last := u16(len(joints) - 1)
	j0 := min(sv.joints[0], last)
	j1 := min(sv.joints[1], last)
	j2 := min(sv.joints[2], last)
	j3 := min(sv.joints[3], last)
	skin := Mat4(sv.weights.x) * joints[j0] +
	        Mat4(sv.weights.y) * joints[j1] +
	        Mat4(sv.weights.z) * joints[j2] +
	        Mat4(sv.weights.w) * joints[j3]
	pos = (skin * Vec4{v.position.x, v.position.y, v.position.z, 1}).xyz
	norm = (skin * Vec4{v.normal.x, v.normal.y, v.normal.z, 0}).xyz
	return
}

// How a geometry or draw is rasterized: indexed triangles (Mesh), line
// segments (LineSegments: pairs of vertices or mesh edges expanded into
// camera-facing ribbons), points (Points: vertices expanded into
// camera-facing quads), or quads covering curves whose pixels take their
// coverage from them (`exact_shape_geometry`, `glyph_run_geometry`,
// curve.odin; a geometry's own mode, not one for a material to ask of
// other geometry).
Draw_Mode :: enum u8 {
	Triangles = 0,
	Lines     = 1,
	Points    = 2,
	Curves    = 3,
	// Particles (`scene_particles`): camera-facing quads, each with its own
	// size, rotation, colour and opacity (a row of the sprite table).
	Sprites   = 4,
}

Geometry :: struct {
	first_vertex, vertex_count: u32,
	first_index, index_count:   u32,
	first_skin:                 u32,
	first_morph, morph_targets: u32,
	skinned:                    bool,
	mode:                       Draw_Mode,
	// `.Curves`: where its quads' entries start in `Geometries.curve_words`,
	// one a quad (its curve set's first word, `CURVE_EVEN_ODD` set for that
	// fill rule); `uv1` is each quad's shape coordinate.
	curve_table:                u32,
	// `.Sprites`: its first row (a scene's `particles` for scene_particles'
	// geometry; `Expanded_Draws.sprite_rows`, one a quad, for the quads
	// drawn).
	sprite_table:               u32,
	// Distance from the origin to the farthest vertex (culling, sorting),
	// and the largest morph position delta length across targets.
	radius, morph_radius:       f32,
	// The vertices' box (unmorphed, unskinned).
	box_min, box_max:           Vec3,
}

// 0 is no geometry; ids with SCENE_GEO_BIT refer to per-frame line/point
// geometries in `Scene`; ids with DYNAMIC_GEO_BIT refer to per-frame expanded
// line/point quad geometries in `Expanded_Draws`.
Geometry_Id :: distinct u32

SCENE_GEO_BIT :: Geometry_Id(1 << 29)
DYNAMIC_GEO_BIT :: Geometry_Id(1 << 30)

Primitive :: enum u8 {
	None, // made from vertices by the caller
	Box,
	Sphere,
	Plane,
	Cylinder,
	Torus,
	Capsule,
	Rounded_Box,
	Circle,
	Ring,
}

PARAMS :: 7

// A primitive and its parameters, in its constructor's order (counts as
// floats, booleans as 0 or 1).
Geometry_Key :: struct {
	kind:   Primitive,
	params: [PARAMS]f32,
}

// Appends a primitive's vertices and indices (counting from 0).
Builder :: #type proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32)

PRIMITIVES := [Primitive]Builder {
	.None        = nil,
	.Box         = build_box,
	.Sphere      = build_sphere,
	.Plane       = build_plane,
	.Cylinder    = build_cylinder,
	.Torus       = build_torus,
	.Capsule     = build_capsule,
	.Rounded_Box = build_rounded_box,
	.Circle      = build_circle,
	.Ring        = build_ring,
}

Geometries :: struct {
	generation:    Generation, // of these contents, for the GPU's mirror
	vertices:      [dynamic]Vertex,
	skin_vertices: [dynamic]Skin_Vertex,
	morph_deltas:  [dynamic]Morph_Delta,
	indices:       [dynamic]u32,
	// Curve sets' blocks of curves' words, and `.Curves` geometries'
	// tables of their quads' sets (curve.odin).
	curve_words:   [dynamic]u32,
	curve_sets:    [dynamic]Curve_Set,
	list:          [dynamic]Geometry,
	keys:          map[Geometry_Key]Geometry_Id,
	// A primitive is built here, then appended to the shared arrays.
	scratch:       struct {
		vertices: [dynamic]Vertex,
		indices:  [dynamic]u32,
	},
}

geometries_destroy :: proc(g: ^Geometries) {
	delete(g.vertices)
	delete(g.skin_vertices)
	delete(g.morph_deltas)
	delete(g.indices)
	delete(g.curve_words)
	delete(g.curve_sets)
	delete(g.list)
	delete(g.keys)
	delete(g.scratch.vertices)
	delete(g.scratch.indices)
	g^ = {}
}

geometry_get :: proc "contextless" (g: ^Geometries, id: Geometry_Id) -> (Geometry, bool) {
	if id == 0 || id >= SCENE_GEO_BIT || int(id) > len(g.list) {
		return {}, false
	}
	return g.list[id - 1], true
}

// A geometry's vertices and its indices into them.
geometry_mesh :: proc "contextless" (g: ^Geometries, id: Geometry_Id) -> (vertices: []Vertex, indices: []u32, ok: bool) {
	geo := geometry_get(g, id) or_return
	return g.vertices[geo.first_vertex:][:geo.vertex_count], g.indices[geo.first_index:][:geo.index_count], true
}

// A geometry's skinning vertices (nil when unskinned).
geometry_skin :: proc "contextless" (g: ^Geometries, id: Geometry_Id) -> []Skin_Vertex {
	geo, ok := geometry_get(g, id)
	if !ok || !geo.skinned {
		return nil
	}
	return g.skin_vertices[geo.first_skin:][:geo.vertex_count]
}

// How many geometries have been made (each kept): a host compares it across
// frames to find a scene that makes geometry every frame.
geometries_made :: proc "contextless" (g: ^Geometries) -> int {
	return len(g.list)
}

// Adds geometry made by the caller (copied; indices count from 0).
geometry_add :: proc(g: ^Geometries, vertices: []Vertex, indices: []u32, skin: []Skin_Vertex = nil, morph_deltas: []Morph_Delta = nil, mode: Draw_Mode = .Triangles) -> Geometry_Id {
	geo := Geometry {
		first_vertex = u32(len(g.vertices)),
		vertex_count = u32(len(vertices)),
		first_index  = u32(len(g.indices)),
		index_count  = u32(len(indices)),
		mode         = mode,
	}
	table_grow_non_zero(&g.vertices, len(g.vertices) + len(vertices))
	copy(g.vertices[geo.first_vertex:], vertices)
	table_grow_non_zero(&g.indices, len(g.indices) + len(indices))
	copy(g.indices[geo.first_index:], indices)
	if len(skin) == len(vertices) && len(skin) > 0 {
		geo.skinned, geo.first_skin = true, u32(len(g.skin_vertices))
		table_grow_non_zero(&g.skin_vertices, len(g.skin_vertices) + len(skin))
		copy(g.skin_vertices[geo.first_skin:], skin)
	}
	if len(vertices) > 0 && len(morph_deltas) > 0 && len(morph_deltas) % len(vertices) == 0 {
		geo.morph_targets, geo.first_morph = u32(len(morph_deltas) / len(vertices)), u32(len(g.morph_deltas))
		for d in morph_deltas {
			geo.morph_radius = max(geo.morph_radius, linalg.length(d.position.xyz))
		}
		table_grow_non_zero(&g.morph_deltas, len(g.morph_deltas) + len(morph_deltas))
		copy(g.morph_deltas[geo.first_morph:], morph_deltas)
	}
	return geometry_list(g, geo)
}

// Lists `geo`, whose vertices and indices are in place in `g`'s tables,
// with its radius and box from its vertices.
@(private)
geometry_list :: proc(g: ^Geometries, geo: Geometry) -> Geometry_Id {
	generation_take(&g.generation)
	append(&g.list, Geometry{})
	geometry_set(g, Geometry_Id(len(g.list)), geo)
	return Geometry_Id(len(g.list))
}

// Sets a listed geometry to `geo`, whose vertices and indices are in place
// in `g`'s tables, with its radius and box from its vertices.
@(private)
geometry_set :: proc(g: ^Geometries, id: Geometry_Id, geo: Geometry) {
	geo := geo
	vertices := g.vertices[geo.first_vertex:][:geo.vertex_count]
	if len(vertices) > 0 {
		geo.box_min, geo.box_max = vertices[0].position, vertices[0].position
	}
	for v in vertices {
		geo.radius = max(geo.radius, linalg.length(v.position))
		geo.box_min, geo.box_max = linalg.min(geo.box_min, v.position), linalg.max(geo.box_max, v.position)
	}
	g.list[id - 1] = geo
}

// How much the tables a load adds meshes to hold: where it began, for a
// load that stops part way to leave them as it found them.
@(private)
Geometry_Mark :: struct {
	vertices, skin_vertices, morph_deltas, indices, list: int,
}

@(private)
geometry_mark :: proc "contextless" (g: ^Geometries) -> Geometry_Mark {
	return {len(g.vertices), len(g.skin_vertices), len(g.morph_deltas), len(g.indices), len(g.list)}
}

@(private)
geometry_rewind :: proc(g: ^Geometries, m: Geometry_Mark) {
	non_zero_resize(&g.vertices, m.vertices)
	non_zero_resize(&g.skin_vertices, m.skin_vertices)
	non_zero_resize(&g.morph_deltas, m.morph_deltas)
	non_zero_resize(&g.indices, m.indices)
	non_zero_resize(&g.list, m.list)
}

// The meshes of one load, as Texture_Stage holds its images: a loader
// that builds each mesh in temporary memory lists it here, and adds them
// to the tables together (geometry_stage_publish), which then grow once.
// A mesh has its id from the start; nothing else may add to the tables
// until the stage is published, and a load that fails publishes nothing.
@(private)
Geometry_Stage :: struct {
	g:      ^Geometries,
	meshes: [dynamic]Staged_Mesh, // context.temp_allocator's
}

@(private)
Staged_Mesh :: struct {
	vertices: []Vertex,
	indices:  []u32,
}

@(private)
geometry_stage :: proc(g: ^Geometries) -> Geometry_Stage {
	return {g = g, meshes = make([dynamic]Staged_Mesh, context.temp_allocator)}
}

// Stages a triangle mesh (as geometry_add), whose slices must stay until
// the stage is published.
@(private)
geometry_stage_add :: proc(s: ^Geometry_Stage, vertices: []Vertex, indices: []u32) -> Geometry_Id {
	append(&s.meshes, Staged_Mesh{vertices, indices})
	return Geometry_Id(len(s.g.list) + len(s.meshes))
}

@(private)
geometry_stage_publish :: proc(s: ^Geometry_Stage) {
	vertices, indices: int
	for m in s.meshes {
		vertices += len(m.vertices)
		indices += len(m.indices)
	}
	table_reserve(&s.g.vertices, vertices)
	table_reserve(&s.g.indices, indices)
	table_reserve(&s.g.list, len(s.meshes))
	for m in s.meshes {
		geometry_add(s.g, m.vertices, m.indices)
	}
	clear(&s.meshes)
}

// LineSegments geometry from pairs of endpoints `(positions[2*i], positions[2*i+1])`.
line_segments :: proc(g: ^Geometries, positions: []Vec3) -> Geometry_Id {
	n := (len(positions) / 2) * 2
	clear(&g.scratch.vertices)
	clear(&g.scratch.indices)
	table_grow(&g.scratch.vertices, n)
	table_grow_non_zero(&g.scratch.indices, n)
	for i in 0 ..< n {
		g.scratch.vertices[i] = {position = positions[i], normal = {0, 0, 1}}
		g.scratch.indices[i] = u32(i)
	}
	return geometry_add(g, g.scratch.vertices[:], g.scratch.indices[:], mode = .Lines)
}

// Connected polyline geometry `(positions[0]->positions[1]->...)` as LineSegments.
polyline :: proc(g: ^Geometries, positions: []Vec3, closed := false) -> Geometry_Id {
	n := len(positions)
	if n < 2 {
		return 0
	}
	segs := n if closed else n - 1
	clear(&g.scratch.vertices)
	clear(&g.scratch.indices)
	table_grow(&g.scratch.vertices, n)
	table_grow_non_zero(&g.scratch.indices, segs * 2)
	for p, i in positions {
		g.scratch.vertices[i] = {position = p, normal = {0, 0, 1}}
	}
	for i in 0 ..< segs {
		g.scratch.indices[i * 2] = u32(i)
		g.scratch.indices[i * 2 + 1] = u32((i + 1) % n)
	}
	return geometry_add(g, g.scratch.vertices[:], g.scratch.indices[:], mode = .Lines)
}

// WireframeGeometry(src): the edges of a triangle mesh as LineSegments.
wireframe :: proc(g: ^Geometries, src: Geometry_Id) -> Geometry_Id {
	verts, idx, ok := geometry_mesh(g, src)
	if !ok || len(idx) < 3 {
		return 0
	}
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	clear(&g.scratch.vertices)
	clear(&g.scratch.indices)
	append(&g.scratch.vertices, ..verts)
	// Each triangle's edges (a-b, b-c, c-a) by their ends, lower first, and
	// their place: sorted, an edge's first place keeps it, and the kept are
	// emitted in place order.
	Edge :: struct {
		ends: u64,
		at:   u32,
	}
	n := len(idx) / 3 * 3
	edges := make([]Edge, n, context.temp_allocator)
	for at in 0 ..< n {
		u, v := idx[at], idx[at + 1 if at % 3 < 2 else at - 2]
		edges[at] = {u64(min(u, v)) << 32 | u64(max(u, v)), u32(at)}
	}
	slice.sort_by(edges, proc(a, b: Edge) -> bool {
		return a.ends < b.ends || a.ends == b.ends && a.at < b.at
	})
	first := make([]bool, n, context.temp_allocator)
	kept := 0
	for e, i in edges {
		if i == 0 || e.ends != edges[i - 1].ends {
			first[e.at] = true
			kept += 1
		}
	}
	table_grow_non_zero(&g.scratch.indices, kept * 2)
	out := 0
	for keep, at in first {
		if keep {
			u, v := idx[at], idx[at + 1 if at % 3 < 2 else at - 2]
			g.scratch.indices[out], g.scratch.indices[out + 1] = min(u, v), max(u, v)
			out += 2
		}
	}
	return geometry_add(g, g.scratch.vertices[:], g.scratch.indices[:], mode = .Lines)
}

// Points geometry from 3D positions.
points :: proc(g: ^Geometries, positions: []Vec3) -> Geometry_Id {
	n := len(positions)
	clear(&g.scratch.vertices)
	clear(&g.scratch.indices)
	table_grow(&g.scratch.vertices, n)
	table_grow_non_zero(&g.scratch.indices, n)
	for p, i in positions {
		g.scratch.vertices[i] = {position = p, normal = {0, 0, 1}}
		g.scratch.indices[i] = u32(i)
	}
	return geometry_add(g, g.scratch.vertices[:], g.scratch.indices[:], mode = .Points)
}

// The geometry for a primitive's key, made the first time it is asked for.
primitive :: proc(g: ^Geometries, key: Geometry_Key) -> Geometry_Id {
	if id, ok := g.keys[key]; ok {
		return id
	}
	build := PRIMITIVES[key.kind]
	if build == nil {
		return 0
	}
	clear(&g.scratch.vertices)
	clear(&g.scratch.indices)
	build(key.params, &g.scratch.vertices, &g.scratch.indices)
	id := geometry_add(g, g.scratch.vertices[:], g.scratch.indices[:])
	g.keys[key] = id
	return id
}

// BoxGeometry(width, height, depth, widthSegments, heightSegments, depthSegments).
box :: proc(g: ^Geometries, width: f32 = 1, height: f32 = 1, depth: f32 = 1, width_segments := 1, height_segments := 1, depth_segments := 1) -> Geometry_Id {
	return primitive(g, {.Box, {width, height, depth, f32(max(width_segments, 1)), f32(max(height_segments, 1)), f32(max(depth_segments, 1)), 0}})
}

// SphereGeometry(radius, widthSegments, heightSegments, phiStart,
// phiLength, thetaStart, thetaLength): phi around Y (from -X toward +Z),
// theta down from +Y; less than the whole sphere when they cover less.
sphere :: proc(g: ^Geometries, radius: f32 = 1, width_segments := 32, height_segments := 16, phi_start: f32 = 0, phi_length: f32 = 2 * math.PI, theta_start: f32 = 0, theta_length: f32 = math.PI) -> Geometry_Id {
	return primitive(g, {.Sphere, {radius, f32(max(width_segments, 3)), f32(max(height_segments, 2)), phi_start, phi_length, theta_start, theta_length}})
}

// RoundedBoxGeometry(width, height, depth, segments, radius), three.js's
// addon: a box whose edges and corners are rounded by `radius` (at most
// half its least side) in `segments` steps (at least 1).
rounded_box :: proc(g: ^Geometries, width: f32 = 1, height: f32 = 1, depth: f32 = 1, segments := 2, radius: f32 = 0.1) -> Geometry_Id {
	return primitive(g, {.Rounded_Box, {width, height, depth, f32(max(segments, 1)), radius, 0, 0}})
}

// CircleGeometry(radius, segments, thetaStart, thetaLength): a disc, or a
// sector of one, in the XY plane facing +Z.
circle :: proc(g: ^Geometries, radius: f32 = 1, segments := 32, theta_start: f32 = 0, theta_length: f32 = 2 * math.PI) -> Geometry_Id {
	return primitive(g, {.Circle, {radius, f32(max(segments, 3)), theta_start, theta_length, 0, 0, 0}})
}

// RingGeometry(innerRadius, outerRadius, thetaSegments, phiSegments,
// thetaStart, thetaLength): an annulus, or a sector of one, in the XY
// plane facing +Z, in `phi_segments` rings.
ring :: proc(g: ^Geometries, inner_radius: f32 = 0.5, outer_radius: f32 = 1, theta_segments := 32, phi_segments := 1, theta_start: f32 = 0, theta_length: f32 = 2 * math.PI) -> Geometry_Id {
	return primitive(g, {.Ring, {inner_radius, outer_radius, f32(max(theta_segments, 3)), f32(max(phi_segments, 1)), theta_start, theta_length, 0}})
}

// LatheGeometry(points, segments, phiStart, phiLength): the profile
// `points` (x the radius, y the height) turned about Y. Its points are no
// key, so each call makes a geometry: keep the id. 0 with fewer than two
// points.
lathe :: proc(g: ^Geometries, points: []Vec2, segments := 12, phi_start: f32 = 0, phi_length: f32 = 2 * math.PI) -> Geometry_Id {
	n := len(points)
	if n < 2 {
		return 0
	}
	segs := max(segments, 1)
	length := clamp(phi_length, 0, 2 * math.PI)
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	// Each point's normal in the profile's plane: the first segment's, the
	// last's (as three.js, not normalized), or between two the sum of
	// theirs (longer segments weigh more).
	normals := make([]Vec2, n, context.temp_allocator)
	prev: Vec2
	for j in 0 ..< n {
		if j == n - 1 {
			normals[j] = prev
			continue
		}
		d := points[j + 1] - points[j]
		cur := Vec2{d.y, -d.x}
		normals[j] = linalg.normalize(cur if j == 0 else cur + prev)
		prev = cur
	}
	clear(&g.scratch.vertices)
	clear(&g.scratch.indices)
	table_grow(&g.scratch.vertices, (segs + 1) * n)
	table_grow_non_zero(&g.scratch.indices, segs * (n - 1) * 6)
	for i in 0 ..= segs {
		phi := phi_start + f32(i) * (1 / f32(segs)) * length
		s, c := math.sin(phi), math.cos(phi)
		for p, j in points {
			nj := normals[j]
			g.scratch.vertices[i * n + j] = {position = {p.x * s, p.y, p.x * c}, normal = {nj.x * s, nj.y, nj.x * c}, uv = {f32(i) / f32(segs), f32(j) / f32(n - 1)}}
		}
	}
	at := 0
	for i in 0 ..< segs {
		for j in 0 ..< n - 1 {
			a := u32(j + i * n)
			b, c, d := a + u32(n), a + u32(n) + 1, a + 1
			g.scratch.indices[at + 0], g.scratch.indices[at + 1], g.scratch.indices[at + 2] = a, b, d
			g.scratch.indices[at + 3], g.scratch.indices[at + 4], g.scratch.indices[at + 5] = c, d, b
			at += 6
		}
	}
	return geometry_add(g, g.scratch.vertices[:], g.scratch.indices[:])
}

// PlaneGeometry(width, height, widthSegments, heightSegments): in the XY
// plane, facing +Z.
plane :: proc(g: ^Geometries, width: f32 = 1, height: f32 = 1, width_segments := 1, height_segments := 1) -> Geometry_Id {
	return primitive(g, {.Plane, {width, height, f32(max(width_segments, 1)), f32(max(height_segments, 1)), 0, 0, 0}})
}

// CylinderGeometry(radiusTop, radiusBottom, height, radialSegments,
// heightSegments, openEnded): along Y, centred; radiusTop 0 is a cone.
cylinder :: proc(g: ^Geometries, radius_top: f32 = 1, radius_bottom: f32 = 1, height: f32 = 1, radial_segments := 32, height_segments := 1, open_ended := false) -> Geometry_Id {
	return primitive(g, {.Cylinder, {radius_top, radius_bottom, height, f32(max(radial_segments, 3)), f32(max(height_segments, 1)), 1 if open_ended else 0, 0}})
}

// CapsuleGeometry(radius, height, capSegments, radialSegments): along Y,
// `height` the straight middle (the caps add a radius at each end), as
// physics3d's capsule.
capsule :: proc(g: ^Geometries, radius: f32 = 1, height: f32 = 1, cap_segments := 4, radial_segments := 8) -> Geometry_Id {
	return primitive(g, {.Capsule, {radius, height, f32(max(cap_segments, 1)), f32(max(radial_segments, 3)), 0, 0, 0}})
}

// TorusGeometry(radius, tube, radialSegments, tubularSegments): in the XY
// plane around Z.
torus :: proc(g: ^Geometries, radius: f32 = 1, tube: f32 = 0.4, radial_segments := 12, tubular_segments := 48) -> Geometry_Id {
	return primitive(g, {.Torus, {radius, tube, f32(max(radial_segments, 3)), f32(max(tubular_segments, 3)), 0, 0, 0}})
}

// ---- builders (PRIMITIVES) --------------------------------------------------------------

@(private = "file")
build_box :: proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32) {
	w, h, d := p[0], p[1], p[2]
	sx, sy, sz := int(p[3]), int(p[4]), int(p[5])
	// One face: axes u, v across it, `w` the outward axis (three.js's
	// buildPlane: px, nx, py, ny, pz, nz).
	face :: proc(verts: ^[dynamic]Vertex, idx: ^[dynamic]u32, u, v, w: int, udir, vdir, wdir: f32, width, height, depth: f32, gx, gy: int) {
		base := u32(len(verts))
		for iy in 0 ..= gy {
			y := f32(iy) * height / f32(gy) - height / 2
			for ix in 0 ..= gx {
				x := f32(ix) * width / f32(gx) - width / 2
				p: Vec3
				p[u] = x * udir
				p[v] = y * vdir
				p[w] = depth / 2 * wdir
				n: Vec3
				n[w] = wdir
				append(verts, Vertex{position = p, normal = n, uv = {f32(ix) / f32(gx), 1 - f32(iy) / f32(gy)}})
			}
		}
		for iy in 0 ..< gy {
			for ix in 0 ..< gx {
				a := base + u32(ix + (gx + 1) * iy)
				b := base + u32(ix + (gx + 1) * (iy + 1))
				c := base + u32(ix + 1 + (gx + 1) * (iy + 1))
				e := base + u32(ix + 1 + (gx + 1) * iy)
				append(idx, a, b, e, b, c, e)
			}
		}
	}
	face(verts, idx, 2, 1, 0, -1, -1, 1, d, h, w, sz, sy) // +x
	face(verts, idx, 2, 1, 0, 1, -1, -1, d, h, w, sz, sy) // -x
	face(verts, idx, 0, 2, 1, 1, 1, 1, w, d, h, sx, sz) // +y
	face(verts, idx, 0, 2, 1, 1, -1, -1, w, d, h, sx, sz) // -y
	face(verts, idx, 0, 1, 2, 1, -1, 1, w, h, d, sx, sy) // +z
	face(verts, idx, 0, 1, 2, -1, -1, -1, w, h, d, sx, sy) // -z
}

@(private = "file")
build_sphere :: proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32) {
	r, ws, hs := p[0], int(p[1]), int(p[2])
	phi_start, phi_length, theta_start, theta_length := p[3], p[4], p[5], p[6]
	theta_end := min(theta_start + theta_length, math.PI)
	for iy in 0 ..= hs {
		v := f32(iy) / f32(hs)
		// A pole's row (three.js's): its uvs half a segment along, under
		// the middles of the triangles it closes.
		u_offset: f32
		if iy == 0 && theta_start == 0 {
			u_offset = 0.5 / f32(ws)
		} else if iy == hs && theta_end == math.PI {
			u_offset = -0.5 / f32(ws)
		}
		theta := theta_start + v * theta_length
		for ix in 0 ..= ws {
			u := f32(ix) / f32(ws)
			// three.js: x = -cos(phi) sin(theta), y = cos(theta), z = sin(phi) sin(theta).
			phi := phi_start + u * phi_length
			n := Vec3{-math.cos(phi) * math.sin(theta), math.cos(theta), math.sin(phi) * math.sin(theta)}
			append(verts, Vertex{position = n * r, normal = n, uv = {u + u_offset, 1 - v}})
		}
	}
	// A pole's row of triangles is left out where the sphere closes there.
	for iy in 0 ..< hs {
		for ix in 0 ..< ws {
			a := u32(iy * (ws + 1) + ix + 1)
			b := u32(iy * (ws + 1) + ix)
			c := u32((iy + 1) * (ws + 1) + ix)
			d := u32((iy + 1) * (ws + 1) + ix + 1)
			if iy != 0 || theta_start > 0 {
				append(idx, a, b, d)
			}
			if iy != hs - 1 || theta_end < math.PI {
				append(idx, b, c, d)
			}
		}
	}
}

// three.js's RoundedBoxGeometry: a unit box of 2 * segments + 1 steps a
// side, each vertex pushed out from its corner's centre by `radius` along
// its direction there, uvs running around the rounded edges. three.js
// lays the box's triangles out unindexed first; each face has vertices
// of its own, so indexed they come out the same.
@(private = "file")
build_rounded_box :: proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32) {
	size := Vec3{p[0], p[1], p[2]}
	steps := f32(2 * int(p[3]) + 1)
	r := max(min(size.x / 2, size.y / 2, size.z / 2, p[4]), 0)
	build_box({1, 1, 1, steps, steps, steps, 0}, verts, idx)
	half_step := 0.5 / steps
	corner := size / 2 - r
	face_verts := len(verts) / 6
	// How far along a face's uv axis a vertex is: around the arc of its
	// edge, or across the flat between (three.js's getUv), from the edge on
	// the axis's positive side when the vertex is on that side (`sign`, its
	// unit box position's: where an arc meets the flat the normal's part
	// along the axis is 0, and three.js's sign of it is rounding's).
	along :: proc "contextless" (face, n, sign: Vec3, uv_axis, flat_axis: int, r, side: f32) -> f32 {
		arc := 2 * math.PI * r / 4
		flat := max(side - 2 * r, 0)
		denom := arc + flat
		if denom <= 0 {
			return 0
		}
		t := n
		t[flat_axis] = 0
		t = linalg.normalize(t)
		arc_uv := 0.5 * arc / denom
		arc_angle := 1 - math.acos(clamp(linalg.dot(t, face), -1, 1)) / (math.PI / 4)
		if sign[uv_axis] > 0 {
			return arc_angle * arc_uv
		}
		return flat / denom + arc_uv + arc_uv * (1 - arc_angle)
	}
	X, Y, Z :: 0, 1, 2
	for &v, i in verts {
		sign := linalg.sign(v.position)
		n := linalg.normalize(v.position - sign * half_step)
		v.position = corner * sign + n * r
		v.normal = n
		switch i / face_verts {
		case 0: // +x
			v.uv = {along({1, 0, 0}, n, sign, Z, Y, r, size.z), 1 - along({1, 0, 0}, n, sign, Y, Z, r, size.y)}
		case 1: // -x
			v.uv = {1 - along({-1, 0, 0}, n, sign, Z, Y, r, size.z), 1 - along({-1, 0, 0}, n, sign, Y, Z, r, size.y)}
		case 2: // +y
			v.uv = {1 - along({0, 1, 0}, n, sign, X, Z, r, size.x), along({0, 1, 0}, n, sign, Z, X, r, size.z)}
		case 3: // -y
			v.uv = {1 - along({0, -1, 0}, n, sign, X, Z, r, size.x), 1 - along({0, -1, 0}, n, sign, Z, X, r, size.z)}
		case 4: // +z
			v.uv = {1 - along({0, 0, 1}, n, sign, X, Y, r, size.x), 1 - along({0, 0, 1}, n, sign, Y, X, r, size.y)}
		case: // -z
			v.uv = {along({0, 0, -1}, n, sign, X, Y, r, size.x), 1 - along({0, 0, -1}, n, sign, Y, X, r, size.y)}
		}
	}
}

@(private = "file")
build_circle :: proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32) {
	r, segs, start, length := p[0], int(p[1]), p[2], p[3]
	append(verts, Vertex{normal = {0, 0, 1}, uv = {0.5, 0.5}})
	for s in 0 ..= segs {
		a := start + f32(s) / f32(segs) * length
		c, sn := math.cos(a), math.sin(a)
		pos := Vec3{r * c, r * sn, 0}
		append(verts, Vertex{position = pos, normal = {0, 0, 1}, uv = {(c + 1) / 2, (sn + 1) / 2}})
	}
	for i in 1 ..= u32(segs) {
		append(idx, i, i + 1, 0)
	}
}

@(private = "file")
build_ring :: proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32) {
	inner, outer := p[0], p[1]
	ts, ps := int(p[2]), int(p[3])
	start, length := p[4], p[5]
	step := (outer - inner) / f32(ps)
	inv_outer := 1 / outer if outer != 0 else 0
	r := inner
	for _ in 0 ..= ps {
		for i in 0 ..= ts {
			a := start + f32(i) / f32(ts) * length
			pos := Vec3{r * math.cos(a), r * math.sin(a), 0}
			append(verts, Vertex{position = pos, normal = {0, 0, 1}, uv = {(pos.x * inv_outer + 1) / 2, (pos.y * inv_outer + 1) / 2}})
		}
		r += step
	}
	for j in 0 ..< ps {
		for i in 0 ..< ts {
			a := u32(i + j * (ts + 1))
			b, c, d := a + u32(ts) + 1, a + u32(ts) + 2, a + 1
			append(idx, a, b, d, b, c, d)
		}
	}
}

@(private = "file")
build_plane :: proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32) {
	w, h, gx, gy := p[0], p[1], int(p[2]), int(p[3])
	for iy in 0 ..= gy {
		y := f32(iy) * h / f32(gy) - h / 2
		for ix in 0 ..= gx {
			x := f32(ix) * w / f32(gx) - w / 2
			append(verts, Vertex{position = {x, -y, 0}, normal = {0, 0, 1}, uv = {f32(ix) / f32(gx), 1 - f32(iy) / f32(gy)}})
		}
	}
	for iy in 0 ..< gy {
		for ix in 0 ..< gx {
			a := u32(ix + (gx + 1) * iy)
			b := u32(ix + (gx + 1) * (iy + 1))
			c := u32(ix + 1 + (gx + 1) * (iy + 1))
			d := u32(ix + 1 + (gx + 1) * iy)
			append(idx, a, b, d, b, c, d)
		}
	}
}

@(private = "file")
build_cylinder :: proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32) {
	rt, rb, h := p[0], p[1], p[2]
	rs, hs, open := int(p[3]), int(p[4]), p[5] != 0
	slope := (rb - rt) / h if h != 0 else 0
	for iy in 0 ..= hs {
		v := f32(iy) / f32(hs)
		r := v * (rb - rt) + rt
		for ix in 0 ..= rs {
			u := f32(ix) / f32(rs)
			theta := u * 2 * math.PI
			s, c := math.sin(theta), math.cos(theta)
			n := linalg.normalize(Vec3{s, slope, c}) if h != 0 || rb == rt else Vec3{0, 1 if rb > rt else -1, 0}
			append(verts, Vertex{position = {r * s, -v * h + h / 2, r * c}, normal = n, uv = {u, 1 - v}})
		}
	}
	for ix in 0 ..< rs {
		for iy in 0 ..< hs {
			a := u32(iy * (rs + 1) + ix)
			b := u32((iy + 1) * (rs + 1) + ix)
			c := u32((iy + 1) * (rs + 1) + ix + 1)
			d := u32(iy * (rs + 1) + ix + 1)
			append(idx, a, b, d, b, c, d)
		}
	}
	if open {
		return
	}
	cap :: proc(verts: ^[dynamic]Vertex, idx: ^[dynamic]u32, top: bool, r, h: f32, rs: int) {
		if r <= 0 {
			return
		}
		sign: f32 = 1 if top else -1
		centre := u32(len(verts))
		append(verts, Vertex{position = {0, h / 2 * sign, 0}, normal = {0, sign, 0}, uv = {0.5, 0.5}})
		for ix in 0 ..= rs {
			theta := f32(ix) / f32(rs) * 2 * math.PI
			s, c := math.sin(theta), math.cos(theta)
			append(verts, Vertex{position = {r * s, h / 2 * sign, r * c}, normal = {0, sign, 0}, uv = {c * 0.5 + 0.5, s * 0.5 * sign + 0.5}})
		}
		for ix in 0 ..< rs {
			i := centre + 1 + u32(ix)
			if top {
				append(idx, i, i + 1, centre)
			} else {
				append(idx, i + 1, i, centre)
			}
		}
	}
	cap(verts, idx, true, rt, h, rs)
	cap(verts, idx, false, rb, h, rs)
}

@(private = "file")
build_torus :: proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32) {
	R, r, rs, ts := p[0], p[1], int(p[2]), int(p[3])
	for j in 0 ..= rs {
		for i in 0 ..= ts {
			u := f32(i) / f32(ts) * 2 * math.PI
			v := f32(j) / f32(rs) * 2 * math.PI
			pos := Vec3{(R + r * math.cos(v)) * math.cos(u), (R + r * math.cos(v)) * math.sin(u), r * math.sin(v)}
			centre := Vec3{R * math.cos(u), R * math.sin(u), 0}
			n := linalg.normalize(pos - centre) if r != 0 else Vec3{math.cos(v) * math.cos(u), math.cos(v) * math.sin(u), math.sin(v)}
			append(verts, Vertex{position = pos, normal = n, uv = {f32(i) / f32(ts), f32(j) / f32(rs)}})
		}
	}
	for j in 1 ..= rs {
		for i in 1 ..= ts {
			a := u32((ts + 1) * j + i - 1)
			b := u32((ts + 1) * (j - 1) + i - 1)
			c := u32((ts + 1) * (j - 1) + i)
			d := u32((ts + 1) * j + i)
			append(idx, a, b, d, b, c, d)
		}
	}
}

@(private = "file")
build_capsule :: proc(p: [PARAMS]f32, verts: ^[dynamic]Vertex, idx: ^[dynamic]u32) {
	r := max(p[0], 1e-5)
	half := max(p[1], 0) * 0.5
	cs := int(p[2])
	rs := int(p[3])
	// Rows from the top pole to the bottom one: cs on each cap, the two
	// equators joined by the straight middle.
	rows := 2 * cs + 1
	total := 2 * (r + half)
	for iy in 0 ..= rows {
		top := iy <= cs
		theta := f32(iy if top else iy - 1) / f32(2 * cs) * math.PI
		y := half if top else -half
		for ix in 0 ..= rs {
			u := f32(ix) / f32(rs)
			phi := u * 2 * math.PI
			n := Vec3{-math.cos(phi) * math.sin(theta), math.cos(theta), math.sin(phi) * math.sin(theta)}
			pos := n * r + Vec3{0, y, 0}
			append(verts, Vertex{position = pos, normal = n, uv = {u, (pos.y + r + half) / total}})
		}
	}
	for iy in 0 ..< rows {
		for ix in 0 ..< rs {
			a := u32(iy * (rs + 1) + ix + 1)
			b := u32(iy * (rs + 1) + ix)
			c := u32((iy + 1) * (rs + 1) + ix)
			d := u32((iy + 1) * (rs + 1) + ix + 1)
			if iy != 0 {
				append(idx, a, b, d)
			}
			if iy != rows - 1 {
				append(idx, b, c, d)
			}
		}
	}
}
