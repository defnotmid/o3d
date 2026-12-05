package o3d

import "core:math/linalg"
import "core:slice"
import "core:testing"
import curves "deps:ocurves"
import work "deps:oplat/work"

// testdata/usd_parts.usdz: tools/usd_fixture/make.py says what it holds.
@(private = "file")
USD_PARTS :: #load("testdata/usd_parts.usdz")

// The layer's tables and values, compressed arrays among them.
@(test)
test_usd_read_layer :: proc(t: ^testing.T) {
	z: Zip_Archive
	testing.expect_value(t, zip_open(&z, USD_PARTS), Zip_Error.None)
	defer zip_close(&z)
	bytes, ok := zip_read(&z, "parts.usdc")
	testing.expect(t, ok, "the layer is in the USDZ")
	l, err := usd_read_layer(bytes)
	defer usd_layer_destroy(&l)
	testing.expect_value(t, err, Usd_Error.None)

	token :: proc(l: ^Usd_Layer, s: string) -> i32 {
		for t, i in l.tokens {
			if t == s {
				return i32(i)
			}
		}
		return -1
	}
	path :: proc(l: ^Usd_Layer, names: []string, property := "") -> i32 {
		p := l.root
		for n in names {
			p = usd_child(l, p, token(l, n), false)
		}
		return usd_child(l, p, token(l, property), true) if property != "" else p
	}
	grid := path(&l, {"World", "Grid"})
	testing.expect(t, grid >= 0 && l.specs[l.paths[grid].spec].type == .Prim, "/World/Grid is a prim")

	// 100 face vertex indices (compressed ints) and 32 floats.
	ints: [dynamic]i64
	defer delete(ints)
	rep, has := usd_field(&l, l.paths[path(&l, {"World", "Grid"}, "faceVertexIndices")].spec, .Default)
	testing.expect(t, has && usd_rep_is_array(rep), "an array default")
	testing.expect(t, usd_ints(&l, rep, &ints), "ints read")
	testing.expect_value(t, len(ints), 100)
	sum: i64
	for v in ints {
		sum += v
	}
	testing.expect_value(t, sum, 1750) // each quad's corners sum to 4(6y + x) + 14
	floats: [dynamic]f32
	defer delete(floats)
	rep, _ = usd_field(&l, l.paths[path(&l, {"World", "Grid"}, "weights")].spec, .Default)
	comps, fok := usd_floats(&l, rep, &floats)
	testing.expect(t, fok && comps == 1 && len(floats) == 32 && floats[31] == 15.5, "32 floats, i / 2")

	// A token and the stage's metadata.
	rep, _ = usd_field(&l, l.paths[l.root].spec, .Up_Axis)
	axis, _ := usd_string(&l, rep)
	testing.expect_value(t, axis, "Z")
	rep, _ = usd_field(&l, l.paths[l.root].spec, .Meters_Per_Unit)
	meters, _ := usd_number(&l, rep)
	testing.expect_value(t, meters, 0.01)
}

// Composition, transforms, subsets, bindings, materials and textures.
@(test)
test_usd_parse :: proc(t: ^testing.T) {
	geos: Geometries
	defer geometries_destroy(&geos)
	textures: Textures
	defer textures_destroy(&textures)
	m, err := usd_parse(USD_PARTS, &geos, &textures)
	defer model_destroy(&m)
	testing.expect_value(t, err, Usd_Error.None)
	testing.expect(t, len(m.warnings) == 1 && m.warnings[0] == "a USD mesh's normals say uniform but their count is faceVarying's: read as faceVarying", "the mislabeled normals are named")

	a, b := model_node(&m, "A"), model_node(&m, "B")
	testing.expect(t, a != 0 && b != 0, "instances by name")
	red, net := model_material(&m, "Red"), model_material(&m, "Net")
	testing.expect(t, red != 0 && net != 0, "materials by name")

	scene: Scene
	defer scene_destroy(&scene)
	gltf_draw(&scene, &m)
	// Each instance's Part: the subset's quad bound to Red, the triangle to
	// the instance's own (B's Net, A none). B's Part shares A's geometry.
	part_of :: proc(m: ^Model, parent: Model_Node_Id) -> int {
		for i in 0 ..< len(m.nodes) {
			if m.nodes.parent[i] == i32(parent) - 1 && m.nodes.name[i] == "Part" {
				return i
			}
		}
		return -1
	}
	pa, pb := part_of(&m, a), part_of(&m, b)
	testing.expect(t, pa >= 0 && pb >= 0, "each instance has its prototype's Part")
	ma, mb := m.meshes[m.nodes.mesh[pa]], m.meshes[m.nodes.mesh[pb]]
	testing.expect(t, ma.primitive_count == 2 && mb.primitive_count == 2, "a primitive per part")
	prim_a := m.primitives[ma.first_primitive:][:2]
	prim_b := m.primitives[mb.first_primitive:][:2]
	testing.expect(t, prim_a[0].geometry == prim_b[0].geometry && prim_a[1].geometry == prim_b[1].geometry, "instances share geometry")
	testing.expect(t, prim_a[0].material_id == red && prim_b[0].material_id == red, "the subset's binding")
	testing.expect(t, prim_a[1].material_id == 0 && prim_b[1].material_id == net, "the instance's own binding")
	testing.expect_value(t, prim_a[0].material.roughness, f32(0.25))
	testing.expect(t, linalg.length(prim_a[0].material.color - Vec3{1, 0, 0}) < 1e-6, "Red's colour")

	// A's ops (translate, rotate 90 about z, scale 2) in centimeters, Z up:
	// the prototype's (1, 0, 0) is (10, 2, 0) on the stage, (0.1, 0, -0.02)
	// in o3d's meters, Y up.
	world := model_node_world(&m, Model_Node_Id(pa + 1))
	p := (world * Vec4{1, 0, 0, 1}).xyz
	testing.expect(t, linalg.length(p - Vec3{0.1, 0, -0.02}) < 1e-6, "transform ops, units and axis")
	// B's translate has only time samples: the first, (0, 50, 0).
	p = (model_node_world(&m, Model_Node_Id(pb + 1)) * Vec4{0, 0, 0, 1}).xyz
	testing.expect(t, linalg.length(p - Vec3{0, 0, -0.5}) < 1e-6, "the first time sample")

	// Face-varying indexed st: the quad's corners (0,0) (1,0) (1,1) (0,1),
	// a vertex each, shared by its two triangles.
	g, _ := geometry_get(&geos, prim_a[0].geometry)
	quad := geos.vertices[g.first_vertex:][:g.vertex_count]
	qi := geos.indices[g.first_index:][:g.index_count]
	testing.expect(t, len(quad) == 4 && len(qi) == 6, "a vertex a corner")
	testing.expect(t, quad[qi[0]].uv == {0, 0} && quad[qi[1]].uv == {1, 0} && quad[qi[2]].uv == {1, 1} && quad[qi[5]].uv == {0, 1}, "uvs by their indices")
	testing.expect(t, linalg.length(quad[0].normal - Vec3{0, 0, 1}) < 1e-6, "smooth normals without authored ones")

	// Net: the colour texture, and the mask's red channel as the alpha map's
	// green, through the UsdTransform2d (scale (2, 3), translation (0.5,
	// 0.25): glTF's offset (0.5, 1 - 0.25 - 3)), cut at 0.5.
	nm := prim_b[1].material
	testing.expect(t, nm.color_map != 0 && nm.alpha_map != 0, "colour and alpha maps")
	testing.expect(t, .Alpha_Mask in nm.flags && nm.alpha_cutoff == 0.5, "opacityThreshold cuts")
	testing.expect_value(t, nm.alpha_transform, Texture_Transform{scale = {2, 3}, offset = {0.5, -2.25}})
	mask, _ := texture_get(&textures, nm.alpha_map)
	top := textures.texels[mask.mips[0]]
	bottom := textures.texels[mask.mips[0] + 2]
	testing.expect(t, top.g == 255 && bottom.g == 0, "the red channel, read where o3d reads alpha (green)")

	// Normals said uniform, one a corner: read per corner (corners 2, 1, 0
	// take (1, 0, 0), (0, 1, 0), (0, 0, 1) in that order; the fan keeps it).
	odd := model_node(&m, "Mislabeled")
	og, _ := geometry_get(&geos, m.primitives[m.meshes[m.nodes.mesh[odd - 1]].first_primitive].geometry)
	ov := geos.vertices[og.first_vertex:][:og.vertex_count]
	testing.expect(t, len(ov) == 3 && ov[0].normal == {1, 0, 0} && ov[1].normal == {0, 1, 0} && ov[2].normal == {0, 0, 1}, "normals per corner")
	testing.expect(t, ov[0].position == {1, 2, 0}, "corner 0 is point 2")

	// The grid: no material, its display colour.
	grid := model_node(&m, "Grid")
	gm := m.primitives[m.meshes[m.nodes.mesh[grid - 1]].first_primitive].material
	testing.expect(t, abs(gm.color.g - linear_to_srgb(0.5)) < 1e-6 && gm.color.r == 0, "displayColor")
}

@(test)
test_usd_errors :: proc(t: ^testing.T) {
	geos: Geometries
	defer geometries_destroy(&geos)
	parse :: proc(bytes: []u8, geos: ^Geometries, limits: ^Limits = nil) -> Usd_Error {
		m, err := usd_parse(bytes, geos, limits = limits)
		model_destroy(&m)
		return err
	}
	testing.expect_value(t, parse(nil, &geos), Usd_Error.Empty)
	testing.expect_value(t, parse(transmute([]u8)string("#usda 1.0\n"), &geos), Usd_Error.Not_Usdc)
	z: Zip_Archive
	zip_open(&z, USD_PARTS)
	defer zip_close(&z)
	layer, _ := zip_read(&z, "parts.usdc")
	testing.expect_value(t, parse(layer[:len(layer) - 100], &geos), Usd_Error.Invalid)
	old := make([]u8, len(layer), context.temp_allocator)
	copy(old, layer)
	old[9] = 3 // version 0.3.0
	testing.expect_value(t, parse(old, &geos), Usd_Error.Unsupported_Version)
	// A USDZ with only its textures.
	no_layer := make([]u8, len(USD_PARTS), context.temp_allocator)
	copy(no_layer, USD_PARTS)
	// Rename the layer, in its local header and the central directory.
	for i in 0 ..< len(no_layer) - 10 {
		if string(no_layer[i:][:10]) == "parts.usdc" {
			no_layer[i + 6] = 'x'
		}
	}
	testing.expect_value(t, parse(no_layer, &geos), Usd_Error.No_Layer)
	// Past the values limit: the file is not read.
	limits := DEFAULT_LIMITS
	limits[.Gltf_Values] = 64
	testing.expect_value(t, parse(USD_PARTS, &geos, &limits), Usd_Error.Limit)
}

// model_bounds: the fixture's rest-pose box, from its nodes' transforms,
// the stage's centimeters and Z up (stage x 0..10, y 0..51 (B at y 50),
// z 0 -> o3d x 0..0.1, y 0, z -0.51..0).
@(test)
test_usd_model_bounds :: proc(t: ^testing.T) {
	geos: Geometries
	defer geometries_destroy(&geos)
	m, err := usd_parse(USD_PARTS, &geos)
	defer model_destroy(&m)
	testing.expect_value(t, err, Usd_Error.None)
	lo, hi, ok := model_bounds(&m, &geos)
	testing.expect(t, ok, "it has geometry")
	testing.expectf(t, linalg.length(lo - Vec3{0, 0, -0.51}) < 1e-5 && linalg.length(hi - Vec3{0.1, 0, 0}) < 1e-5, "box %v .. %v", lo, hi)
}

// A load counts what it adds before it adds it: the tables it fills grow
// once, to just that, so a caller's arena holds no outgrown copy of them.
@(test)
test_load_grows_tables_once :: proc(t: ^testing.T) {
	exact :: proc(t: ^testing.T, geos: ^Geometries, textures: ^Textures, what: string) {
		testing.expectf(t, len(geos.vertices) > 0 && cap(geos.vertices) == len(geos.vertices), "%s: vertices %d of %d", what, len(geos.vertices), cap(geos.vertices))
		testing.expectf(t, len(geos.indices) > 0 && cap(geos.indices) == len(geos.indices), "%s: indices %d of %d", what, len(geos.indices), cap(geos.indices))
		testing.expectf(t, cap(textures.texels) == len(textures.texels), "%s: texels %d of %d", what, len(textures.texels), cap(textures.texels))
		testing.expectf(t, cap(textures.list) == len(textures.list), "%s: textures %d of %d", what, len(textures.list), cap(textures.list))
	}
	{
		geos: Geometries
		defer geometries_destroy(&geos)
		textures: Textures
		defer textures_destroy(&textures)
		m, err := usd_parse(USD_PARTS, &geos, &textures)
		defer model_destroy(&m)
		testing.expect_value(t, err, Usd_Error.None)
		testing.expect(t, len(textures.list) > 0, "the USD has textures")
		exact(t, &geos, &textures, "USD")
	}
	{
		geos: Geometries
		defer geometries_destroy(&geos)
		textures: Textures
		defer textures_destroy(&textures)
		m, err := obj_parse(transmute([]u8)string(OBJ_QUADS), &geos, &textures)
		defer model_destroy(&m)
		testing.expect_value(t, err, Obj_Error.None)
		testing.expect_value(t, len(geos.list), 2)
		exact(t, &geos, &textures, "OBJ")
	}
}

// Two groups, the second with vertex colours (a palette texture).
@(private = "file")
OBJ_QUADS :: `v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1 1 0 0
v 1 0 1 0 1 0
v 1 1 1 0 0 1
o a
f 1 2 3 4
o b
f 5 6 7
`

// A load told to stop (work.stopped()) returns Stopped, not a model with
// the rest missing, and leaves the tables as it found them.
@(test)
test_load_stopped :: proc(t: ^testing.T) {
	Load :: struct {
		geos:     Geometries,
		textures: Textures,
		usd:      Usd_Error,
		obj:      Obj_Error,
		gltf:     Gltf_Error,
		left:     int,
	}
	load: Load
	defer geometries_destroy(&load.geos)
	defer textures_destroy(&load.textures)
	// The tables hold something already: a stopped load leaves it alone.
	quad := geometry_add(&load.geos, {{position = {0, 0, 0}}, {position = {1, 0, 0}}, {position = {0, 1, 0}}}, {0, 1, 2})
	testing.expect(t, quad != 0)
	stop := true
	work.run_lanes(1, proc(data: rawptr) {
		load := (^Load)(data)
		m: Model
		m, load.usd = usd_parse(USD_PARTS, &load.geos, &load.textures)
		model_destroy(&m)
		m, load.obj = obj_parse(transmute([]u8)string(OBJ_QUADS), &load.geos, &load.textures)
		model_destroy(&m)
		m, load.gltf = gltf_parse(transmute([]u8)string(`{"asset": {"version": "2.0"}}`), &load.geos, &load.textures)
		model_destroy(&m)
		load.left = len(load.geos.vertices) + len(load.geos.indices) + len(load.geos.list) + len(load.textures.list) + len(load.textures.texels)
	}, &load, &stop)
	testing.expect_value(t, load.usd, Usd_Error.Stopped)
	testing.expect_value(t, load.obj, Obj_Error.Stopped)
	testing.expect_value(t, load.gltf, Gltf_Error.Stopped)
	testing.expect_value(t, load.left, 3 + 3 + 1)
}

// Two loaded models, each with tables of its own, appended to a set that
// holds a triangle and a texture already: each merged model's primitives
// name the same vertices, indices and maps in the destination, a source's
// exact shape keeps its curves, and both draw the frames the sources draw.
@(test)
test_model_append :: proc(t: ^testing.T) {
	geos_a, geos_b, geos: Geometries
	textures_a, textures_b, textures: Textures
	defer {
		geometries_destroy(&geos_a)
		geometries_destroy(&geos_b)
		geometries_destroy(&geos)
		textures_destroy(&textures_a)
		textures_destroy(&textures_b)
		textures_destroy(&textures)
	}
	a, err_a := usd_parse(USD_PARTS, &geos_a, &textures_a)
	defer model_destroy(&a)
	testing.expect_value(t, err_a, Usd_Error.None)
	b, err_b := obj_parse(transmute([]u8)string(OBJ_QUADS), &geos_b, &textures_b)
	defer model_destroy(&b)
	testing.expect_value(t, err_b, Obj_Error.None)
	p: curves.Contours
	defer curves.contours_destroy(&p)
	curves.contours_begin(&p, {-0.5, -0.5})
	curves.contours_line(&p, {0.5, -0.5})
	curves.contours_line(&p, {0, 0.6})
	curves.contours_end(&p, true, false)
	shape_b := exact_shape_geometry(&geos_b, &p)
	testing.expect(t, shape_b != 0 && len(textures_a.list) > 0 && len(textures_b.list) > 0, "the sources have a shape and textures")

	triangle := geometry_add(&geos, {{position = {0, 0, 0}}, {position = {1, 0, 0}}, {position = {0, 1, 0}}}, {0, 1, 2})
	white := texture_add(&textures, {255, 255, 255, 255}, 1, 1)
	testing.expect(t, triangle == 1 && white == 1, "the destination holds something")

	sources := [2]Model_Source{{&a, &geos_a, &textures_a}, {&b, &geos_b, &textures_b}}
	merged: [2]Model
	testing.expect(t, !model_append(&geos, &textures, sources[:], merged[:1]), "one model a source")
	testing.expect(t, !model_append(&geos_a, &textures, sources[:], merged[:]), "a source is not the destination")
	testing.expect_value(t, len(geos.list), 1)
	testing.expect(t, model_append(&geos, &textures, sources[:], merged[:]), "appended")
	defer for &m in merged {
		model_destroy(&m)
	}
	testing.expect_value(t, len(geos.list), 1 + len(geos_a.list) + len(geos_b.list))
	testing.expect_value(t, len(geos.vertices), 3 + len(geos_a.vertices) + len(geos_b.vertices))
	testing.expect_value(t, len(textures.list), 1 + len(textures_a.list) + len(textures_b.list))

	SIZE :: 48
	sw: Software
	defer software_destroy(&sw)
	frame :: proc(sw: ^Software, m: ^Model, geos: ^Geometries, textures: ^Textures, shape: Geometry_Id) -> []u8 {
		scene: Scene
		defer scene_destroy(&scene)
		lo, hi, _ := model_bounds(m, geos)
		mid := (lo + hi) / 2
		reach := linalg.length(hi - lo) + 1
		scene.camera = {position = mid + {0.3, 0.5, 1} * reach, target = mid, orthographic = true, height = reach, near = 0.1, far = 10 * reach}
		gltf_draw(&scene, m)
		if shape != 0 {
			material := MATERIAL_DEFAULT
			material.side = .Double
			append(&scene.draws, Draw{geometry = shape, model = linalg.matrix4_translate(mid), material = material})
		}
		return slice.clone(software_render(sw, &scene, geos, nil, SIZE, SIZE, textures), context.temp_allocator)
	}
	first_geometry := [2]Geometry_Id{1, 1 + Geometry_Id(len(geos_a.list))}
	for s, si in sources {
		m := &merged[si]
		testing.expect_value(t, len(m.primitives), len(s.model.primitives))
		testing.expect_value(t, len(m.nodes), len(s.model.nodes))
		for prim, pi in m.primitives {
			from := s.model.primitives[pi]
			testing.expect_value(t, prim.geometry, from.geometry + first_geometry[si])
			vertices, indices, _ := geometry_mesh(&geos, prim.geometry)
			from_vertices, from_indices, _ := geometry_mesh(s.geos, from.geometry)
			testing.expectf(t, slice.equal(slice.to_bytes(vertices), slice.to_bytes(from_vertices)) && slice.equal(indices, from_indices), "model %d primitive %d: the same mesh", si, pi)
			tex, has := texture_get(&textures, prim.material.color_map)
			from_tex, from_has := texture_get(s.textures, from.material.color_map)
			testing.expect_value(t, has, from_has)
			if has && from_has {
				testing.expect_value(t, tex.levels, from_tex.levels)
				for l in 0 ..< tex.levels {
					n := max(tex.width >> l, 1) * max(tex.height >> l, 1)
					testing.expectf(t, slice.equal(textures.texels[tex.mips[l]:][:n], s.textures.texels[from_tex.mips[l]:][:n]), "model %d primitive %d: level %d", si, pi, l)
				}
			}
		}
		shape, from_shape: Geometry_Id
		if si == 1 {
			shape, from_shape = shape_b + first_geometry[si], shape_b
		}
		want := frame(&sw, s.model, s.geos, s.textures, from_shape)
		got := frame(&sw, m, &geos, &textures, shape)
		lit := 0
		for px in want {
			lit += int(px != 0)
		}
		testing.expectf(t, lit > 0 && slice.equal(want, got), "model %d: the frame the source draws (%d bytes lit)", si, lit)
	}
}
