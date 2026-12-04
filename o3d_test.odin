package o3d

import "core:math"
import "core:math/linalg"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:testing"
import work "deps:oplat/work"

// Every primitive's triangles wind counter-clockwise seen from outside: the
// face normal agrees with the vertex normals. They share one vertex and index
// array, each geometry's indices counting from its first vertex.
@(test)
test_primitive_winding :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	ids := []Geometry_Id{box(&g, 1, 2, 3, 2, 2, 2), sphere(&g, 1, 16, 8), plane(&g, 2, 1, 3, 2), cylinder(&g, 0.5, 1, 2, 12), cylinder(&g, 0, 1, 1, 8), torus(&g, 1, 0.3, 8, 16), capsule(&g, 0.5, 1, 4, 8)}
	names := []string{"box", "sphere", "plane", "cylinder", "cone", "torus", "capsule"}
	for id, n in ids {
		vertices, indices, ok := geometry_mesh(&g, id)
		testing.expect(t, ok)
		bad := 0
		for i := 0; i + 2 < len(indices); i += 3 {
			a, b, c := vertices[indices[i]], vertices[indices[i + 1]], vertices[indices[i + 2]]
			face := linalg.cross(b.position - a.position, c.position - a.position)
			if linalg.length(face) < 1e-9 {
				continue // a sphere's pole sliver
			}
			if linalg.dot(face, a.normal + b.normal + c.normal) <= 0 {
				bad += 1
			}
		}
		testing.expectf(t, bad == 0, "%s: %d triangles wound inward", names[n], bad)
	}
	// The same parameters are the same geometry, and the key alone makes it.
	testing.expect_value(t, box(&g, 1, 2, 3, 2, 2, 2), ids[0])
	testing.expect_value(t, primitive(&g, {.Box, {1, 2, 3, 2, 2, 2, 0}}), ids[0])
	testing.expect_value(t, primitive(&g, {.None, {}}), Geometry_Id(0))
}

// compose matches three.js: a quarter turn about Y takes +X to -Z.
@(test)
test_compose :: proc(t: ^testing.T) {
	m := compose({1, 2, 3}, {0, math.PI / 2, 0}, {2, 2, 2})
	p := m * Vec4{1, 0, 0, 1}
	testing.expectf(t, linalg.length(p.xyz - Vec3{1, 2, 1}) < 1e-5, "got %v", p)
	// The camera at +Z looking at the origin puts the origin in the middle
	// of the view, in front (depth between 0 and 1).
	view, proj := camera_matrices(CAMERA_DEFAULT, 100, 100)
	c := proj * view * Vec4{0, 0, 0, 1}
	testing.expect(t, abs(c.x / c.w) < 1e-6 && abs(c.y / c.w) < 1e-6 && c.z / c.w > 0 && c.z / c.w < 1)
}

// A white sphere lit from the upper left: lit on that side, dark on the
// other, transparent around it.
@(test)
test_software_sphere :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 4}, fov = 40, near = 0.1, far = 100}
	append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 3, position = {-1, 1, 1}})
	m := MATERIAL_DEFAULT
	m.roughness = 0.6
	append(&scene.draws, Draw{sphere(&g, 1, 48, 24), compose(), m})
	s: Software
	defer software_destroy(&s)
	W :: 96
	px := software_render(&s, &scene, &g, nil, W, W)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	testing.expect_value(t, at(px, 2, 2), [4]u8{0, 0, 0, 0})
	lit, dark := at(px, W / 2 - 14, W / 2 - 14), at(px, W / 2 + 22, W / 2 + 22)
	testing.expectf(t, lit[3] == 255 && lit[0] > 150, "lit side %v", lit)
	testing.expectf(t, dark[3] == 255 && dark[0] < 40, "dark side %v", dark)
	// The edge is anti-aliased: pixels on it are partly covered.
	partial := 0
	for i in 0 ..< W * W {
		a := px[i * 4 + 3]
		partial += 1 if a > 0 && a < 255 else 0
	}
	testing.expectf(t, partial > 50, "%d partly covered pixels", partial)
}

// A transparent box in front of an opaque one shows both.
@(test)
test_software_transparent :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	red, glass := MATERIAL_DEFAULT, MATERIAL_DEFAULT
	red.flags, red.color = {.Basic}, {1, 0, 0}
	glass.flags, glass.color, glass.opacity = {.Basic, .Transparent}, {0, 0, 1}, 0.5
	// The glass is listed first: it is still drawn after the opaque box.
	append(&scene.draws, Draw{plane(&g, 1, 1), compose({0, 0, 1}), glass})
	append(&scene.draws, Draw{plane(&g, 1, 1), compose(), red})
	s: Software
	defer software_destroy(&s)
	px := software_render(&s, &scene, &g, nil, 64, 64)
	i := (32 * 64 + 32) * 4
	testing.expectf(t, px[i] > 100 && px[i + 2] > 100 && px[i + 3] == 255, "%v", px[i:i + 4])
}

// Drawn on lanes, a frame is the same bytes as drawn on the caller: the
// chunks (a sphere of more than CHUNK_TRIS triangles makes several) and the
// bands keep the drawing order, blending included.
@(test)
test_software_lanes :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 1, 5}, fov = 50, near = 0.1, far = 100}
	append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 2.5, position = {2, 3, 2}})
	append(&scene.lights, Light{kind = .Hemisphere, color = {0.8, 0.9, 1}, ground = {0.3, 0.2, 0.2}, intensity = 1})
	big := sphere(&g, 1.2, 128, 64)
	vertices, indices, _ := geometry_mesh(&g, big)
	testing.expect(t, len(indices) / 3 > CHUNK_TRIS && len(vertices) > 0)
	solid, glass := MATERIAL_DEFAULT, MATERIAL_DEFAULT
	solid.color, solid.roughness = {0.9, 0.4, 0.3}, 0.4
	glass.color, glass.opacity, glass.flags, glass.side = {0.3, 0.6, 1}, 0.5, {.Transparent}, .Double
	append(&scene.draws, Draw{big, compose(), solid})
	for i in 0 ..< 12 {
		x := f32(i % 4) - 1.5
		y := f32(i / 4) - 0.5
		append(&scene.draws, Draw{box(&g, 0.5, 0.5, 0.5), compose({x, y, 1.5}, {0.3, f32(i), 0}), glass if i % 3 == 0 else solid})
	}
	W, H :: 200, 150
	alone, pooled: Software
	defer software_destroy(&alone)
	defer software_destroy(&pooled)
	want := software_render(&alone, &scene, &g, nil, W, H)
	differing :: proc(got, want: []u8) -> (differ: int) {
		if len(got) != len(want) {
			return max(len(got), len(want))
		}
		for i in 0 ..< len(want) {
			differ += 1 if got[i] != want[i] else 0
		}
		return
	}
	// One renderer on 2 lanes, then 4 (its per-lane tables grow), then as
	// many as the machine has; each twice, the second frame reusing the
	// chunks' lists.
	for lanes in ([3]int{2, 4, work.default_threads() + 1}) {
		for _ in 0 ..< 2 {
			got := render_on_lanes(t, lanes, &pooled, &scene, &g, nil, W, H)
			testing.expectf(t, differing(got, want) == 0, "%d bytes differ on %d lanes", differing(got, want), lanes)
		}
	}
	// Stopped lanes, four and one: the frame ends at the stop (no band
	// counts summed from chunks not transformed: the last frame's lists are
	// still there) and every lane returns nil; the next frame is the same
	// bytes again.
	for lanes in ([2]int{4, 1}) {
		refs := len(pooled.band_tris)
		stop := true
		got := render_on_lanes(t, lanes, &pooled, &scene, &g, nil, W, H, stop = &stop)
		testing.expectf(t, got == nil, "a stopped render returned %d bytes (%d lanes)", len(got), lanes)
		testing.expectf(t, len(pooled.band_tris) == refs, "a stopped render listed %d band refs where the last frame had %d (%d lanes)", len(pooled.band_tris), refs, lanes)
		got = render_on_lanes(t, lanes, &pooled, &scene, &g, nil, W, H)
		testing.expectf(t, differing(got, want) == 0, "after a stopped render, %d bytes differ (%d lanes)", differing(got, want), lanes)
	}
}

// software_render on `lanes` lanes (work.run_lanes), each lane calling it
// with the same arguments: lane 0's frame, which every lane must return.
render_on_lanes :: proc(t: ^testing.T, lanes: int, s: ^Software, scene: ^Scene, g: ^Geometries, shaders: ^Shaders, width, height: int, textures: ^Textures = nil, stop: ^bool = nil) -> []u8 {
	Render :: struct {
		s:             ^Software,
		scene:         ^Scene,
		g:             ^Geometries,
		shaders:       ^Shaders,
		textures:      ^Textures,
		width, height: int,
		got:           []u8,
		others:        int, // atomic: lanes that returned another slice
	}
	r := Render{s = s, scene = scene, g = g, shaders = shaders, textures = textures, width = width, height = height}
	work.run_lanes(lanes, proc(data: rawptr) {
		r := (^Render)(data)
		got := software_render(r.s, r.scene, r.g, r.shaders, r.width, r.height, r.textures)
		lane, _ := work.lane_here()
		if lane == 0 {
			r.got = got
		}
		work.lane_sync()
		if lane != 0 && (raw_data(got) != raw_data(r.got) || len(got) != len(r.got)) {
			sync.atomic_add(&r.others, 1)
		}
	}, &r, stop)
	testing.expect_value(t, sync.atomic_load(&r.others), 0)
	return r.got
}

// lane_take shares every item of a phase among the lanes exactly once,
// phase after phase; motion_blur on lanes is the same bytes as alone.
@(test)
test_phases_on_lanes :: proc(t: ^testing.T) {
	LANES :: 4
	COUNT :: 1000
	PHASES :: 3
	Sum :: struct {
		next:  [PHASES]int, // atomic
		seen:  [COUNT]int, // atomic
		lanes: [LANES]int, // atomic: items each lane took
	}
	sum := new(Sum)
	defer free(sum)
	work.run_lanes(LANES, proc(data: rawptr) {
		sum := (^Sum)(data)
		lane, _ := work.lane_here()
		for k in 0 ..< PHASES {
			for {
				i := lane_take(&sum.next[k], COUNT) or_break
				sync.atomic_add(&sum.seen[i], 1)
				sync.atomic_add(&sum.lanes[lane], 1)
			}
			work.lane_sync()
		}
	}, sum)
	total := 0
	for n in sum.lanes {
		total += n
	}
	testing.expect_value(t, total, PHASES * COUNT)
	for n, i in sum.seen {
		if n != PHASES {
			testing.expectf(t, false, "item %d ran %d times in %d phases", i, n, PHASES)
			break
		}
	}

	W, H :: 96, 64
	Blur :: struct {
		tables:   Motion_Tables,
		color:    [W * H][4]f32,
		velocity: [W * H][2]f32,
		nearness: [W * H]f32,
		out:      [W * H][4]f32,
	}
	blurs := make([]Blur, 2)
	defer delete(blurs)
	for &b in blurs {
		for i in 0 ..< W * H {
			x, y := i % W, i / W
			b.color[i] = {f32(x % 7) / 7, f32(y % 5) / 5, f32((x + y) % 3) / 3, 1}
			b.velocity[i] = {6 if y > H / 2 else 0, 0}
			b.nearness[i] = -1 if x > W / 2 else -2
		}
	}
	defer for &b in blurs {
		motion_tables_destroy(&b.tables)
	}
	blur :: proc(data: rawptr) {
		b := (^Blur)(data)
		motion_blur(&b.tables, b.color[:], b.velocity[:], b.nearness[:], W, H, {max_blur = 10, depth_scale = 1}, b.out[:])
	}
	blur(&blurs[0])
	work.run_lanes(LANES, blur, &blurs[1])
	testing.expect(t, blurs[0].out == blurs[1].out, "motion_blur on lanes differs from alone")
}

@(test)
test_draw_order_culls :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene) // the camera at +5 Z looking at the origin
	ball := sphere(&g, 1, 8, 4)
	m, glass := MATERIAL_DEFAULT, MATERIAL_DEFAULT
	glass.opacity, glass.flags = 0.5, {.Transparent}
	append(&scene.draws, Draw{ball, compose(), m}) // in view
	append(&scene.draws, Draw{ball, compose({0, 0, 10}), m}) // behind the camera
	append(&scene.draws, Draw{ball, compose({20, 0, 0}), m}) // far to the side
	append(&scene.draws, Draw{99, compose(), m}) // no such geometry
	append(&scene.draws, Draw{ball, compose({4, 0, 0}, {}, {3, 3, 3}), m}) // off centre, scaled into view
	append(&scene.draws, Draw{ball, compose({0, 0, 1}), glass}) // in view, blended: last
	view, proj := camera_matrices(scene.camera, 100, 100)
	order: [dynamic]int
	defer delete(order)
	exp: Expanded_Draws
	defer expanded_draws_destroy(&exp)
	draw_order(expand_draws(&exp, &scene, &g, view, proj, 100, 100), &g, nil, view, proj, &order, &exp)
	testing.expectf(t, slice_equal(order[:], []int{0, 4, 5}), "order %v", order)
}

// draw_order lists the opaque draws, then the transmissive ones, then the
// blended, each of the last two far to near, draws at one depth in the
// order the scene lists them: as an insertion sort by depth would.
@(test)
test_draw_order_sorts :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene) // the camera at +5 Z looking at the origin
	ball := sphere(&g, 0.1, 8, 4)
	solid, glass, thin := MATERIAL_DEFAULT, MATERIAL_DEFAULT, MATERIAL_DEFAULT
	glass.opacity, glass.flags = 0.5, {.Transparent}
	thin.transmission = 1
	for i in 0 ..< 600 { // 13 depths, scrambled
		z := f32(i * 7919 % 13) * 0.25 - 1.5
		m := glass if i % 3 != 2 else (thin if i % 2 == 0 else solid)
		append(&scene.draws, Draw{ball, compose({f32(i % 5) * 0.1, 0, z}), m})
	}
	view, proj := camera_matrices(scene.camera, 100, 100)
	order: [dynamic]int
	defer delete(order)
	exp: Expanded_Draws
	defer expanded_draws_destroy(&exp)
	snapshot := draw_order(expand_draws(&exp, &scene, &g, view, proj, 100, 100), &g, nil, view, proj, &order, &exp)

	want: [dynamic]int
	defer delete(want)
	for kind in 0 ..< 3 {
		for d, i in scene.draws {
			if (1 if transmissive(d.material) else (2 if blended(d.material) else 0)) == kind {
				append(&want, i)
			}
		}
	}
	depth :: proc(model, view: Mat4) -> f32 {
		return view[2, 0] * model[0, 3] + view[2, 1] * model[1, 3] + view[2, 2] * model[2, 3] + view[2, 3]
	}
	opaque := 0
	for d in scene.draws {
		opaque += 0 if transmissive(d.material) || blended(d.material) else 1
	}
	first := opaque
	for d in scene.draws {
		first += 1 if transmissive(d.material) else 0
	}
	for span in ([2][]int{want[opaque:first], want[first:]}) {
		for i in 1 ..< len(span) {
			for j := i; j > 0 && depth(scene.draws[span[j]].model, view) < depth(scene.draws[span[j - 1]].model, view); j -= 1 {
				span[j], span[j - 1] = span[j - 1], span[j]
			}
		}
	}
	testing.expect_value(t, len(order), len(scene.draws))
	testing.expect_value(t, snapshot, opaque)
	testing.expectf(t, slice_equal(order[:], want[:]), "order differs from the insertion sort's")
}

@(private = "file")
slice_equal :: proc(a, b: []int) -> bool {
	if len(a) != len(b) {
		return false
	}
	for x, i in a {
		if x != b[i] {
			return false
		}
	}
	return true
}

// v3 custom shader sources for core tests.
WAVE_DESC :: Shader_Desc {
	params   = "float time;\nvec3 color;\n",
	varyings = "varying vec3 v_n;\n",
	position = `Vertex_Out position(Vertex_In v, Params p) {
	Vertex_Out o = vertex_out(v);
	v_n = normalize(v.normal_matrix * v.normal);
	o.position = v.position + v.normal * 0.08 * sin(p.time + v.position.y * 6.0);
	return o;
}`,
	surface  = `vec4 surface(Surface_In s, Params p) {
	float l = 0.35 + 0.65 * max(dot(normalize(v_n), normalize(vec3(0.4, 0.8, 1.0))), 0.0);
	return vec4(p.color * l + vec3(s.uv * 0.15, 0.0), 1.0);
}`,
}

// Shaders compile once per Shader_Desc, expose reflected params/textures,
// and report section/#line-remapped errors across all 5 sections.
@(test)
test_shader_table :: proc(t: ^testing.T) {
	shaders: Shaders
	defer shaders_destroy(&shaders)
	_, _, before := shader_find(&shaders, WAVE_DESC)
	testing.expect(t, !before, "not found before it is made")
	id, errors := shader(&shaders, WAVE_DESC)
	testing.expectf(t, id != 0 && len(errors) == 0, "errors: %v", errors)
	again, _ := shader(&shaders, WAVE_DESC)
	testing.expect_value(t, again, id)
	found_id, _, found := shader_find(&shaders, WAVE_DESC)
	testing.expect(t, found && found_id == id, "found once made")
	other_desc := WAVE_DESC
	other_desc.params = "float time;\nvec4 color;\n"
	_, _, other := shader_find(&shaders, other_desc)
	testing.expect(t, !other, "distinct params is another shader")
	sh := shader_get(&shaders, id)
	testing.expect(t, sh != nil && sh.has_position && !sh.reads_shadow)
	testing.expect(t, sh.varying_floats[.Main] >= 3)
	for pass in Shader_Pass {
		for g in 0 ..< 2 {
			testing.expect(t, sh.pipelines[pass][g] != nil, "all 8 variants compiled eagerly")
		}
	}
	surface_only_id, serr := shader(&shaders, {surface = `vec4 surface(Surface_In s, Params p) { return vec4(1.0); }`})
	testing.expect_value(t, len(serr), 0)
	surface_sh := shader_get(&shaders, surface_only_id)
	testing.expect(t, surface_sh != nil && !surface_sh.has_position)
	testing.expect(t, surface_sh.pipelines[.Main][0] != nil && surface_sh.pipelines[.Mirror][1] != nil)
	testing.expect(t, surface_sh.pipelines[.Shadow][0] == nil && surface_sh.pipelines[.Velocity][0] == nil)

	// #line-remapped errors across all 5 Shader_Section values.
	Case :: struct {
		desc:    Shader_Desc,
		code:    Shader_Error_Code,
		section: Shader_Section,
		line:    int,
	}
	cases := []Case {
		{
			desc    = {surface = "\nvec4 surface(Surface_In s, Params p) {\n\treturn vec4(undefinedThing);\n}"},
			code    = .Compile,
			section = .Surface,
			line    = 3,
		},
		{
			desc = {
				position = "\nVertex_Out position(Vertex_In v, Params p) {\n\tVertex_Out o = vertex_out(v);\n\to.position = unknownVar;\n\treturn o;\n}",
				surface  = "vec4 surface(Surface_In s, Params p) { return vec4(1.0); }",
			},
			code    = .Compile,
			section = .Position,
			line    = 4,
		},
		{
			desc = {
				params  = "\nbool flag;",
				surface = "vec4 surface(Surface_In s, Params p) { return vec4(1.0); }",
			},
			code    = .Bad_Params,
			section = .Params,
		},
		{
			desc = {
				textures = {"bad-name"},
				surface  = "vec4 surface(Surface_In s, Params p) { return vec4(1.0); }",
			},
			code    = .Bad_Texture_Name,
			section = .Textures,
		},
		{
			desc = {
				varyings = "varying vec3 v_only;",
				surface  = "vec4 surface(Surface_In s, Params p) { return vec4(1.0); }",
			},
			code    = .Varyings_Without_Position,
			section = .Varyings,
		},
		{
			desc = {
				varyings = "vec3 v_missing_kw;",
				position = "Vertex_Out position(Vertex_In v, Params p) { return vertex_out(v); }",
				surface  = "vec4 surface(Surface_In s, Params p) { return vec4(1.0); }",
			},
			code    = .Varyings_Missing_Keyword,
			section = .Varyings,
		},
		{
			desc = {
				surface = "void main() {}",
			},
			code    = .Reserved_Main,
			section = .Surface,
		},
		{
			desc = {
				surface = "vec4 not_surface(Surface_In s, Params p) { return vec4(1.0); }",
			},
			code    = .Missing_Surface,
			section = .Surface,
		},
		{
			desc = {
				position = "void position(Vertex_In v) {}",
				surface  = "vec4 surface(Surface_In s, Params p) { return vec4(1.0); }",
			},
			code    = .Bad_Position_Signature,
			section = .Position,
		},
	}
	for c in cases {
		bad, errs := shader(&shaders, c.desc)
		testing.expect(t, bad != 0 && shader_get(&shaders, bad) == nil && len(errs) >= 1, "refused with error")
		if len(errs) >= 1 {
			e := errs[0]
			testing.expectf(t, e.code == c.code && e.section == c.section, "want (%v, %v), got (%v, %v): %v", c.code, c.section, e.code, e.section, errs)
			if c.line > 0 {
				testing.expectf(t, e.line == c.line, "want line %d, got %d (%v)", c.line, e.line, e)
			}
		}
		_, errs2 := shader(&shaders, c.desc)
		testing.expect(t, raw_data(errs2) == raw_data(errs), "cached failure errors")
		found_bad, found_errs, ok := shader_find(&shaders, c.desc)
		testing.expect(t, ok && found_bad == bad && raw_data(found_errs) == raw_data(errs), "found with cached errors")
	}
}

// A custom material on the software renderer: drawn where the geometry is,
// with its packed params; the same bytes on a pool; a draw whose shader failed
// is left out.
@(test)
test_software_shader_material :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	shaders: Shaders
	defer shaders_destroy(&shaders)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 4}, fov = 40, near = 0.1, far = 100}
	wave, errors := shader(&shaders, WAVE_DESC)
	testing.expectf(t, wave != 0, "%s", errors)
	broken, _ := shader(&shaders, {surface = "vec4 surface(Surface_In s, Params p) { return vec4(nope); }"})
	m := MATERIAL_DEFAULT
	m.shader = wave
	m.params = scene_pack_params(&scene, &shaders, wave, {"time", {0.5}}, {"color", {0.2, 0.9, 0.3}}, {"notInTheShader", {1}})
	append(&scene.draws, Draw{sphere(&g, 1, 96, 48), compose(), m}) // > CHUNK_TRIS triangles
	m.shader = broken
	append(&scene.draws, Draw{box(&g, 4, 4, 0.1), compose({0, 0, -1}), m})
	W :: 96
	s: Software
	defer software_destroy(&s)
	px := software_render(&s, &scene, &g, &shaders, W, W)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	c := at(px, W / 2, W / 2)
	testing.expectf(t, c[3] == 255 && c[1] > 200 && c[0] < 140, "centre %v", c)
	testing.expect_value(t, at(px, 2, 2), [4]u8{0, 0, 0, 0})
	pooled: Software
	defer software_destroy(&pooled)
	got := render_on_lanes(t, 4, &pooled, &scene, &g, &shaders, W, W)
	differ := 0
	for i in 0 ..< len(px) {
		differ += 1 if got[i] != px[i] else 0
	}
	testing.expectf(t, differ == 0, "%d bytes differ on 4 lanes", differ)
}

// A long box above two floors, seen from straight above and lit at a tilt
// by a shadow-casting light: its shadow falls beside it (up the screen) on
// the floor that receives (left), not on the one that does not (right),
// with soft edges; a pool draws the same bytes.
@(test)
test_software_shadow :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 8, 0.01}, fov = 60, near = 0.1, far = 100}
	append(&scene.lights, Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.3})
	append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 3, position = {0, 5, 5}, cast_shadow = true, shadow = {map_size = 256, bias = -0.02}})
	floor, other, block := MATERIAL_DEFAULT, MATERIAL_DEFAULT, MATERIAL_DEFAULT
	floor.flags = {.Receive_Shadow}
	block.flags = {.Cast_Shadow}
	append(&scene.draws, Draw{plane(&g, 3, 6), compose({-1.6, 0, 0}, {-math.PI / 2, 0, 0}), floor})
	append(&scene.draws, Draw{plane(&g, 3, 6), compose({1.6, 0, 0}, {-math.PI / 2, 0, 0}), other})
	append(&scene.draws, Draw{box(&g, 4.8, 0.3, 1.2), compose({0, 1.5, 0}), block})
	W :: 128
	s: Software
	defer software_destroy(&s)
	px := software_render(&s, &scene, &g, nil, W, W)
	luma :: proc(px: []u8, x, y: int) -> int {
		i := (y * W + x) * 4
		return int(px[i]) + int(px[i + 1]) + int(px[i + 2])
	}
	SHADOW_Y, OPEN_Y :: 42, 24 // the shadow's band and open floor, above the box
	LEFT, RIGHT :: 44, 88
	shadowed, open := luma(px, LEFT, SHADOW_Y), luma(px, LEFT, OPEN_Y)
	testing.expectf(t, open > 0 && shadowed * 2 < open, "receiving floor: shadow %d, open %d", shadowed, open)
	testing.expect_value(t, luma(px, RIGHT, SHADOW_Y), luma(px, RIGHT, OPEN_Y))
	// PCF: the band's edge is between the two.
	edge := luma(px, LEFT, 32)
	testing.expectf(t, edge > shadowed && edge < open, "edge %d between %d and %d", edge, shadowed, open)

	pooled: Software
	defer software_destroy(&pooled)
	got := render_on_lanes(t, 4, &pooled, &scene, &g, nil, W, W)
	differ := 0
	for i in 0 ..< len(px) {
		differ += 1 if got[i] != px[i] else 0
	}
	testing.expectf(t, differ == 0, "%d bytes differ on 4 lanes", differ)
}

// Textures build a full mipmap chain in one shared array: level 0 keeps the
// fine checker, the top level (1x1) its average.
@(test)
test_texture_mipmaps :: proc(t: ^testing.T) {
	textures: Textures
	defer textures_destroy(&textures)
	N :: 16
	px: [N * N * 4]u8
	for y in 0 ..< N {
		for x in 0 ..< N {
			i := (y * N + x) * 4
			v := u8(240) if (x + y) % 2 == 0 else u8(20)
			px[i], px[i + 1], px[i + 2], px[i + 3] = v, v, v, 255
		}
	}
	id := texture_add(&textures, px[:], N, N)
	tex, ok := texture_get(&textures, id)
	testing.expect(t, ok && tex.levels == 5 && tex.texel_count == 16 * 16 + 8 * 8 + 4 * 4 + 2 * 2 + 1)
	c0, c1 := textures.texels[tex.mips[0]], textures.texels[tex.mips[0] + 1]
	testing.expectf(t, c0.r == 240 && c1.r == 20, "level 0 texels: %v, %v", c0, c1)
	avg := textures.texels[tex.mips[4]]
	testing.expectf(t, abs(int(avg.r) - 130) <= 5, "the top level's average: %v", avg)
}

// An external texture (pixels bound on the GPU) has no texels and makes no
// environment maps; images added after it keep their own.
@(test)
test_external_texture_software :: proc(t: ^testing.T) {
	textures: Textures
	defer textures_destroy(&textures)
	ext := texture_add_external(&textures, 64, 32)
	px := [4]u8{200, 10, 10, 255}
	img := texture_add(&textures, px[:], 1, 1)
	tex, ok := texture_get(&textures, ext)
	testing.expect(t, ok && tex.external && tex.levels == 0 && tex.width == 64 && tex.height == 32)
	it, _ := texture_get(&textures, img)
	testing.expect(t, textures.texels[it.first_texel] == px)
	_, _, prefiltered := environment_prefilter(&textures, ext)
	testing.expect(t, !prefiltered)

	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 100}
	append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 2, position = {1, 2, 3}})
	m := MATERIAL_DEFAULT
	append(&scene.draws, Draw{plane(&g, 2, 2), compose(), m})
	W :: 48
	alone, mapped: Software
	defer software_destroy(&alone)
	defer software_destroy(&mapped)
	want := software_render(&alone, &scene, &g, nil, W, W, &textures)
	scene.draws.material[0].color_map = ext
	got := software_render(&mapped, &scene, &g, nil, W, W, &textures)
	differ := 0
	for i in 0 ..< len(want) {
		differ += 1 if got[i] != want[i] else 0
	}
	testing.expectf(t, differ == 0, "%d bytes differ from no map", differ)
}

// Standard material textures on the software renderer: color_map (with
// v = 1 at the top of the mesh reading row 0 of the image), normal_map
// (screen-derivative tangents tilting normals toward +X on the left and -X
// on the right), roughness_map, and emissive_map; byte-identical on a pool.
@(test)
test_software_textures :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3.5}, fov = 45, near = 0.1, far = 100}
	// Light from +X (right): surfaces whose normal tilts toward +X are brighter.
	append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 3.0, position = {4, 0, 2}})

	T :: 32
	col_px, norm_px, emissive_px: [T * T * 4]u8
	for y in 0 ..< T {
		for x in 0 ..< T {
			i := (y * T + x) * 4
			// Top half red, bottom half green.
			if y < T / 2 {
				col_px[i], col_px[i + 1], col_px[i + 2], col_px[i + 3] = 240, 30, 30, 255
			} else {
				col_px[i], col_px[i + 1], col_px[i + 2], col_px[i + 3] = 30, 240, 30, 255
			}
			// Left half tilts normal toward +X (R=220), right half toward -X (R=35).
			nx := u8(220) if x < T / 2 else u8(35)
			norm_px[i], norm_px[i + 1], norm_px[i + 2], norm_px[i + 3] = nx, 128, 200, 255
			// Emissive spot in the bottom-right quadrant.
			if x >= T / 2 && y >= T / 2 {
				emissive_px[i], emissive_px[i + 1], emissive_px[i + 2], emissive_px[i + 3] = 0, 0, 250, 255
			} else {
				emissive_px[i + 3] = 255
			}
		}
	}
	col_id := texture_add(&textures, col_px[:], T, T)
	norm_id := texture_add(&textures, norm_px[:], T, T)
	em_id := texture_add(&textures, emissive_px[:], T, T)

	m := MATERIAL_DEFAULT
	m.color_map = col_id
	m.normal_map = norm_id
	m.emissive = {1, 1, 1}
	m.emissive_map = em_id
	append(&scene.draws, Draw{plane(&g, 2, 2), compose(), m})

	W :: 96
	s: Software
	defer software_destroy(&s)
	px := software_render(&s, &scene, &g, nil, W, W, &textures)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	top_left := at(px, W / 2 - 16, W / 2 - 16)
	top_right := at(px, W / 2 + 16, W / 2 - 16)
	bot_left := at(px, W / 2 - 16, W / 2 + 16)
	bot_right := at(px, W / 2 + 16, W / 2 + 16)
	// Top is red, bottom is green; left tilts toward the +X light so it is brighter than right;
	// bottom-right has blue emission.
	testing.expectf(t, top_left[0] > top_left[1] * 2, "top_left red: %v", top_left)
	testing.expectf(t, top_left[0] > top_right[0] + 40, "normal map +X vs -X: left %v, right %v", top_left, top_right)
	testing.expectf(t, bot_left[1] > bot_left[0] * 2, "bot_left green: %v", bot_left)
	testing.expectf(t, bot_right[2] > 200, "bot_right blue emissive: %v", bot_right)

	pooled: Software
	defer software_destroy(&pooled)
	got := render_on_lanes(t, 4, &pooled, &scene, &g, nil, W, W, &textures)
	differ := 0
	for i in 0 ..< len(px) {
		differ += 1 if got[i] != px[i] else 0
	}
	testing.expectf(t, differ == 0, "%d bytes differ on 4 lanes", differ)
}

// Equirectangular environment lighting and background: with no lights at all,
// a metal sphere reflects the panorama (sharper at low roughness, blurred at
// high roughness), a dielectric sphere receives diffuse irradiance, the
// background draws behind them, and a pool is byte-identical.
@(test)
test_software_environment :: proc(t: ^testing.T) {
	// Round-trip equirect_dir / equirect_uv.
	for uv in ([3]Vec2{{0.25, 0.75}, {0.5, 0.5}, {0.8, 0.2}}) {
		rt := equirect_uv(equirect_dir(uv))
		testing.expectf(t, linalg.length(rt - uv) < 1e-5, "equirect round-trip %v -> %v", uv, rt)
	}

	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	scene: Scene
	defer scene_destroy(&scene)

	// 64x32 equirectangular panorama: blue sky (+Y, top rows), warm ground
	// (-Y, bottom rows), bright sun at +Z (reflected by the center of a sphere
	// seen from +Z).
	EW, EH :: 64, 32
	env_px: [EW * EH * 4]u8
	for y in 0 ..< EH {
		v := 1 - (f32(y) + 0.5) / f32(EH)
		for x in 0 ..< EW {
			u := (f32(x) + 0.5) / f32(EW)
			dir := equirect_dir({u, v})
			sky := clamp(dir.y * 0.5 + 0.5, 0, 1)
			col := linalg.lerp(Vec3{0.55, 0.25, 0.1}, Vec3{0.15, 0.45, 0.95}, sky)
			sun := math.pow(max(linalg.dot(dir, Vec3{0, 0, 1}), 0), 32)
			col = linalg.clamp(col + Vec3{0.85, 0.85, 0.7} * sun, 0, 1)
			i := (y * EW + x) * 4
			env_px[i + 0] = srgb8(col.r)
			env_px[i + 1] = srgb8(col.g)
			env_px[i + 2] = srgb8(col.b)
			env_px[i + 3] = 255
		}
	}
	env_id := texture_add(&textures, env_px[:], EW, EH)
	environment_prefilter(&textures, env_id)

	scene_clear(&scene)
	scene.camera = {position = {0, 0, 4}, fov = 40, near = 0.1, far = 100}
	mirror := MATERIAL_DEFAULT
	mirror.metalness, mirror.roughness = 1, 0.06
	rough_metal := MATERIAL_DEFAULT
	rough_metal.metalness, rough_metal.roughness = 1, 0.85
	matte := MATERIAL_DEFAULT
	matte.metalness, matte.roughness = 0, 1

	W :: 96
	s: Software
	defer software_destroy(&s)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}

	// 1. Without environment or lights, the metal sphere is completely black.
	append(&scene.draws, Draw{sphere(&g, 1, 32, 16), compose(), mirror})
	px_dark := software_render(&s, &scene, &g, nil, W, W, &textures)
	testing.expect_value(t, at(px_dark, W / 2, W / 2), [4]u8{0, 0, 0, 255})

	// 2. With scene.environment and scene.background, mirror metal reflects the
	// +Z sun at its center, blue sky above, warm ground below, and the background
	// is opaque.
	scene.environment = env_id
	scene.background = env_id
	px_mirror := software_render(&s, &scene, &g, nil, W, W, &textures)
	center_mirror := at(px_mirror, W / 2, W / 2)
	top_mirror := at(px_mirror, W / 2, W / 2 - 14)
	bot_mirror := at(px_mirror, W / 2, W / 2 + 14)
	bg_corner := at(px_mirror, 4, 4)
	testing.expectf(t, center_mirror[0] > 200 && center_mirror[1] > 200, "mirror sun reflection: %v", center_mirror)
	testing.expectf(t, top_mirror[2] > top_mirror[0], "mirror upper sky blue: %v", top_mirror)
	testing.expectf(t, bot_mirror[0] > bot_mirror[2], "mirror lower ground warm: %v", bot_mirror)
	testing.expectf(t, bg_corner[3] == 255 && bg_corner[2] > 100, "opaque background corner: %v", bg_corner)

	// 3. Rough metal blurs the sun highlight so the peak center brightness is lower.
	scene.draws.material[0] = rough_metal
	px_rough := software_render(&s, &scene, &g, nil, W, W, &textures)
	center_rough := at(px_rough, W / 2, W / 2)
	testing.expectf(t, center_rough[0] > 80 && center_rough[0] < center_mirror[0] - 20, "rough metal softer than mirror: rough=%v mirror=%v", center_rough, center_mirror)

	// 4. Matte dielectric sphere is lit by diffuse irradiance (sky on top, ground on bottom).
	scene.draws.material[0] = matte
	px_matte := software_render(&s, &scene, &g, nil, W, W, &textures)
	top_matte := at(px_matte, W / 2, W / 2 - 16)
	bot_matte := at(px_matte, W / 2, W / 2 + 16)
	testing.expectf(t, top_matte[2] > bot_matte[2] && bot_matte[0] > top_matte[0] - 15, "matte irradiance top=%v bot=%v", top_matte, bot_matte)

	// 5. Four lanes render byte-identical pixels.
	pooled: Software
	defer software_destroy(&pooled)
	got := render_on_lanes(t, 4, &pooled, &scene, &g, nil, W, W, &textures)
	differ := 0
	for i in 0 ..< len(px_matte) {
		differ += 1 if got[i] != px_matte[i] else 0
	}
	testing.expectf(t, differ == 0, "%d bytes differ on 4 lanes", differ)
}



// The same parameters every frame make nothing new; a parameter that varies
// makes a mesh per value, which geometries_made shows (scale instead).
@(test)
test_geometries_made :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	for frame in 0 ..< 3 {
		_ = sphere(&g, 1, 16, 8)
		_ = box(&g, 1, 2, 3)
		_ = frame
	}
	testing.expect_value(t, geometries_made(&g), 2)
	for frame in 0 ..< 3 {
		_ = sphere(&g, 1 + f32(frame) * 0.1, 16, 8) // a radius animated the wrong way
	}
	testing.expect_value(t, geometries_made(&g), 4) // 1.0 was made already; 1.1, 1.2 are new
}

// An environment's derived maps are made by environment_prefilter, once, at
// load: a render after it adds nothing to the textures (no work in frame
// time); one without it derives them on first use.
@(test)
test_environment_prefilter :: proc(t: ^testing.T) {
	textures: Textures
	defer textures_destroy(&textures)
	W, H :: 64, 32
	pixels: [W * H * 4]u8
	for i in 0 ..< W * H {
		pixels[i * 4 + 0], pixels[i * 4 + 1], pixels[i * 4 + 2], pixels[i * 4 + 3] = u8(i % W * 4), 120, u8(i / W * 8), 255
	}
	env := texture_add(&textures, pixels[:], W, H)
	_, _, before := texture_environment(&textures, env)
	testing.expect(t, !before, "not derived until asked")
	rad, irr, ok := environment_prefilter(&textures, env)
	testing.expect(t, ok && rad != 0 && irr != 0)
	r2, i2, found := texture_environment(&textures, env)
	testing.expect(t, found && r2 == rad && i2 == irr, "looked up as derived")
	again, _, _ := environment_prefilter(&textures, env)
	testing.expect_value(t, again, rad) // once

	// A render only reads them: one of a texture without them leaves the
	// tables as they were (renders may share them), lit by nothing.
	plain := texture_add(&textures, pixels[:], W, H)
	{
		g: Geometries
		defer geometries_destroy(&g)
		scene: Scene
		defer scene_destroy(&scene)
		scene_clear(&scene)
		scene.environment, scene.background, scene.background_blurriness = plain, plain, 0.5
		metal := MATERIAL_DEFAULT
		metal.metalness, metal.roughness = 1, 0.2
		append(&scene.draws, Draw{sphere(&g, 1, 16, 8), compose(), metal})
		s: Software
		defer software_destroy(&s)
		count, texels, generation := len(textures.list), len(textures.texels), textures.generation
		software_render(&s, &scene, &g, nil, 32, 32, &textures)
		testing.expect_value(t, len(textures.list), count)
		testing.expect_value(t, len(textures.texels), texels)
		testing.expect_value(t, textures.generation, generation)
		_, _, made := texture_environment(&textures, plain)
		testing.expect(t, !made, "a render made an environment's maps")
		testing.expect(t, shading_environment(&scene, &textures).textures == nil, "lit by an environment not prefiltered")
	}

	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.environment = env
	m := MATERIAL_DEFAULT
	m.metalness, m.roughness = 1, 0.3
	append(&scene.draws, Draw{sphere(&g, 1, 16, 8), compose(), m})
	texels, count := len(textures.texels), len(textures.list)
	s: Software
	defer software_destroy(&s)
	_ = software_render(&s, &scene, &g, nil, 32, 32, &textures)
	testing.expect(t, len(textures.texels) == texels && len(textures.list) == count, "a render after prefiltering derives nothing")
}

// A table's generation is taken with its first entry, and a table made
// after one was destroyed (same address, same ids) gets a new one.
@(test)
test_generations :: proc(t: ^testing.T) {
	g: Geometries
	testing.expect_value(t, g.generation, Generation(0))
	_ = box(&g)
	first := g.generation
	testing.expect(t, first != 0)
	_ = sphere(&g)
	testing.expect_value(t, g.generation, first)
	geometries_destroy(&g)
	_ = box(&g)
	defer geometries_destroy(&g)
	testing.expect(t, g.generation != 0 && g.generation != first, "a new table, a new generation")
}

// A chain halves until the Gaussian is a few texels, a small frame stopping it
// early, and the frame gets the strength it asks for.
@(test)
test_bloom_chain :: proc(t: ^testing.T) {
	_, none := bloom_of({threshold = 1, strength = 0, radius = 24}, 1920, 1080)
	testing.expect(t, !none)
	_, none = bloom_of({threshold = 1, strength = 1, radius = 0}, 1920, 1080)
	testing.expect(t, !none)
	c, ok := bloom_of({threshold = 1, strength = 0.5, radius = 24}, 1920, 1080)
	testing.expect(t, ok)
	testing.expect_value(t, c.levels, 3)
	testing.expect_value(t, c.sigma, 3)
	testing.expect_value(t, c.gain, 0.5)
	tiny, _ := bloom_of({threshold = 1, strength = 1, radius = 2}, 1920, 1080)
	testing.expect_value(t, tiny.levels, 1)
	testing.expect_value(t, tiny.sigma, 1)
	small, _ := bloom_of({threshold = 1, strength = 1, radius = 1e6}, 8, 8)
	testing.expect_value(t, small.levels, 2)
	testing.expect_value(t, small.sigma, BLOOM_MOST_SIGMA)
	w, h := bloom_level_size(1921, 1081, 0)
	testing.expect(t, w == 961 && h == 541)
	w, h = bloom_level_size(3, 3, 7)
	testing.expect(t, w == 1 && h == 1)
}

// Bloom adds only light past its threshold, and spreads it; a frame with none
// past it is the frame without bloom. Over nothing, the glow is drawn over
// what is behind it.
@(test)
test_bloom_software :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	shaders: Shaders
	defer shaders_destroy(&shaders)
	scene: Scene
	defer scene_destroy(&scene)
	scene.camera = {position = {0, 0, 4}, target = {0, 0, 0}, up = {0, 1, 0}, fov = 45, near = 0.1, far = 20}
	lamp := MATERIAL_DEFAULT
	lamp.color = {0, 0, 0}
	lamp.emissive, lamp.emissive_intensity = {1, 1, 1}, 0.5
	append(&scene.draws, Draw{plane(&g, 1, 1), compose({0, 0, 0}), lamp})
	W, H :: 64, 64
	render :: proc(scene: ^Scene, g: ^Geometries, textures: ^Textures, shaders: ^Shaders, out: []u8) {
		s: Software
		defer software_destroy(&s)
		copy(out, software_render(&s, scene, g, shaders, W, H, textures))
	}
	plain := make([]u8, W * H * 4)
	defer delete(plain)
	render(&scene, &g, &textures, &shaders, plain)
	scene.bloom = {threshold = 1, strength = 1, radius = 8}
	dim := make([]u8, W * H * 4)
	defer delete(dim)
	render(&scene, &g, &textures, &shaders, dim)
	testing.expect(t, slice.equal(plain, dim), "nothing past the threshold: the frame as it was")
	scene.draws[0].material.emissive_intensity = 8
	bright := make([]u8, W * H * 4)
	defer delete(bright)
	render(&scene, &g, &textures, &shaders, bright)
	corner := bright[(4 * W + 4) * 4:][:4]
	testing.expect_value(t, plain[(4 * W + 4) * 4 + 3], 0)
	near := bright[(H / 2 * W + W / 2 - 15) * 4:][:4]
	testing.expect(t, near[3] > 0 && near[0] > 0, "the glow reaches past the lamp over nothing, with coverage")
	testing.expect(t, near[3] >= corner[3])
}

@(test)
test_blend_of :: proc(t: ^testing.T) {
	blend :: proc(flags: Shading_Flags) -> Blend {
		m := Shading_Material{flags = flags}
		return blend_of(&m)
	}
	testing.expect_value(t, blend({}), Blend.Opaque)
	testing.expect_value(t, blend({.Alpha_Mask}), Blend.Cut)
	testing.expect_value(t, blend({.Blended, .Alpha_Mask}), Blend.Over)
	testing.expect_value(t, blend({.Additive, .Blended, .Alpha_Mask}), Blend.Add)
	testing.expect(t, replaces(.Opaque) && replaces(.Cut) && !replaces(.Over) && !replaces(.Add))
}

// Alpha_Mask discards fragments and shadow casters below alpha_cutoff (cut-out
// shadows); ao_map occludes indirect light only (ambient/hemisphere/environment,
// not direct lights) and reads uv1 when tex_coord == 1; Texture_Transform shifts,
// rotates, and scales UVs.
@(test)
test_alpha_mask_ao_and_uv_transform :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	scene: Scene
	defer scene_destroy(&scene)
	s: Software
	defer software_destroy(&s)

	// 1. Cut-out shadow and main-pass discard: a 32x32 texture whose left half has
	//    alpha = 0 and right half has alpha = 255.
	T :: 32
	mask_px: [T * T * 4]u8
	for y in 0 ..< T {
		for x in 0 ..< T {
			i := (y * T + x) * 4
			if x >= T / 2 {
				mask_px[i], mask_px[i + 1], mask_px[i + 2], mask_px[i + 3] = 220, 60, 60, 255
			}
		}
	}
	mask_id := texture_add(&textures, mask_px[:], T, T)

	scene_clear(&scene)
	scene.camera = {position = {0, 0, 4}, fov = 45, near = 0.1, far = 50}
	append(&scene.lights, Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.25})
	append(&scene.lights, Light{
		kind        = .Directional,
		color       = {1, 1, 1},
		intensity   = 3,
		position    = {0, 0, 5},
		cast_shadow = true,
		shadow      = {map_size = 256, height = 4, bias = -0.02},
	})
	floor := MATERIAL_DEFAULT
	floor.color, floor.flags = {0.8, 0.8, 0.8}, {.Receive_Shadow}
	cutout := MATERIAL_DEFAULT
	cutout.color_map = mask_id
	cutout.alpha_cutoff = 0.5
	cutout.flags = {.Alpha_Mask, .Cast_Shadow}
	cutout.side = .Double
	append(&scene.draws, Draw{plane(&g, 3, 3), compose({0, 0, -1}), floor})
	append(&scene.draws, Draw{plane(&g, 2, 2), compose({0, 0, 0}), cutout})

	W :: 64
	px := software_render(&s, &scene, &g, nil, W, W, &textures)
	// Left side of cutout (x = 22, y = 32): discarded in both passes -> floor is directly lit by directional light!
	// Right side of cutout (x = 42, y = 32): opaque red cutout.
	left_px := px[(32 * W + 22) * 4:][:4]
	right_px := px[(32 * W + 42) * 4:][:4]
	testing.expectf(t, left_px[1] > 180 && left_px[2] > 180, "left half discarded in main+shadow passes, floor stays bright: %v", left_px)
	testing.expectf(t, right_px[0] > 180 && right_px[1] < 100, "right half opaque red cutout: %v", right_px)

	// Now view the floor directly (move cutout toward light so it only casts shadow on right half of floor):
	scene.draws.model[1] = compose({0, 0, 2.5}) // behind camera's near or between light and floor
	scene.camera.position = {0, 0, 1.5}
	px_sh := software_render(&s, &scene, &g, nil, W, W, &textures)
	floor_left := px_sh[(32 * W + 20) * 4]
	floor_right := px_sh[(32 * W + 44) * 4]
	testing.expectf(t, floor_left > floor_right + 60, "cut-out shadow: left floor (%d) unshadowed, right floor (%d) shadowed", floor_left, floor_right)

	// 2. AO map on UV1 occludes indirect light (Ambient) only, leaving direct light intact,
	//    and Texture_Transform offset shifts UVs.
	ao_px: [T * T * 4]u8
	for y in 0 ..< T {
		for x in 0 ..< T {
			i := (y * T + x) * 4
			// UV1 u < 0.5 has AO = 0 (fully occluded indirect), u >= 0.5 has AO = 255 (unoccluded).
			r := u8(0) if x < T / 2 else u8(255)
			ao_px[i], ao_px[i + 1], ao_px[i + 2], ao_px[i + 3] = r, 255, 255, 255
		}
	}
	ao_id := texture_add(&textures, ao_px[:], T, T)

	// Custom quad where uv is constant {0, 0} (so UV0 would always read AO=0), while uv1 spans [0, 1] horizontally.
	q_verts := [4]Vertex {
		{{-1, -1, 0}, {0, 0, 1}, {0, 0}, {0, 0}, {}},
		{{ 1, -1, 0}, {0, 0, 1}, {0, 0}, {1, 0}, {}},
		{{ 1,  1, 0}, {0, 0, 1}, {0, 0}, {1, 1}, {}},
		{{-1,  1, 0}, {0, 0, 1}, {0, 0}, {0, 1}, {}},
	}
	q_idx := [6]u32{0, 1, 2, 0, 2, 3}
	quad_id := geometry_add(&g, q_verts[:], q_idx[:])

	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 50}
	append(&scene.lights, Light{kind = .Ambient, color = {1, 1, 1}, intensity = 2.0})
	ao_mat := MATERIAL_DEFAULT
	ao_mat.ao_map = ao_id
	ao_mat.ao_map_intensity = 1.0
	ao_mat.ao_transform = {scale = {1, 1}, tex_coord = 1}
	append(&scene.draws, Draw{quad_id, compose(), ao_mat})
	px_ao := software_render(&s, &scene, &g, nil, W, W, &textures)
	testing.expectf(t, px_ao[(32 * W + 20) * 4] < 10 && px_ao[(32 * W + 44) * 4] > 200, "AO on UV1 occludes left ambient (%d) and keeps right (%d)", px_ao[(32 * W + 20) * 4], px_ao[(32 * W + 44) * 4])

	// With direct light only (no ambient), AO map does not darken the left half.
	clear(&scene.lights)
	append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 2.5, position = {0, 0, 5}})
	px_dir := software_render(&s, &scene, &g, nil, W, W, &textures)
	testing.expectf(t, abs(int(px_dir[(32 * W + 20) * 4]) - int(px_dir[(32 * W + 44) * 4])) <= 2, "AO does not occlude direct light")

	// Shifting UV1 by offset = {0.5, 0} swaps the two halves under ambient light.
	clear(&scene.lights)
	append(&scene.lights, Light{kind = .Ambient, color = {1, 1, 1}, intensity = 2.0})
	scene.draws.material[0].ao_transform.offset = {0.5, 0}
	px_shift := software_render(&s, &scene, &g, nil, W, W, &textures)
	testing.expectf(t, px_shift[(32 * W + 20) * 4] > 200 && px_shift[(32 * W + 44) * 4] < 10, "KHR_texture_transform offset={0.5,0} swaps AO halves")
}

// Tone mapping modes (Linear, Reinhard, Cineon, ACES_Filmic, AgX, Neutral) with
// exposure compress overbright HDR values into [0, 1], and Fog (Linear and Exp2)
// blends shaded draws toward fog.color by camera distance without touching
// background pixels.
@(test)
test_tone_mapping_and_fog :: proc(t: ^testing.T) {
	programs: Programs
	defer programs_destroy(&programs)
	close :: proc(a, b: Vec3) -> bool {
		return linalg.length(a - b) < 1e-3
	}
	ldr := Vec3{0.3, 0.2, 0.1}
	none := tone_mapped(&programs, ldr, .None, 1)
	testing.expectf(t, close(none, ldr), "None leaves light in [0, 1] as it is: %v", none)
	doubled := tone_mapped(&programs, ldr, .Linear, 2)
	testing.expectf(t, close(doubled, {0.6, 0.4, 0.2}), "Linear scales by its exposure: %v", doubled)
	hdr := Vec3{4.0, 2.0, 0.5}
	for mode in Tone_Mapping {
		if mode == .None || mode == .Linear {
			continue
		}
		mapped := tone_mapped(&programs, hdr, mode, 1)
		testing.expectf(t, mapped.r > 0.5 && mapped.r < 1.0 && mapped.g > 0.3 && mapped.g < 1.0, "%v compresses HDR into (0, 1): %v", mode, mapped)
		brighter := tone_mapped(&programs, hdr, mode, 2)
		testing.expectf(t, brighter.r > mapped.r && brighter.g > mapped.g, "%v exposure increases brightness: %v vs %v", mode, brighter, mapped)
	}

	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	s: Software
	defer software_destroy(&s)

	W :: 64
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 5}, fov = 45, near = 0.1, far = 50}
	m := MATERIAL_DEFAULT
	m.color = {1, 0, 0}
	m.flags = {.Basic}
	box_id := box(&g, 0.8, 0.8, 0.2)

	// Linear fog from dist = 2 to dist = 10 toward pure blue {0, 0, 1}.
	scene.fog = {kind = .Linear, color = {0, 0, 1}, near = 2, far = 10}
	append(&scene.draws, Draw{box_id, compose({0, 0, 3}), m}) // dist ~ 2
	px_near := software_render(&s, &scene, &g, nil, W, W)
	near_r, near_b := px_near[(32 * W + 32) * 4], px_near[(32 * W + 32) * 4 + 2]
	bg_a := px_near[(2 * W + 2) * 4 + 3]

	scene.draws.model[0] = compose({0, 0, -1}) // dist ~ 6
	px_mid := software_render(&s, &scene, &g, nil, W, W)
	mid_r, mid_b := px_mid[(32 * W + 32) * 4], px_mid[(32 * W + 32) * 4 + 2]

	scene.draws.model[0] = compose({0, 0, -6}) // dist ~ 11
	px_far := software_render(&s, &scene, &g, nil, W, W)
	far_r, far_b := px_far[(32 * W + 32) * 4], px_far[(32 * W + 32) * 4 + 2]

	testing.expectf(t, near_r > 230 && near_b < 60, "near box un-fogged red: r=%d b=%d", near_r, near_b)
	testing.expectf(t, mid_r > 120 && mid_b > 120, "mid box blended red+blue: r=%d b=%d", mid_r, mid_b)
	testing.expectf(t, far_b > 240 && far_r < 20, "far box fogged blue: r=%d b=%d", far_r, far_b)
	testing.expect_value(t, bg_a, u8(0))

	// Exp2 fog increases monotonically with distance.
	scene.fog = {kind = .Exp2, color = {0, 1, 0}, density = 0.18}
	scene.draws.model[0] = compose({0, 0, 3})
	g_near := software_render(&s, &scene, &g, nil, W, W)[(32 * W + 32) * 4 + 1]
	scene.draws.model[0] = compose({0, 0, -1})
	g_mid := software_render(&s, &scene, &g, nil, W, W)[(32 * W + 32) * 4 + 1]
	scene.draws.model[0] = compose({0, 0, -6})
	g_far := software_render(&s, &scene, &g, nil, W, W)[(32 * W + 32) * 4 + 1]
	testing.expectf(t, g_near < g_mid && g_mid < g_far, "Exp2 fog green channel increases with distance: %d < %d < %d", g_near, g_mid, g_far)
}

// SpotLight cone falloff (inner/outer penumbra), perspective spot shadow map,
// and multiple simultaneous shadow-casting lights (Directional + Spot).
@(test)
test_spot_light_and_multi_shadows :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	s: Software
	defer software_destroy(&s)

	W :: 64
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 4}, fov = 45, near = 0.1, far = 50}
	// Spot light at (0, 0, 3) aimed at (0, 0, 0) with narrow cone angle = 20 deg, penumbra = 0.5.
	append(&scene.lights, Light{
		kind      = .Spot,
		color     = {1, 1, 1},
		intensity = 15,
		position  = {0, 0, 3},
		target    = {0, 0, 0},
		angle     = 20 * math.RAD_PER_DEG,
		penumbra  = 0.5,
	})
	floor := MATERIAL_DEFAULT
	floor.color, floor.roughness = {0.9, 0.9, 0.9}, 0.8
	floor.flags = {.Receive_Shadow}
	append(&scene.draws, Draw{plane(&g, 6, 6), compose(), floor})

	px := software_render(&s, &scene, &g, nil, W, W)
	center_r := px[(32 * W + 32) * 4]
	edge_r := px[(32 * W + 4) * 4]
	testing.expectf(t, center_r > 160 && edge_r == 0, "spot light illuminates center (%d) and cuts off outside cone (%d)", center_r, edge_r)

	// Two shadow-casting lights at once:
	// Light 0: Red Directional light at (-0.6, 0, 5) -> (-0.6, 0, 0), blocked at (-0.6, 0, 2.5)
	// Light 1: Blue Spot light at (+0.6, 0, 4) -> (+0.6, 0, 0), blocked at (+0.6, 0, 2.5)
	// Camera at (0, 0, 2.0) looking at (0, 0, 0), so blockers at z = 2.5 are behind camera:
	// - Left floor (-0.6, 0, 0): occluded from Red Directional, lit by Blue Spot -> blue > red
	// - Right floor (+0.6, 0, 0): occluded from Blue Spot, lit by Red Directional -> red > blue
	// - Center floor (0, 0, 0): unoccluded from both -> both red and blue bright!
	clear(&scene.lights)
	append(&scene.lights, Light{
		kind        = .Directional,
		color       = {1, 0, 0},
		intensity   = 4,
		position    = {0, 0, 5},
		target      = {0, 0, 0},
		cast_shadow = true,
		shadow      = {map_size = 256, height = 4, bias = -0.02},
	})
	append(&scene.lights, Light{
		kind        = .Spot,
		color       = {0, 0, 1},
		intensity   = 40,
		position    = {0.6, 0, 4},
		target      = {0.6, 0, 0},
		angle       = 55 * math.RAD_PER_DEG,
		penumbra    = 0.2,
		cast_shadow = true,
		shadow      = {map_size = 256, bias = -0.02},
	})
	caster := MATERIAL_DEFAULT
	caster.flags = {.Cast_Shadow}
	scene.camera.position = {0, 0, 2.0}
	append(&scene.draws, Draw{box(&g, 0.35, 0.35, 0.1), compose({-0.5, 0, 2.6}), caster})
	append(&scene.draws, Draw{box(&g, 0.35, 0.35, 0.1), compose({ 0.6, 0, 2.6}), caster})
	px_two := software_render(&s, &scene, &g, nil, W, W)
	left_px := px_two[(32 * W + 16) * 4:][:4]
	center_px := px_two[(32 * W + 32) * 4:][:4]
	right_px := px_two[(32 * W + 48) * 4:][:4]
	testing.expectf(t, left_px[0] < 20 && left_px[2] > 100, "left floor shadowed from red directional, lit by blue spot: %v", left_px)
	testing.expectf(t, right_px[2] < 20 && right_px[0] > 100, "right floor shadowed from blue spot, lit by red directional: %v", right_px)
	testing.expectf(t, center_px[0] > 100 && center_px[2] > 100, "center floor lit by both lights: %v", center_px)
}

// A directional shadow with no height is fitted: its map holds a little
// caster over a wide floor (not the floor), its texels stay on one grid as
// the camera moves, and a caster out of view still shadows the floor in
// view.
@(test)
test_fitted_shadow :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 64
	scene_clear(&scene)
	scene.camera = {position = {0, 3, 4}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 100}
	append(&scene.lights, Light{kind = .Directional, color = 1, intensity = 3, position = {1, 5, 2}, cast_shadow = true, shadow = {map_size = 256, bias = -0.01}})
	floor, block := MATERIAL_DEFAULT, MATERIAL_DEFAULT
	floor.flags, block.flags = {.Receive_Shadow}, {.Cast_Shadow}
	append(&scene.draws, Draw{plane(&g, 100, 100), compose({0, 0, 0}, {-math.PI / 2, 0, 0}), floor})
	append(&scene.draws, Draw{box(&g, 0.4, 0.4, 0.4), compose({0, 0.5, 0}), block})
	fit :: proc(scene: ^Scene, g: ^Geometries) -> Shadow {
		view, proj := camera_matrices(scene.camera, W, W)
		views := [1]Mat4{proj * view}
		shadows: [MAX_SHADOWS]Shadow
		exp: Expanded_Draws
		defer expanded_draws_destroy(&exp)
		frame_shadows(expand_draws(&exp, scene, g, view, proj, W, W), g, nil, views[:], &shadows, &exp)
		return shadows[0]
	}
	// Where a point falls in the map, in texels.
	texel_of :: proc(sh: Shadow, p: Vec3) -> Vec2 {
		c := sh.view_proj * Vec4{p.x, p.y, p.z, 1}
		return {c.x * 0.5 + 0.5, 0.5 - c.y * 0.5} * f32(sh.size)
	}
	sh := fit(&scene, &g)
	lo, hi := Vec2{1e9, 1e9}, Vec2{-1e9, -1e9}
	for c in 0 ..< 8 {
		corner := Vec3{-0.2 if c & 1 == 0 else 0.2, 0.3 if c & 2 == 0 else 0.7, -0.2 if c & 4 == 0 else 0.2}
		at := texel_of(sh, corner)
		lo, hi = linalg.min(lo, at), linalg.max(hi, at)
	}
	testing.expectf(t, lo.x >= 0 && lo.y >= 0 && hi.x <= 256 && hi.y <= 256 && max(hi.x - lo.x, hi.y - lo.y) > 0.45 * 256, "the caster fills the map: %v..%v", lo, hi)
	// The camera moves a little: the texels' grid holds (a texel's corner
	// lands on a whole texel in both).
	scene.camera.position = {0.03, 3.02, 4.01}
	moved := fit(&scene, &g)
	origin := texel_of(moved, {}) - texel_of(sh, {})
	testing.expectf(t, abs(origin.x - math.round(origin.x)) < 1e-2 && abs(origin.y - math.round(origin.y)) < 1e-2, "on one grid: %v", origin)
	// Looking down on the floor beside the block, which is out of view
	// (above and behind the camera's frustum): its shadow is there.
	scene.camera = {position = {-0.6, 2.5, -1.2}, target = {-0.6, 0, -1.2}, fov = 20, near = 0.1, far = 100}
	scene.lights[0].position = {1, 1, 2}
	clear(&scene.draws)
	append(&scene.draws, Draw{plane(&g, 100, 100), compose({0, 0, 0}, {-math.PI / 2, 0, 0}), floor})
	append(&scene.draws, Draw{box(&g, 1.2, 0.1, 1.2), compose({0, 0.6, 0}), block})
	s: Software
	defer software_destroy(&s)
	px := software_render(&s, &scene, &g, nil, W, W)
	centre := px[(W / 2 * W + W / 2) * 4]
	scene.draws.material[1].flags = {}
	open := software_render(&s, &scene, &g, nil, W, W)[(W / 2 * W + W / 2) * 4]
	testing.expectf(t, open > 100 && centre < open / 2, "an unseen caster's shadow: %v, open %v", centre, open)
}

// InstancedMesh (per-instance transform + color), LineSegments (line_segments,
// polyline, wireframe), and Points (world-space and pixel-space).
@(test)
test_instancing_lines_and_points :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	s: Software
	defer software_destroy(&s)

	W :: 64
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 4}, fov = 45, near = 0.1, far = 50}
	m := MATERIAL_DEFAULT
	m.color = {1, 1, 1}
	m.flags = {.Basic}

	// 1. InstancedMesh: one draw with 2 instances (left red, right green).
	append(&scene.draws, Draw{box(&g, 0.8, 0.8, 0.2), compose(), m})
	insts := [2]Instance {
		{transform = compose({-0.8, 0, 0}), color = {1, 0, 0}, has_color = true},
		{transform = compose({ 0.8, 0, 0}), color = {0, 1, 0}, has_color = true},
	}
	scene_set_draw_instances(&scene, 0, scene_instances(&scene, insts[:]))
	px := software_render(&s, &scene, &g, nil, W, W)
	left_px := px[(32 * W + 18) * 4:][:4]
	right_px := px[(32 * W + 46) * 4:][:4]
	testing.expectf(t, left_px[0] > 220 && left_px[1] < 20, "left instance is red: %v", left_px)
	testing.expectf(t, right_px[1] > 220 && right_px[0] < 20, "right instance is green: %v", right_px)

	// Per-instance emissive in place of the material's, times its intensity
	// (past 1: 4 / (1 + 4) through Reinhard); `has_emissive` with none turns
	// the material's off.
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 4}, fov = 45, near = 0.1, far = 50}
	scene.tone_mapping = .Reinhard
	lit := MATERIAL_DEFAULT
	lit.color = {}
	lit.emissive = {1, 1, 1}
	lit.emissive_intensity = 4
	lit.flags = {.Basic}
	append(&scene.draws, Draw{box(&g, 0.8, 0.8, 0.2), compose(), lit})
	glows := [2]Instance {
		{transform = compose({-0.8, 0, 0}), emissive = {1, 0, 0}},
		{transform = compose({ 0.8, 0, 0}), has_emissive = true},
	}
	scene_set_draw_instances(&scene, 0, scene_instances(&scene, glows[:]))
	px = software_render(&s, &scene, &g, nil, W, W)
	left_px = px[(32 * W + 18) * 4:][:4]
	right_px = px[(32 * W + 46) * 4:][:4]
	testing.expectf(t, abs(int(left_px[0]) - int(srgb8(0.8))) <= 2 && left_px[1] < 5 && left_px[3] == 255, "left instance glows red at 4: %v", left_px)
	testing.expectf(t, right_px[0] < 5 && right_px[1] < 5 && right_px[3] == 255, "right instance's emissive is off: %v", right_px)

	// 2. LineSegments and Points: horizontal line across y = 0.5 and point at (0, -0.5, 0) in pixel space.
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 4}, fov = 45, near = 0.1, far = 50}
	line_mat := MATERIAL_DEFAULT
	line_mat.color = {1, 0.8, 0}
	line_mat.size = 6 // 6 pixels thick
	line_mat.flags = {.Basic, .No_Size_Attenuation}
	seg_id := line_segments(&g, {{-1, 0.5, 0}, {1, 0.5, 0}})
	append(&scene.draws, Draw{seg_id, compose(), line_mat})

	pt_mat := MATERIAL_DEFAULT
	pt_mat.color = {0, 0.8, 1}
	pt_mat.size = 10 // 10 pixels wide
	pt_mat.flags = {.Basic, .No_Size_Attenuation}
	pt_id := points(&g, {{0, -0.5, 0}})
	append(&scene.draws, Draw{pt_id, compose(), pt_mat})

	// Also verify polyline and wireframe geometry creation.
	poly_id := polyline(&g, {{-1, 0, 0}, {0, 1, 0}, {1, 0, 0}}, closed = true)
	wire_id := wireframe(&g, box(&g, 1, 1, 1))
	poly_geo, poly_ok := geometry_get(&g, poly_id)
	wire_geo, wire_ok := geometry_get(&g, wire_id)
	testing.expect(t, poly_ok && poly_geo.mode == .Lines && poly_geo.index_count == 6)
	testing.expect(t, wire_ok && wire_geo.mode == .Lines && wire_geo.index_count == 60)

	px_lp := software_render(&s, &scene, &g, nil, W, W)
	// Line at y = 0.5 projects near row y = 22, x = 32; Point at y = -0.5 projects near row y = 42, x = 32.
	line_hit := px_lp[(22 * W + 32) * 4:][:4]
	pt_hit := px_lp[(42 * W + 32) * 4:][:4]
	testing.expectf(t, line_hit[0] > 200 && line_hit[1] > 150, "pixel-sized line segment rendered at (32, 22): %v", line_hit)
	testing.expectf(t, pt_hit[2] > 200 && pt_hit[1] > 150, "pixel-sized point rendered at (32, 42): %v", pt_hit)
}

// Verifies MeshToonMaterial (`.Toon` 3-band quantized cel-shading) and
// inverted-hull cartoon outlines (`Material.outline_width`, `Material.outline_color`).
@(test)
test_toon_shading_and_outlines :: proc(t: ^testing.T) {
	// 1. The variant's shading (shade_fragment): within each of the 3
	// cel-shading plateaus (shadow: nl in 0..0.10, midtone: nl in 0.22..0.46,
	// lit: nl in 0.62..0.80) the diffuse shading is flat/quantized, with sharp
	// steps between plateaus.
	sm := Shading_Material{
		base      = {0.8, 0.4, 0.2},
		opacity   = 1,
		roughness = 0.9, // high roughness to isolate 3-band diffuse steps
		flags     = {.Toon},
	}
	lights := [1]Shading_Light{
		{
			kind   = .Directional,
			color  = {math.PI, math.PI, math.PI},
			vector = {0, 0, 1},
		},
	}
	programs: Programs
	defer programs_destroy(&programs)
	toon :: proc(p: ^Programs, sm: ^Shading_Material, lights: []Shading_Light, n: Vec3) -> Vec3 {
		return shade_fragment(p, sm, lights, {}, n, {0, 0, 5}).rgb
	}
	c_shadow_a := toon(&programs, &sm, lights[:], {0, 0, -1}) // nl = 0.0
	c_shadow_b := toon(&programs, &sm, lights[:], linalg.normalize(Vec3{1, 0, 0.08})) // nl ~ 0.08
	c_mid_a    := toon(&programs, &sm, lights[:], linalg.normalize(Vec3{1, 0, 0.30})) // nl ~ 0.29
	c_mid_b    := toon(&programs, &sm, lights[:], linalg.normalize(Vec3{1, 0, 0.45})) // nl ~ 0.41
	c_lit_a    := toon(&programs, &sm, lights[:], linalg.normalize(Vec3{1, 0, 0.90})) // nl ~ 0.67
	c_lit_b    := toon(&programs, &sm, lights[:], {0, 0, 1}) // nl = 1.0

	testing.expect(t, linalg.length(c_shadow_a - c_shadow_b) < 1e-5, "shadow band plateau is flat")
	testing.expect(t, linalg.length(c_mid_a - c_mid_b) < 1e-5, "midtone band plateau is flat")
	testing.expect(t, linalg.length(c_lit_a - c_lit_b) < 1e-5, "lit band plateau is flat")
	testing.expect(t, c_mid_a.r > c_shadow_a.r * 2.5 && c_lit_a.r > c_mid_a.r * 1.35, "distinct quantized steps between shadow, midtone, and lit bands")

	// 2. Inverted-hull outline rendering test: render a sphere with and without
	// a bright green outline (`outline_width = 0.12`, `outline_color = {0, 1, 0}`)
	// and verify the silhouette ring is filled with the outline color while the
	// interior remains the sphere's base color.
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	s: Software
	defer software_destroy(&s)

	W :: 64
	sph := sphere(&g, 0.8, 24, 16)
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 50}
	append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 3, position = {2, 3, 4}})

	mat := MATERIAL_DEFAULT
	mat.color = {1, 0.1, 0.1}
	mat.flags = {.Toon}
	append(&scene.draws, Draw{sph, compose(), mat})
	px_first := software_render(&s, &scene, &g, nil, W, W)
	px_no_outline := make([]u8, len(px_first), context.temp_allocator)
	copy(px_no_outline, px_first)

	// Enable outline on the draw.
	scene.draws.material[0].outline_width = 0.12
	scene.draws.material[0].outline_color = {0, 1, 0}
	px_outline := software_render(&s, &scene, &g, nil, W, W)

	// Center pixel (32, 32) is red in both; silhouette ring has green outline pixels where px_no_outline was transparent.
	center_px := px_outline[(32 * W + 32) * 4:][:4]
	testing.expectf(t, center_px[0] > 150 && center_px[1] < 80, "sphere interior remains red: %v", center_px)

	outline_ring_pixels := 0
	for i in 0 ..< W * W {
		if px_no_outline[i * 4 + 3] == 0 && px_outline[i * 4 + 3] == 255 {
			if px_outline[i * 4 + 1] > 200 && px_outline[i * 4 + 0] < 20 {
				outline_ring_pixels += 1
			}
		}
	}
	testing.expectf(t, outline_ring_pixels > 40, "inverted-hull outline forms a silhouette ring around the sphere (%d pixels)", outline_ring_pixels)
}




// A tube is per-frame triangles that expansion hands the renderers as
// dynamic geometry, wound outward; an instanced custom material draw becomes
// an instanced draw whose `instance_color` and `instance_id` are that instance's.
@(test)
test_tube_and_instance_builtins :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	shaders: Shaders
	defer shaders_destroy(&shaders)
	scene: Scene
	defer scene_destroy(&scene)
	exp: Expanded_Draws
	defer expanded_draws_destroy(&exp)

	tube := scene_tube(&scene, {{-1, 0, 0}, {0, 1, 0}, {1, 0, 0}}, 0.1, 8)
	testing.expect(t, tube >= SCENE_GEO_BIT && tube < DYNAMIC_GEO_BIT)
	geo := scene.path_geos[tube - SCENE_GEO_BIT]
	verts := scene.path_vertices[geo.first_vertex:][:geo.vertex_count]
	indices := scene.path_indices[geo.first_index:][:geo.index_count]
	bad := 0
	for i := 0; i + 2 < len(indices); i += 3 {
		a, b, c := verts[indices[i]], verts[indices[i + 1]], verts[indices[i + 2]]
		if linalg.dot(linalg.cross(b.position - a.position, c.position - a.position), a.normal + b.normal + c.normal) < 0 {
			bad += 1
		}
	}
	testing.expectf(t, bad == 0, "tube: %d triangles wound inward", bad)
	append(&scene.draws, Draw{tube, compose(), MATERIAL_DEFAULT})

	id, errs := shader(&shaders, {
		surface = "vec4 surface(Surface_In s, Params p) { return vec4(s.instance_color * float(s.instance_id + 1u) * 0.4, 1.0); }",
	})
	testing.expectf(t, id != 0 && len(errs) == 0, "errors: %v", errs)
	m := MATERIAL_DEFAULT
	m.shader = id
	append(&scene.draws, Draw{capsule(&g, 0.5, 1), compose(), m})
	scene_set_draw_instances(&scene, 1, scene_instances(&scene, {{transform = compose()}, {transform = compose({2, 0, 0}), color = {1, 0, 0}, has_color = true}}))

	view, proj := linalg.MATRIX4F32_IDENTITY, linalg.MATRIX4F32_IDENTITY
	out := expand_draws(&exp, &scene, &g, view, proj, 64, 64)
	// The tube into the expanded geometry; the instanced draw stays one
	// draw of its two rows.
	testing.expect_value(t, len(out.draws), 2)
	testing.expect(t, out.draws[0].geometry >= DYNAMIC_GEO_BIT)
	testing.expect_value(t, exp.draw_rows[0], Instance_Range{0, 1})
	testing.expect_value(t, exp.draw_rows[1], Instance_Range{1, 2})

	want := [2]struct {
		color: Vec3,
		id:    f32,
		x:     f32,
	}{{{1, 1, 1}, 0, 0}, {{1, 0, 0}, 1, 2}}
	for w, k in want {
		r := exp.rows[1 + k]
		testing.expectf(t, linalg.length(r.tint.rgb - w.color) < 1e-5 && r.tint.w == w.id && r.model[3].x == w.x, "instance %d: instance_color %v, instance_id %v, at %v", k, r.tint.rgb, r.tint.w, r.model[3].xyz)
	}
	scene.camera = {position = {1, 0, 5}, target = {1, 0, 0}, fov = 50, near = 0.1, far = 20}
	sw: Software
	defer software_destroy(&sw)
	px := software_render(&sw, &scene, &g, &shaders, 64, 64)
	// Right half shows red-tinted instance 1.
	testing.expect(t, px[(32 * 64 + 48) * 4] > 180 && px[(32 * 64 + 48) * 4 + 1] == 0, "second instance uses red instance_color")
}

// A custom shader's textures: found by name, and read as o3d reads them
// (uv (0.25, 0.75) is the image's top-left quarter; tex_fetch (0, 1) the
// top row's first texel). position() may not sample textures.
@(test)
test_shader_maps :: proc(t: ^testing.T) {
	shaders: Shaders
	defer shaders_destroy(&shaders)
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	desc := Shader_Desc {
		params   = "float fetch;\n",
		textures = {"other", "map"},
		surface  = `vec4 surface(Surface_In s, Params p) {
	vec4 a = tex_sample(tex(map), vec2(0.25, 0.75));
	vec4 b = tex_fetch(tex(map), ivec2(0, 1), 0);
	return vec4(mix(a.rgb, b.rgb, p.fetch) * tex_sample(tex(other), vec2(0.5)).rgb, 1.0);
}`,
	}
	id, errors := shader(&shaders, desc)
	testing.expect_value(t, len(errors), 0)
	testing.expect_value(t, shader_texture(&shaders, id, "other"), 0)
	testing.expect_value(t, shader_texture(&shaders, id, "map"), 1)
	testing.expect_value(t, shader_texture(&shaders, id, "nope"), -1)
	_, verrors := shader(&shaders, {
		textures = {"map"},
		position = `Vertex_Out position(Vertex_In v, Params p) { Vertex_Out o = vertex_out(v); o.position.x += tex_sample(tex(map), v.uv).r; return o; }`,
		surface  = `vec4 surface(Surface_In s, Params p) { return vec4(1.0); }`,
	})
	testing.expect(t, len(verrors) > 0, "sampling in position is rejected")

	// 2x2, rows from the top: red, green / blue, white.
	px := [16]u8{255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255}
	tex := texture_add(&textures, px[:], 2, 2)
	scene: Scene
	defer scene_destroy(&scene)
	for fetch in ([]f32{0, 1}) {
		scene_clear(&scene)
		scene.camera = {position = {0, 0, 1}, fov = 90, near = 0.1, far = 10}
		m := MATERIAL_DEFAULT
		m.shader = id
		m.shader_maps[shader_texture(&shaders, id, "map")] = tex
		m.params = scene_pack_params(&scene, &shaders, id, {"fetch", {fetch}})
		append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, 0}), m})
		s: Software
		out := software_render(&s, &scene, &g, &shaders, 8, 8, &textures)
		// `other` has no texture: white.
		testing.expectf(t, out[(4 * 8 + 4) * 4] == 255 && out[(4 * 8 + 4) * 4 + 1] < 8, "fetch %v: the top-left texel (red), got %v", fetch, out[(4 * 8 + 4) * 4:][:4])
		software_destroy(&s)
	}
}

// A transparent material whose only transparency is its alpha map blends:
// where the map's green is 0, what is behind shows through.
@(test)
test_alpha_map_blends :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	scene: Scene
	defer scene_destroy(&scene)
	clear_px := [4]u8{0, 0, 0, 255} // green 0: fully transparent
	clear_id := texture_add(&textures, clear_px[:], 1, 1)
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 2}, fov = 60, near = 0.1, far = 10}
	behind, front := MATERIAL_DEFAULT, MATERIAL_DEFAULT
	behind.color, behind.flags = {1, 0, 0}, {.Basic}
	front.color, front.flags, front.alpha_map = {1, 1, 1}, {.Basic, .Transparent}, clear_id
	append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, -1}), behind})
	append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, 0}), front})
	s: Software
	defer software_destroy(&s)
	px := software_render(&s, &scene, &g, nil, 8, 8, &textures)
	c := px[(4 * 8 + 4) * 4:][:4]
	testing.expectf(t, c[0] > 240 && c[1] < 16 && c[2] < 16, "the red plane behind shows through: %v", c)
}

// HDR textures: a Radiance file decodes (by oicut) to linear half floats
// past 1, their mipmaps average in float, an environment's radiance and
// irradiance keep values past 1, and sampling reads them linear.
@(test)
test_hdr_textures :: proc(t: ^testing.T) {
	textures: Textures
	defer textures_destroy(&textures)
	// 2x2 flat RGBE: (128, 64, 32) at exponent 129, then (128, 128, 128) at 136
	// three times; a sample is (m + 0.5) * 2^(e - 136), Radiance's definition.
	hdr := "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n"
	data := make([dynamic]u8, context.temp_allocator)
	append(&data, hdr)
	append(&data, 128, 64, 32, 129)
	for _ in 0 ..< 3 {
		append(&data, 128, 128, 128, 136)
	}
	id, ok := texture_decode(&textures, data[:])
	testing.expect(t, ok, "the .hdr decodes")
	tex, _ := texture_get(&textures, id)
	testing.expect(t, tex.hdr && tex.width == 2 && tex.levels == 2, "an HDR texture with its mip")
	top := textures.hdr_texels[tex.mips[0]]
	testing.expect_value(t, [3]f32{f32(top.r), f32(top.g), f32(top.b)}, [3]f32{128.5, 64.5, 32.5} / 128)
	mip := textures.hdr_texels[tex.mips[1]]
	testing.expect(t, abs(f32(mip.r) - (128.5 / 128 + 3 * 128.5) / 4) < 0.5, "the mip averages in float")

	// An environment at 100 everywhere: its maps stay at 100.
	EW, EH :: 16, 8
	env: [EW * EH * 4]f32
	for &v in env {
		v = 100
	}
	env_id := texture_add_hdr(&textures, env[:], EW, EH)
	rad, irr, eok := environment_prefilter(&textures, env_id)
	testing.expect(t, eok, "prefiltered")
	rt, _ := texture_get(&textures, rad)
	it, _ := texture_get(&textures, irr)
	testing.expect(t, rt.hdr && it.hdr, "HDR maps")
	testing.expect(t, abs(f32(textures.hdr_texels[it.mips[0] + 5].g) - 100) < 0.5, "irradiance 100")
	testing.expect(t, abs(f32(textures.hdr_texels[rt.mips[3]].r) - 100) < 0.5, "a rough radiance level 100")
}

// A shadow-only material (three.js's ShadowMaterial) draws nothing where
// it is lit and its colour at its opacity where a caster's shadow falls
// (test_software_shadow's box, light and bands).
@(test)
test_shadow_only :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 8, 0.01}, fov = 60, near = 0.1, far = 100}
	append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 3, position = {0, 5, 5}, cast_shadow = true, shadow = {map_size = 256, bias = -0.02}})
	under, catcher, block := MATERIAL_DEFAULT, MATERIAL_DEFAULT, MATERIAL_DEFAULT
	under.color, under.flags = {1, 0, 0}, {.Basic}
	catcher.color, catcher.opacity, catcher.flags = {0, 0, 1}, 0.5, {.Shadow_Only}
	block.flags = {.Cast_Shadow, .Basic}
	append(&scene.draws, Draw{plane(&g, 6, 6), compose({0, -0.01, 0}, {-math.PI / 2, 0, 0}), under})
	append(&scene.draws, Draw{plane(&g, 6, 6), compose({0, 0, 0}, {-math.PI / 2, 0, 0}), catcher})
	append(&scene.draws, Draw{box(&g, 4.8, 0.3, 1.2), compose({0, 1.5, 0}), block})
	W :: 128
	s: Software
	defer software_destroy(&s)
	px := software_render(&s, &scene, &g, nil, W, W)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	SHADOW_Y, OPEN_Y, X :: 42, 24, 44
	lit := at(px, X, OPEN_Y)
	testing.expectf(t, lit.r > 250 && lit.b < 4, "lit: nothing drawn over the red, got %v", lit)
	shade := at(px, X, SHADOW_Y)
	testing.expectf(t, shade.b > 120 && shade.r > 100 && shade.r < 220, "shadowed: blue at half over red, got %v", shade)
}

// camera_project puts a point where the renderers draw it: a small sphere's
// centre projects onto its pixels; a point behind the camera is not in
// front; nearer points have smaller depths.
@(test)
test_camera_project :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W, H :: 96, 64
	cameras := [2]Camera{{position = {3, 2, 5}, target = {0, 0.5, 0}, fov = 45, near = 0.1, far = 50}, {position = {0, 6, 6}, target = {0, 0, 0}, orthographic = true, height = 8, near = 0.1, far = 50}}
	for cam in cameras {
		scene_clear(&scene)
		scene.camera = cam
		dot := MATERIAL_DEFAULT
		dot.color, dot.flags = {1, 0, 0}, {.Basic}
		at := Vec3{1.2, 0.8, -0.7}
		append(&scene.draws, Draw{sphere(&g, 0.08, 12, 8), compose(at), dot})
		s: Software
		px := software_render(&s, &scene, &g, nil, W, H)
		pixel, depth, in_front := camera_project(cam, W, H, at)
		testing.expect(t, in_front && depth > 0 && depth < 1, "in front, depth in 0..1")
		x, y := int(pixel.x), int(pixel.y)
		i := (y * W + x) * 4
		testing.expectf(t, x >= 0 && x < W && y >= 0 && y < H && px[i] > 200 && px[i + 1] < 40, "the sphere is drawn at %v: %v", pixel, px[i:][:4])
		software_destroy(&s)
		_, near_depth, _ := camera_project(cam, W, H, linalg.lerp(cam.position, at, 0.5))
		testing.expect(t, near_depth > depth, "a nearer point has a greater depth (reversed)")
	}
	_, _, in_front := camera_project(cameras[0], W, H, cameras[0].position * 2 - cameras[0].target)
	testing.expect(t, !in_front, "behind the camera")
}

// The frame's depth (Scene.depth): what camera_project says of a point on
// the nearest opaque surface; a point behind it is hidden (its projected
// depth is past the map's); blended draws are not in it; nothing without
// asking.
@(test)
test_frame_depth :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0.3, 0.4, 4}, target = {0, 0, 0}, fov = 50, near = 0.1, far = 20}
	scene.depth = true
	wall, glass := MATERIAL_DEFAULT, MATERIAL_DEFAULT
	wall.flags = {.Basic}
	glass.flags, glass.opacity = {.Basic, .Transparent}, 0.5
	append(&scene.draws, Draw{plane(&g, 6, 6), compose({0, 0, 0}), wall})
	append(&scene.draws, Draw{plane(&g, 6, 6), compose({0, 0, 1}), glass})
	W, H :: 80, 60
	s: Software
	defer software_destroy(&s)
	software_render(&s, &scene, &g, nil, W, H)
	depth := software_depth(&s)
	testing.expect_value(t, len(depth), W * H)
	on_wall := Vec3{0.4, -0.3, 0}
	px, d, _ := camera_project(scene.camera, W, H, on_wall)
	at := depth[int(px.y) * W + int(px.x)]
	testing.expectf(t, abs(at - d) < 2e-3, "the wall's depth (not the glass's): map %v, point %v", at, d)
	_, behind, _ := camera_project(scene.camera, W, H, on_wall - {0, 0, 1})
	testing.expect(t, behind < at, "a point behind the wall is hidden (reversed: less)")
	scene.depth = false
	software_render(&s, &scene, &g, nil, W, H)
	testing.expect_value(t, len(software_depth(&s)), 0)
}

// Particles: drawn farthest first whatever their order (the near one's
// colour over the far one's), added with .Additive, faded near what they
// cut with softness.
@(test)
test_particles :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 32
	s: Software
	defer software_destroy(&s)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	frame :: proc(scene: ^Scene) {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20}
	}
	// Near red listed first, far blue second: red still on top.
	frame(&scene)
	m := MATERIAL_DEFAULT
	pair := [2]Particle{{position = {0, 0, 1}, size = 2, color = {1, 0, 0, 1}}, {position = {0, 0, -1}, size = 2, color = {0, 0, 1, 1}}}
	append(&scene.draws, Draw{scene_particles(&scene, pair[:]), compose({0, 0, 0}), m})
	c := at(software_render(&s, &scene, &g, nil, W, W), W / 2, W / 2)
	testing.expectf(t, c.r > 250 && c.b < 4, "the near particle on top: %v", c)

	// Added: two half reds make a full red.
	frame(&scene)
	add := MATERIAL_DEFAULT
	add.color, add.flags = {1, 0, 0}, {.Additive}
	halves := [2]Particle{{position = {0, 0, 0}, size = 2, color = {1, 1, 1, 0.5}}, {position = {0, 0, 0.5}, size = 2, color = {1, 1, 1, 0.5}}}
	append(&scene.draws, Draw{scene_particles(&scene, halves[:]), compose({0, 0, 0}), add})
	c = at(software_render(&s, &scene, &g, nil, W, W), W / 2, W / 2)
	testing.expectf(t, c.r > 250, "two halves added: %v", c)

	// Soft: a particle half through a wall fades toward where it meets it.
	frame(&scene)
	wall := MATERIAL_DEFAULT
	wall.flags = {.Basic}
	wall.color = {0, 0, 0}
	append(&scene.draws, Draw{plane(&g, 10, 10), compose({0, 0, 0}, {0, 0.8, 0}), wall})
	soft := MATERIAL_DEFAULT
	soft.color, soft.softness = {1, 1, 1}, 1
	one := [1]Particle{{position = {0, 0, 0.3}, size = 3, color = {1, 1, 1, 1}}}
	append(&scene.draws, Draw{scene_particles(&scene, one[:]), compose({0, 0, 0}), soft})
	px := software_render(&s, &scene, &g, nil, W, W)
	// The wall turns about y: on one side it is behind the particle (faded
	// a little), on the other nearly at it (faded most).
	left, right := at(px, W / 2 - 8, W / 2), at(px, W / 2 + 8, W / 2)
	testing.expectf(t, left.r != right.r && min(left.r, right.r) < 200, "faded by how far the wall is behind: %v %v", left, right)
}

// A particle moving across the shutter smears along its way: its light
// spread over the way (the row's light the same), not across it; still
// with no shutter or no velocity.
@(test)
test_particle_smear :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 96
	s: Software
	defer software_destroy(&s)
	// The centre row's light (linear) and the columns and rows lit.
	Seen :: struct {
		light:      f32,
		lo_x, hi_x: int,
		lo_y, hi_y: int,
	}
	look :: proc(s: ^Software, scene: ^Scene, g: ^Geometries, velocity: Vec3, shutter: f32) -> Seen {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20, shutter = shutter}
		m := MATERIAL_DEFAULT
		one := [1]Particle{{position = {0, 0, 0}, size = 0.5, color = 1, velocity = velocity}}
		append(&scene.draws, Draw{scene_particles(scene, one[:]), compose({0, 0, 0}), m})
		px := software_render(s, scene, g, nil, W, W)
		seen := Seen{lo_x = W, lo_y = W, hi_x = -1, hi_y = -1}
		for y in 0 ..< W {
			for x in 0 ..< W {
				// Premultiplied over nothing: the colour encoded, then
				// times the coverage.
				r, a := px[(y * W + x) * 4], px[(y * W + x) * 4 + 3]
				if a == 0 {
					continue
				}
				seen.lo_x, seen.hi_x = min(seen.lo_x, x), max(seen.hi_x, x)
				seen.lo_y, seen.hi_y = min(seen.lo_y, y), max(seen.hi_y, y)
				if y == W / 2 {
					seen.light += srgb_to_linear(f32(r) / f32(a)) * f32(a) / 255
				}
			}
		}
		return seen
	}
	still := look(&s, &scene, &g, {}, 0)
	smeared := look(&s, &scene, &g, {2, 0, 0}, 1)
	testing.expectf(t, look(&s, &scene, &g, {2, 0, 0}, 0) == still && look(&s, &scene, &g, {}, 1) == still, "still without a shutter or a velocity")
	// 2 world units at 5 m with 40 degrees: about 53 px more.
	grown := (smeared.hi_x - smeared.lo_x) - (still.hi_x - still.lo_x)
	testing.expectf(t, grown >= 50 && grown <= 56, "smeared along its way: %v -> %v", still, smeared)
	testing.expectf(t, smeared.lo_y == still.lo_y && smeared.hi_y == still.hi_y, "not across it: %v -> %v", still, smeared)
	testing.expectf(t, abs(smeared.light / still.light - 1) < 0.05, "its light kept: %v -> %v", still.light, smeared.light)
}

// point_hidden: points on a steeply tilted surface are not hidden by it
// (no bias), a point a little behind it is, one in front is not, one
// behind the camera or off the frame is.
@(test)
test_point_hidden :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 0.5, 4}, target = {0, 0, 0}, fov = 50, near = 0.1, far = 50}
	scene.depth = true
	wall := MATERIAL_DEFAULT
	wall.flags = {.Basic}
	tilt := compose({0, 0, 0}, {0, 1.2, 0})
	append(&scene.draws, Draw{plane(&g, 6, 6), tilt, wall})
	W, H :: 64, 48
	s: Software
	defer software_destroy(&s)
	software_render(&s, &scene, &g, nil, W, H)
	depths := software_depth(&s)
	hidden_on := 0
	for i in 0 ..< 200 {
		u := f32(i % 20) / 19 * 2.4 - 1.2
		v := f32(i / 20) / 9 * 2 - 1
		on := (tilt * Vec4{u, v, 0, 1}).xyz
		hidden_on += 1 if point_hidden(scene.camera, depths, W, H, on) else 0
	}
	testing.expectf(t, hidden_on == 0, "%d of 200 points on the wall hidden by it", hidden_on)
	n := (tilt * Vec4{0, 0, 1, 0}).xyz
	testing.expect(t, point_hidden(scene.camera, depths, W, H, -n * 0.05), "a point just behind the wall is hidden")
	testing.expect(t, !point_hidden(scene.camera, depths, W, H, n * 0.05), "one in front is not")
	testing.expect(t, point_hidden(scene.camera, depths, W, H, {0, 0.5, 6}), "behind the camera")
	testing.expect(t, point_hidden(scene.camera, depths, W, H, {40, 0, 0}), "off the frame")
}

// A particle's opacity outside 0..1 (an emitter's fade overshooting) is
// clamped as the GPU's 8-bit target clamps it: no channel spills into
// another (the software renderer drew green and blue specks).
@(test)
test_particle_opacity_clamped :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 16
	s: Software
	defer software_destroy(&s)
	for flags in ([]Material_Flags{{.Additive}, {}}) {
		for a in ([]f32{-0.2, 1.7}) {
			scene_clear(&scene)
			scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20}
			m := MATERIAL_DEFAULT
			m.color, m.flags = {1, 0.5, 0.25}, flags
			one := [1]Particle{{position = {0, 0, 0}, size = 3, color = {1, 1, 1, a}}}
			append(&scene.draws, Draw{scene_particles(&scene, one[:]), compose({0, 0, 0}), m})
			px := software_render(&s, &scene, &g, nil, W, W)
			i := (W / 2 * W + W / 2) * 4
			c := [4]u8{px[i], px[i + 1], px[i + 2], px[i + 3]}
			want := [4]u8{} if a < 0 else {255, 128, 64, 255}
			testing.expectf(t, within_level(c, want), "%v, opacity %v: %v, want %v", flags, a, c, want)
		}
	}
}

// Additive particles over a background, as the GPU draws them: their light
// added to the background's at full strength (not dimmed by their alpha),
// the sum clamped at full (it wrapped once: red to 0, green/blue specks).
@(test)
test_additive_over_background :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	scene: Scene
	defer scene_destroy(&scene)
	sky_px := [4]u8{100, 50, 25, 255}
	sky := texture_add(&textures, sky_px[:], 1, 1)
	W :: 16
	s: Software
	defer software_destroy(&s)
	for n in 1 ..= 2 {
		scene_clear(&scene)
		scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20}
		scene.background = sky
		m := MATERIAL_DEFAULT
		m.color, m.flags = {200.0 / 255, 200.0 / 255, 200.0 / 255}, {.Additive}
		rows := [2]Particle{{position = {0, 0, 0}, size = 3, color = 1}, {position = {0, 0, 0.1}, size = 3, color = 1}}
		append(&scene.draws, Draw{scene_particles(&scene, rows[:n]), compose({0, 0, 0}), m})
		px := software_render(&s, &scene, &g, nil, W, W, &textures)
		i := (W / 2 * W + W / 2) * 4
		c := [4]u8{px[i], px[i + 1], px[i + 2], px[i + 3]}
		want := added(sky_px, {200, 200, 200}, n)
		testing.expectf(t, c == want, "%d added over the sky: %v, want %v", n, c, want)
	}
}

// sRGB bytes' light added, `n` times `b` over `a`, back in sRGB bytes
// (clamped at full).
@(private = "file")
added :: proc(a: [4]u8, b: [3]u8, n: int) -> (out: [4]u8) {
	for c in 0 ..< 3 {
		l := srgb_to_linear(f32(a[c]) / 255) + f32(n) * srgb_to_linear(f32(b[c]) / 255)
		out[c] = u8(math.round(linear_to_srgb(min(l, 1)) * 255))
	}
	out[3] = a[3]
	return
}

// An additive mesh (any material, not only particles): drawn with the
// transparent ones, so an opaque plane behind it listed after it is under
// it, and its light added to that plane's and to the sky's, clamped.
@(test)
test_additive_mesh :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	scene: Scene
	defer scene_destroy(&scene)
	sky_px := [4]u8{100, 50, 25, 255}
	scene.background = texture_add(&textures, sky_px[:], 1, 1)
	scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20}
	add := MATERIAL_DEFAULT
	add.color, add.flags = {200.0 / 255, 200.0 / 255, 200.0 / 255}, {.Basic, .Additive}
	append(&scene.draws, Draw{plane(&g, 2, 2), compose({0, 0, 0}), add})
	red := MATERIAL_DEFAULT
	red.color, red.flags = {1, 0, 0}, {.Basic}
	append(&scene.draws, Draw{plane(&g, 0.5, 0.5), compose({0, 0, -1}), red})
	W :: 32
	s: Software
	defer software_destroy(&s)
	px := software_render(&s, &scene, &g, nil, W, W, &textures)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	testing.expectf(t, at(px, W / 2, W / 2) == added({255, 0, 0, 255}, {200, 200, 200}, 1), "added to the plane behind: %v", at(px, W / 2, W / 2))
	testing.expectf(t, at(px, W / 2, 9) == added(sky_px, {200, 200, 200}, 1), "added to the sky: %v", at(px, W / 2, 9))
	testing.expectf(t, at(px, 1, 1) == {100, 50, 25, 255}, "the sky: %v", at(px, 1, 1))
}

// A probed particle (`occlusion_radius`), drawn over everything: whole in
// the open, faded by the share of its disc a wall's edge hides, gone
// behind the wall, and gone with its point off the frame though its quad
// is on it.
@(test)
test_particle_occlusion :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 32
	s: Software
	defer software_destroy(&s)
	frame :: proc(scene: ^Scene, g: ^Geometries, s: ^Software, wall_x: f32, p: Particle, radius: f32 = 4) -> f32 {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20}
		if wall_x < 10 {
			// A wall whose right edge is at x = wall_x.
			black := MATERIAL_DEFAULT
			black.color, black.flags = {0, 0, 0}, {.Basic}
			append(&scene.draws, Draw{plane(g, 4, 4), compose({wall_x - 2, 0, 1}), black})
		}
		m := MATERIAL_DEFAULT
		m.color, m.flags = {200.0 / 255, 200.0 / 255, 200.0 / 255}, {.Basic, .Additive, .No_Size_Attenuation}
		m.depth_offset, m.occlusion_radius = 1e6, radius
		rows := [1]Particle{p}
		append(&scene.draws, Draw{scene_particles(scene, rows[:]), compose({0, 0, 0}), m})
		px := software_render(s, scene, g, nil, W, W)
		return f32(px[(W / 2 * W + W / 2) * 4]) / 200
	}
	open := Particle{position = {0, 0, 0}, size = 6, color = 1}
	testing.expectf(t, abs(frame(&scene, &g, &s, 100, open) - 1) < 0.01, "in the open: whole")
	half := frame(&scene, &g, &s, 0, open)
	testing.expectf(t, half > 0.3 && half < 0.7, "half behind the wall's edge: %v", half)
	testing.expectf(t, frame(&scene, &g, &s, 2, open) == 0, "behind the wall: gone")
	testing.expectf(t, frame(&scene, &g, &s, 2, open, radius = 0) > 0.95, "behind the wall, not probed: drawn over it")
	// Its point past the frame's right edge, its quad moved back onto it.
	off := Particle{position = {2.5, 0, 0}, size = 6, color = 1, offset = {-3.66, 0}}
	testing.expectf(t, frame(&scene, &g, &s, 100, off) == 0, "its point off the frame: gone")
	testing.expectf(t, frame(&scene, &g, &s, 100, off, radius = 0) > 0.95, "its quad on the frame (not probed: drawn)")
	off.position.x, off.offset.x = 0.1, -0.4
	testing.expectf(t, frame(&scene, &g, &s, 100, off) > 0.95, "its point on the frame: whole")
}

// Vertex colours (`.Vertex_Colors`): a triangle's corners' colours
// interpolated in linear light, their alpha fading a blended panel over a
// plane behind, a polyline's gradient along it and points' own colours;
// without the flag the material's colour.
@(test)
test_vertex_colors :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 64
	s: Software
	defer software_destroy(&s)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	near :: proc(a, b: [4]u8, tol: int) -> bool {
		for k in 0 ..< 4 {
			if abs(int(a[k]) - int(b[k])) > tol {
				return false
			}
		}
		return true
	}
	ortho :: proc(scene: ^Scene) {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 5}, orthographic = true, height = 2, near = 0.1, far = 20}
	}
	// A quad, its left corners red and opaque, its right blue and clear.
	quad := [4]Vertex{
		{position = {-1, -1, 0}, normal = {0, 0, 1}, color = {255, 0, 0, 255}},
		{position = {1, -1, 0}, normal = {0, 0, 1}, color = {0, 0, 255, 0}},
		{position = {1, 1, 0}, normal = {0, 0, 1}, color = {0, 0, 255, 0}},
		{position = {-1, 1, 0}, normal = {0, 0, 1}, color = {255, 0, 0, 255}},
	}
	idx := [6]u32{0, 1, 2, 0, 2, 3}
	q := geometry_add(&g, quad[:], idx[:])
	ortho(&scene)
	m := MATERIAL_DEFAULT
	m.flags = {.Basic, .Vertex_Colors}
	append(&scene.draws, Draw{q, compose({0, 0, 0}), m})
	px := software_render(&s, &scene, &g, nil, W, W)
	testing.expectf(t, near(at(px, 0, W / 2), {255, 0, 0, 255}, 24), "the left edge red: %v", at(px, 0, W / 2))
	testing.expectf(t, near(at(px, W - 1, W / 2), {0, 0, 255, 255}, 24), "the right edge blue (opaque: alpha not read): %v", at(px, W - 1, W / 2))
	// Halfway, in linear light: each channel half its linear value.
	mid := u8(math.round(linear_to_srgb(0.5) * 255))
	testing.expectf(t, near(at(px, W / 2, W / 2), {mid, 0, mid, 255}, 3), "the middle: %v, want %v", at(px, W / 2, W / 2), mid)
	// Blended over a white plane behind: clear at the right edge.
	ortho(&scene)
	white := MATERIAL_DEFAULT
	white.flags = {.Basic}
	append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, -1}), white})
	m.flags += {.Transparent}
	append(&scene.draws, Draw{q, compose({0, 0, 0}), m})
	px = software_render(&s, &scene, &g, nil, W, W)
	// The left pixels' centres are 1/128 of the way to the clear blue: the
	// white shows through by 1/128 and the blue adds as much, in light.
	leak, blue := u8(math.round(linear_to_srgb(1.0 / 128) * 255)), u8(math.round(linear_to_srgb(2.0 / 128) * 255))
	testing.expectf(t, near(at(px, 0, W / 2), {255, leak, blue, 255}, 3), "opaque at the left: %v, want %v", at(px, 0, W / 2), [4]u8{255, leak, blue, 255})
	testing.expectf(t, near(at(px, W - 1, W / 2), {255, 255, 255, 255}, 24), "clear at the right: %v", at(px, W - 1, W / 2))
	// Without the flag: the material's colour.
	ortho(&scene)
	m.flags = {.Basic}
	m.color = {0, 1, 0}
	append(&scene.draws, Draw{q, compose({0, 0, 0}), m})
	px = software_render(&s, &scene, &g, nil, W, W)
	testing.expectf(t, at(px, 0, W / 2) == {0, 255, 0, 255}, "the material's colour: %v", at(px, 0, W / 2))
	// A polyline red to blue, and points of their own colours.
	ortho(&scene)
	line_pts := [2]Vec3{{-1.2, 0.5, 0}, {1.2, 0.5, 0}}
	line_c := [2]Vec4{{1, 0, 0, 1}, {0, 0, 1, 1}}
	pt_pts := [2]Vec3{{-0.5, -0.5, 0}, {0.5, -0.5, 0}}
	pt_c := [2]Vec4{{0, 1, 0, 1}, {1, 1, 0, 1}}
	thick := MATERIAL_DEFAULT
	thick.size, thick.flags = 6, {.Basic, .Vertex_Colors, .No_Size_Attenuation}
	append(&scene.draws, Draw{scene_polyline(&scene, line_pts[:], colors = line_c[:]), compose({0, 0, 0}), thick})
	append(&scene.draws, Draw{scene_points(&scene, pt_pts[:], pt_c[:]), compose({0, 0, 0}), thick})
	px = software_render(&s, &scene, &g, nil, W, W)
	y := W / 4
	testing.expectf(t, at(px, 2, y).r > 200 && at(px, 2, y).b < 120, "the line red at its start: %v", at(px, 2, y))
	testing.expectf(t, at(px, W - 3, y).b > 200 && at(px, W - 3, y).r < 120, "blue at its end: %v", at(px, W - 3, y))
	testing.expectf(t, at(px, W / 4, 3 * W / 4) == {0, 255, 0, 255}, "a green point: %v", at(px, W / 4, 3 * W / 4))
	testing.expectf(t, at(px, 3 * W / 4, 3 * W / 4) == {255, 255, 0, 255}, "a yellow point: %v", at(px, 3 * W / 4, 3 * W / 4))
}

// Depth precision: two layers 0.005 apart 200 units out with near 1 and
// far 40000 (a solar panel's, with an Earth in the frame). With depth 0 at
// near the two depths were a few float steps apart near 1 and the far
// layer showed through; reversed, floats are dense there and the near
// layer wins everywhere, drawn either order.
@(test)
test_depth_precision :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 64
	s: Software
	defer software_destroy(&s)
	for order in 0 ..< 2 {
		scene_clear(&scene)
		scene.camera = {position = {0, 0, 0}, target = {0.3, 0.2, -1}, fov = 40, near = 1, far = 40000}
		red, blue := MATERIAL_DEFAULT, MATERIAL_DEFAULT
		red.color, red.flags = {1, 0, 0}, {.Basic}
		blue.color, blue.flags = {0, 0, 1}, {.Basic}
		// Tilted so each pixel's depths come from the triangles' slopes.
		front := Draw{plane(&g, 400, 400), compose({60, 40, -200}, {0.4, 0.3, 0}), red}
		back := Draw{plane(&g, 400, 400), compose({60, 40, -200} + linalg.normalize(Vec3{0.3, 0.2, -1}) * 0.005, {0.4, 0.3, 0}), blue}
		if order == 0 {
			append(&scene.draws, front, back)
		} else {
			append(&scene.draws, back, front)
		}
		px := software_render(&s, &scene, &g, nil, W, W)
		through := 0
		for i := 0; i < len(px); i += 4 {
			if px[i + 2] > px[i] {
				through += 1
			}
		}
		testing.expectf(t, through == 0, "order %d: the far layer shows at %d of %d pixels", order, through, W * W)
	}
}

// Triplanar mapping on a mesh without uvs: projected in the object's
// frame the pattern moves with it (the same pixels a quarter of a unit
// along), in the world's it stays (the same pixels where it was); by uv
// the mesh reads one texel, a flat colour.
@(test)
test_triplanar :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	scene: Scene
	defer scene_destroy(&scene)
	// 4 x 4 cells of 4 texels: a quarter of a unit each.
	checker: [16 * 16 * 4]u8
	for i in 0 ..< 256 {
		v := u8(230 if (i % 16 / 4 + i / 64) % 2 == 0 else 30)
		checker[i * 4], checker[i * 4 + 1], checker[i * 4 + 2], checker[i * 4 + 3] = v, v, v, 255
	}
	tex := texture_add(&textures, checker[:], 16, 16)
	sv, si, _ := geometry_mesh(&g, plane(&g, 1.5, 1.5))
	verts := make([]Vertex, len(sv), context.temp_allocator)
	copy(verts, sv)
	for &v in verts {
		v.uv = {}
	}
	quad := geometry_add(&g, verts, si)
	W :: 64 // 32 pixels a unit
	s: Software
	defer software_destroy(&s)
	frame :: proc(scene: ^Scene, g: ^Geometries, s: ^Software, textures: ^Textures, quad: Geometry_Id, tex: Texture_Id, projection: Map_Projection, x: f32) -> []u8 {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 5}, orthographic = true, height = 2, near = 0.1, far = 20}
		m := MATERIAL_DEFAULT
		m.flags, m.color_map, m.projection = {.Basic}, tex, projection
		append(&scene.draws, Draw{quad, compose({x, 0, 0}), m})
		px := software_render(s, scene, g, nil, W, W, textures)
		out := make([]u8, len(px), context.temp_allocator)
		copy(out, px)
		return out
	}
	same :: proc(a, b: []u8, ax, bx, x0, x1: int) -> (worst: int) {
		for y in 16 ..< 48 {
			for x in x0 ..< x1 {
				worst = max(worst, abs(int(a[(y * W + x + ax) * 4]) - int(b[(y * W + x + bx) * 4])))
			}
		}
		return
	}
	a := frame(&scene, &g, &s, &textures, quad, tex, .Object, 0)
	b := frame(&scene, &g, &s, &textures, quad, tex, .Object, 0.25)
	contrast := 0
	for x in 16 ..< 48 {
		contrast = max(contrast, abs(int(a[(36 * W + x) * 4]) - int(a[(36 * W + 16) * 4])))
	}
	testing.expectf(t, contrast > 120, "the checker shows: %d", contrast)
	testing.expectf(t, same(a, b, 0, 8, 16, 48) <= 2, "object: moved with it, %d", same(a, b, 0, 8, 16, 48))
	testing.expectf(t, same(a, b, 0, 0, 16, 48) > 100, "object: not where it was")
	a = frame(&scene, &g, &s, &textures, quad, tex, .World, 0)
	b = frame(&scene, &g, &s, &textures, quad, tex, .World, 0.25)
	testing.expectf(t, same(a, b, 0, 0, 16, 48) <= 2, "world: stays, %d", same(a, b, 0, 0, 16, 48))
	a = frame(&scene, &g, &s, &textures, quad, tex, .Uv, 0)
	testing.expectf(t, same(a, a, 0, 3, 16, 44) == 0, "by uv: one texel")
}

// A custom material calling `shadow_at`: dark under a box the shadow light
// sees, lit beside it, lit everywhere when no light casts, tinted by its custom texture.
@(test)
test_shader_shadow :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	shaders: Shaders
	defer shaders_destroy(&shaders)
	scene: Scene
	defer scene_destroy(&scene)
	id, errors := shader(&shaders, {
		textures = {"tint"},
		surface  = `vec4 surface(Surface_In s, Params p) {
	return vec4(vec3(shadow_at(s.world_pos, s.normal)) * tex_sample(tex(tint), vec2(0.5)).rgb, 1.0);
}`,
	})
	testing.expectf(t, len(errors) == 0, "compiles: %v", errors)
	sh := shader_get(&shaders, id)
	testing.expect(t, sh != nil && sh.reads_shadow && shader_texture(&shaders, id, "tint") == 0, "reads_shadow detected via oplat_channels and custom texture slot at 0")
	W :: 32
	s: Software
	defer software_destroy(&s)
	for casting in ([]bool{true, false}) {
		scene_clear(&scene)
		scene.camera = {position = {0, 6, 0.01}, target = {0, 0, 0}, orthographic = true, height = 4, near = 0.1, far = 20}
		append(&scene.lights, Light{kind = .Directional, color = 1, intensity = 1, position = {3, 5, 0}, cast_shadow = casting})
		floor := MATERIAL_DEFAULT
		floor.shader, floor.flags = id, {.Receive_Shadow}
		append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, 0}, {-math.PI / 2, 0, 0}), floor})
		caster := MATERIAL_DEFAULT
		caster.flags = {.Cast_Shadow, .Basic}
		append(&scene.draws, Draw{box(&g, 1, 0.2, 1), compose({1, 2, 0}), caster})
		px := software_render(&s, &scene, &g, &shaders, W, W)
		// The sun slants from +x: the box's shadow falls on x -0.7 .. 0.3,
		// beside it (seen from above at x 0.5 .. 1.5).
		under := px[(W / 2 * W + 13) * 4]
		open := px[(W / 2 * W + 4) * 4]
		if casting {
			testing.expectf(t, under < 20 && open > 240, "shadowed under the box (%d), lit beside it (%d)", under, open)
		} else {
			testing.expectf(t, under > 240 && open > 240, "no light casts: lit (%d, %d)", under, open)
		}
	}
}

// srgb_to_linear turns a display colour into the linear light a basic material
// of that colour writes.
@(test)
test_shader_srgb_eotf :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	shaders: Shaders
	defer shaders_destroy(&shaders)
	scene: Scene
	defer scene_destroy(&scene)
	id, errors := shader(&shaders, {
		params  = "vec3 shown;\n",
		surface = `vec4 surface(Surface_In s, Params p) { return srgb_to_linear(vec4(p.shown, 1.0)); }`,
	})
	testing.expectf(t, len(errors) == 0, "compiles: %v", errors)
	W :: 8
	s: Software
	defer software_destroy(&s)
	for shown in ([]Vec3{{0.9, 0.5, 0.2}, {0.02, 0.04, 0.6}, {1, 0, 0.3}}) {
		pixels: [2][4]u8
		for custom, k in ([]bool{false, true}) {
			scene_clear(&scene)
			scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20}
			m := MATERIAL_DEFAULT
			m.color, m.flags = shown, {.Basic}
			if custom {
				m.shader = id
				m.params = scene_pack_params(&scene, &shaders, id, {"shown", {shown.r, shown.g, shown.b}})
			}
			append(&scene.draws, Draw{plane(&g, 4, 4), compose(), m})
			px := software_render(&s, &scene, &g, &shaders, W, W)
			copy(pixels[k][:], px[(W / 2 * W + W / 2) * 4:][:4])
		}
		close := true
		for c in 0 ..< 4 {
			close &&= abs(int(pixels[0][c]) - int(pixels[1][c])) <= 1
		}
		testing.expectf(t, close, "%v: basic %v, shader %v", shown, pixels[0], pixels[1])
	}
}

// A custom shader finishing with fogged draws what the standard basic material
// does with the same linear colour under every tone mapping and fog.
@(test)
test_shader_tone_fog :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	shaders: Shaders
	defer shaders_destroy(&shaders)
	scene: Scene
	defer scene_destroy(&scene)
	id, errors := shader(&shaders, {
		params  = "vec3 color;\n",
		surface = `vec4 surface(Surface_In s, Params p) { return vec4(fogged(p.color, s.world_pos), 1.0); }`,
	})
	testing.expectf(t, len(errors) == 0, "compiles: %v", errors)
	plain, plain_errors := shader(&shaders, {surface = "vec4 surface(Surface_In s, Params p) { return vec4(1.0); }"})
	testing.expectf(t, len(plain_errors) == 0, "compiles: %v", plain_errors)
	plain_sh := shader_get(&shaders, plain)
	testing.expect(t, plain_sh != nil && !plain_sh.reads_shadow && len(plain_sh.textures) == 0 && plain_sh.params_size == 0)
	W :: 8
	s: Software
	defer software_destroy(&s)
	C :: Vec3{0.9, 0.5, 0.2}
	fogs := []Fog{{}, {kind = .Linear, color = {0.2, 0.4, 0.8}, near = 2, far = 12}, {kind = .Exp2, color = {0.8, 0.3, 0.1}, density = 0.12}}
	for mode in Tone_Mapping {
		for fog in fogs {
			pixels: [2][4]u8
			for custom, k in ([]bool{false, true}) {
				scene_clear(&scene)
				scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20}
				scene.tone_mapping, scene.tone_mapping_exposure = mode, 3
				scene.fog = fog
				m := MATERIAL_DEFAULT
				m.color, m.flags = C, {.Basic}
				if custom {
					m.shader = id
					lc := linear(C)
					m.params = scene_pack_params(&scene, &shaders, id, {"color", lc[:]})
				}
				append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, 0}), m})
				px := software_render(&s, &scene, &g, &shaders, W, W)
				i := (W / 2 * W + W / 2) * 4
				pixels[k] = {px[i], px[i + 1], px[i + 2], px[i + 3]}
			}
			for c in 0 ..< 4 {
				testing.expectf(t, abs(int(pixels[0][c]) - int(pixels[1][c])) <= 1, "%v, fog %v: standard %v, shader %v", mode, fog.kind, pixels[0], pixels[1])
			}
		}
	}
}

// Labels as particles: an anchor (`Particle.offset`) puts the quad's
// bottom edge on its point (a wide one too), and `depth_offset` brings one inside a wall in
// front of it, covering the same pixels.
@(test)
test_particle_anchor_depth_offset :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 32
	s: Software
	defer software_destroy(&s)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	frame :: proc(scene: ^Scene, offset: Vec2, depth_offset: f32, z: f32, g: ^Geometries, wall: bool, size := Vec2{8, 8}) {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20}
		if wall {
			blue := MATERIAL_DEFAULT
			blue.flags, blue.color = {.Basic}, {0, 0, 1}
			append(&scene.draws, Draw{plane(g, 10, 10), compose({0, 0, 0}), blue})
		}
		m := MATERIAL_DEFAULT
		m.color, m.flags, m.depth_offset = {1, 0, 0}, {.No_Size_Attenuation}, depth_offset
		one := [1]Particle{{position = {0, 0, z}, size = size, color = {1, 1, 1, 1}, offset = offset}}
		append(&scene.draws, Draw{scene_particles(scene, one[:]), compose({0, 0, 0}), m})
	}
	red :: proc(px: []u8) -> (n: int) {
		for i := 0; i < len(px); i += 4 {
			n += 1 if px[i] > 250 && px[i + 2] < 4 else 0
		}
		return
	}
	// Centred: rows 12 to 19; anchored at its bottom: rows 8 to 15.
	frame(&scene, {}, 0, 0, &g, false)
	px := software_render(&s, &scene, &g, nil, W, W)
	testing.expect(t, at(px, 16, 13).r > 250 && at(px, 16, 18).r > 250 && at(px, 16, 9).r == 0, "centred on its point")
	frame(&scene, {0, 0.5}, 0, 0, &g, false)
	px = software_render(&s, &scene, &g, nil, W, W)
	testing.expectf(t, at(px, 16, 9).r > 250 && at(px, 16, 14).r > 250 && at(px, 16, 17).r == 0, "its bottom edge on its point: %v %v", at(px, 16, 9), at(px, 16, 17))
	free_px := red(px)
	testing.expect_value(t, free_px, 64)
	// 12 by 4 pixels, anchored: columns 10 to 21, rows 12 to 15.
	frame(&scene, {0, 0.5}, 0, 0, &g, false, {12, 4})
	px = software_render(&s, &scene, &g, nil, W, W)
	testing.expect(t, red(px) == 48 && at(px, 10, 12).r > 250 && at(px, 21, 15).r > 250 && at(px, 9, 13).r == 0 && at(px, 16, 16).r == 0 && at(px, 16, 11).r == 0, "a wide quad, anchored")

	// A little inside the wall: hidden, and in front of it moved.
	frame(&scene, {0, 0.5}, 0, -0.05, &g, true)
	px = software_render(&s, &scene, &g, nil, W, W)
	testing.expect_value(t, red(px), 0)
	frame(&scene, {0, 0.5}, 0.2, -0.05, &g, true)
	px = software_render(&s, &scene, &g, nil, W, W)
	testing.expect_value(t, red(px), free_px)
}

// A premultiplied colour map with .Premultiplied_Color_Map draws as its
// straight one does (one colour, its alpha varying: where colours vary,
// filtering premultiplied texels is what differs).
@(test)
test_premultiplied_color_map :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	straight, premul: [4 * 4 * 4]u8
	for i in 0 ..< 16 {
		a := u8(40 + i * 13)
		c := [3]u8{230, 140, 60}
		for ch in 0 ..< 3 {
			straight[i * 4 + ch] = c[ch]
			premul[i * 4 + ch] = u8((u32(c[ch]) * u32(a) + 127) / 255)
		}
		straight[i * 4 + 3], premul[i * 4 + 3] = a, a
	}
	ids := [2]Texture_Id{texture_add(&textures, straight[:], 4, 4), texture_add(&textures, premul[:], 4, 4)}
	W :: 32
	frames: [2][]u8
	for id, k in ids {
		scene: Scene
		defer scene_destroy(&scene)
		scene_clear(&scene)
		scene.camera = {position = {0, 0, 2}, fov = 40, near = 0.1, far = 20}
		back := MATERIAL_DEFAULT
		back.flags, back.color = {.Basic}, {0.2, 0.6, 0.3}
		append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, -0.5}), back})
		m := MATERIAL_DEFAULT
		m.flags, m.color_map = {.Basic, .Transparent}, id
		if k == 1 {
			m.flags += {.Premultiplied_Color_Map}
		}
		append(&scene.draws, Draw{plane(&g, 1.2, 1.2), compose({0, 0, 0}), m})
		s: Software
		defer software_destroy(&s)
		px := software_render(&s, &scene, &g, nil, W, W, &textures)
		frames[k] = make([]u8, len(px), context.temp_allocator)
		copy(frames[k], px)
	}
	worst := 0
	for b, i in frames[0] {
		worst = max(worst, abs(int(b) - int(frames[1][i])))
	}
	// Rounding: 8-bit premultiplied texels lose up to half a level / alpha.
	testing.expectf(t, worst <= 3, "differs by %d", worst)
	testing.expect(t, frames[0][(16 * W + 16) * 4] > 100, "the map is drawn")
}

// The host's pixels bound to an external texture (software_set_external)
// draw as the same image uploaded, as bytes or as the same values in half
// floats; unbound, as no map.
@(test)
test_software_external :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	TW :: 8
	px: [TW * TW * 4]u8
	for y in 0 ..< TW {
		for x in 0 ..< TW {
			i := (y * TW + x) * 4
			px[i], px[i + 1], px[i + 2], px[i + 3] = u8(x * 32), u8(y * 32), u8(255 - (x ~ y) * 32), u8(255 - x * 20)
		}
	}
	images, externals: Textures
	defer textures_destroy(&images)
	defer textures_destroy(&externals)
	image_id := texture_add(&images, px[:], TW, TW)
	external_id := texture_add_external(&externals, TW, TW)
	W :: 48
	s: Software
	defer software_destroy(&s)
	frame :: proc(s: ^Software, g: ^Geometries, textures: ^Textures, id: Texture_Id) -> []u8 {
		scene: Scene
		defer scene_destroy(&scene)
		scene_clear(&scene)
		scene.camera = {position = {0, 0, 2}, fov = 40, near = 0.1, far = 20}
		m := MATERIAL_DEFAULT
		m.flags, m.color_map = {.Basic, .Transparent}, id
		append(&scene.draws, Draw{plane(g, 1.2, 1.2), compose({0, 0, 0}, {0, 0.3, 0}), m})
		out := software_render(s, &scene, g, nil, W, W, textures)
		frame := make([]u8, len(out), context.temp_allocator)
		copy(frame, out)
		return frame
	}
	plain := frame(&s, &g, nil, 0)
	image := frame(&s, &g, &images, image_id)
	unbound := frame(&s, &g, &externals, external_id)
	software_set_external(&s, external_id, px[:], TW, TW)
	bound := frame(&s, &g, &externals, external_id)
	halves: [TW * TW][4]f16
	for &h, i in halves {
		h = {f16(f32(px[i * 4]) / 255), f16(f32(px[i * 4 + 1]) / 255), f16(f32(px[i * 4 + 2]) / 255), f16(f32(px[i * 4 + 3]) / 255)}
	}
	software_set_external(&s, external_id, slice.to_bytes(halves[:]), TW, TW, halves = true)
	bound_halves := frame(&s, &g, &externals, external_id)
	software_set_external(&s, external_id, nil, 0, 0)
	unbound_again := frame(&s, &g, &externals, external_id)
	testing.expect(t, !slice.equal(image, plain), "the image draws")
	testing.expect(t, slice.equal(bound, image), "bound: as the image")
	worst := 0
	for b, i in bound_halves {
		worst = max(worst, abs(int(b) - int(image[i])))
	}
	testing.expectf(t, worst <= 1, "bound as halves: as the image (worst byte %d off)", worst)
	testing.expect(t, slice.equal(unbound, plain) && slice.equal(unbound_again, plain), "unbound: as no map")
}

// depth_image: distance along the camera's axis where drawn (a 1), the
// given far where not (a 0).
@(test)
test_depth_image :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 4}, fov = 40, near = 0.1, far = 50}
	scene.depth = true
	m := MATERIAL_DEFAULT
	m.flags = {.Basic}
	append(&scene.draws, Draw{plane(&g, 1, 1), compose({0, 0, 1.5}), m})
	W :: 32
	s: Software
	defer software_destroy(&s)
	software_render(&s, &scene, &g, nil, W, W)
	out := make([]f16, W * W * 4, context.temp_allocator)
	software_depth_image(&s, 99, out)
	c := (16 * W + 16) * 4
	testing.expectf(t, abs(f32(out[c]) - 2.5) < 2e-3 && out[c + 3] == 1, "the plane 2.5 away: %v", out[c:][:4])
	testing.expectf(t, out[0] == 99 && out[1] == 99 && out[3] == 0, "nothing: far, a 0: %v", out[:4])
}

// The sky (three.js's Sky): blue overhead, the sun's disc far brighter
// than the sky beside it, finite below the horizon; baked, its texels
// are the radiance towards their centres.
@(test)
test_sky :: proc(t: ^testing.T) {
	sky := SKY_DEFAULT
	sky.sun = {0, 0.3, -1}
	zenith := sky_radiance(sky, {0, 1, 0})
	testing.expectf(t, zenith.b > zenith.r * 1.5, "blue overhead: %v", zenith)
	sun := sky_radiance(sky, linalg.normalize(sky.sun))
	beside := sky_radiance(sky, linalg.normalize(Vec3{0.1, 0.3, -1}))
	testing.expectf(t, sun.r > beside.r * 20, "the disc %v, beside it %v", sun, beside)
	below := sky_radiance(sky, {0, -1, 0})
	testing.expectf(t, below.r > 0 && below.r < 1e4 && below.b > 0 && below.b < 1e4, "below the horizon, finite: %v", below)
	textures: Textures
	defer textures_destroy(&textures)
	W :: 64
	id := sky_texture(&textures, sky, W)
	tex, ok := texture_get(&textures, id)
	testing.expect(t, ok && tex.hdr && tex.width == W && tex.height == W / 2 && tex.levels == 7, "a 64 x 32 HDR texture with its mipmaps")
	for y in ([]int{0, 15, 31}) {
		for x in ([]int{0, 40}) {
			want := sky_radiance(sky, equirect_dir({(f32(x) + 0.5) / W, 1 - (f32(y) + 0.5) / (W / 2)}))
			got := textures.hdr_texels[tex.first_texel + u32(y * W + x)]
			for c in 0 ..< 3 {
				testing.expectf(t, abs(f32(got[c]) - want[c]) <= 2e-3 * want[c] + 1e-4, "texel %d, %d: %v, %v", x, y, got, want)
			}
		}
	}
	testing.expect_value(t, sky_texture(&textures, sky, 1), Texture_Id(0))
}

// Pixels the same within one 8-bit level a channel: a value on a half step
// rounds either way after the sRGB encoding's float round trip.
within_level :: proc(a, b: [4]u8) -> bool {
	for k in 0 ..< 4 {
		if abs(int(a[k]) - int(b[k])) > 1 {
			return false
		}
	}
	return true
}

// Scene.background_color: the frame's clear, premultiplied (transparent by
// default); an additive draw adds to it; a background texture covers it.
@(test)
test_background_color :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 8
	s: Software
	defer software_destroy(&s)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	frame :: proc(s: ^Software, scene: ^Scene, g: ^Geometries, textures: ^Textures, color: Vec4, glow: bool, bg: Texture_Id = 0) -> []u8 {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 5}, fov = 40, near = 0.1, far = 20}
		scene.background_color = color
		scene.background = bg
		if glow {
			m := MATERIAL_DEFAULT
			m.color, m.flags, m.opacity = {0.5, 0, 0}, {.Basic, .Additive}, 1
			append(&scene.draws, Draw{plane(g, 2, 2), compose(), m})
		}
		return software_render(s, scene, g, nil, W, W, textures = textures)
	}
	testing.expect_value(t, at(frame(&s, &scene, &g, &textures, {}, false), 0, 0), [4]u8{0, 0, 0, 0})
	testing.expect_value(t, at(frame(&s, &scene, &g, &textures, {0.2, 0.4, 0.6, 1}, false), 0, 0), [4]u8{51, 102, 153, 255})
	half := at(frame(&s, &scene, &g, &textures, {0.2, 0.4, 0.6, 0.5}, false), 0, 0)
	testing.expectf(t, within_level(half, {26, 51, 77, 128}), "half covered: %v", half)
	px := frame(&s, &scene, &g, &textures, {0, 0, 0, 1}, true)
	testing.expectf(t, within_level(at(px, W / 2, W / 2), {128, 0, 0, 255}) && at(px, 0, 0) == {0, 0, 0, 255}, "added onto an opaque black: %v, %v", at(px, W / 2, W / 2), at(px, 0, 0))
	sky := sky_texture(&textures, SKY_DEFAULT, 16)
	bg := at(frame(&s, &scene, &g, &textures, {1, 0, 0, 1}, false, sky), 0, 0)
	testing.expectf(t, bg.a == 255 && bg.b > bg.r, "the texture covers the colour: %v", bg)
}

// software_render into the caller's pixels: the same bytes as into its
// own, none of its own made, and a short buffer falls back to its own.
@(test)
test_software_render_out :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 1, 4}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 20}
	append(&scene.lights, Light{kind = .Directional, color = 1, intensity = 2, position = {1, 2, 3}})
	append(&scene.draws, Draw{sphere(&g, 1), compose(), MATERIAL_DEFAULT})
	W, H :: 40, 30
	mine: [W * H * 4]u8
	a: Software
	defer software_destroy(&a)
	px := software_render(&a, &scene, &g, nil, W, H, out = mine[:])
	testing.expect(t, raw_data(px) == raw_data(mine[:]) && len(a.own) == 0, "drawn into the caller's, none of its own")
	b: Software
	defer software_destroy(&b)
	own := software_render(&b, &scene, &g, nil, W, H)
	testing.expect(t, slice.equal(own, mine[:]), "the same bytes as into its own")
	short := software_render(&b, &scene, &g, nil, W, H, out = mine[:10])
	testing.expect(t, raw_data(short) == raw_data(b.own), "a short buffer: its own")
}

// Transmission: a clear thin quad (no lights: only what it lets through)
// before a red wall shows the wall's red at the wall's brightness, an
// absorbing one darker and toward the attenuation colour; over nothing it
// lets the empty frame through (alpha 0); a transmissive draw listed first
// is ordered after the opaque draws it sees.
@(test)
test_transmission :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	W :: 16
	s: Software
	defer software_destroy(&s)
	at :: proc(px: []u8, x, y: int) -> [4]u8 {
		i := (y * W + x) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	frame :: proc(s: ^Software, scene: ^Scene, g: ^Geometries, wall: bool, glass: Material) -> []u8 {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 5}, fov = 30, near = 0.1, far = 20}
		if wall {
			red := MATERIAL_DEFAULT
			red.color, red.flags = {0.8, 0.1, 0.1}, {.Basic}
			append(&scene.draws, Draw{plane(g, 8, 8), compose({0, 0, -1}), red})
		}
		append(&scene.draws, Draw{plane(g, 1.5, 1.5), compose({0, 0, 1}), glass})
		return software_render(s, scene, g, nil, W, W)
	}
	clear_glass := MATERIAL_DEFAULT
	clear_glass.roughness, clear_glass.transmission = 0.1, 1
	wall := at(frame(&s, &scene, &g, true, {}), 0, 0)
	through := at(frame(&s, &scene, &g, true, clear_glass), W / 2, W / 2)
	testing.expectf(t, abs(int(through.r) - int(wall.r)) <= 8 && through.g <= wall.g + 8 && through.a == 255, "through clear glass %v, the wall %v", through, wall)
	tinted := clear_glass
	tinted.thickness, tinted.attenuation_color, tinted.attenuation_distance = 1, {0.5, 0.5, 1}, 0.5
	dark := at(frame(&s, &scene, &g, true, tinted), W / 2, W / 2)
	testing.expectf(t, dark.r < through.r - 40, "absorbed: %v, clear %v", dark, through)
	empty := at(frame(&s, &scene, &g, false, clear_glass), W / 2, W / 2)
	testing.expectf(t, empty.a < 16, "over nothing: %v", empty)

	order: [dynamic]int
	defer delete(order)
	_ = frame(&s, &scene, &g, true, clear_glass)
	scene.draws.material[0], scene.draws.material[1] = scene.draws.material[1], scene.draws.material[0]
	view, proj := camera_matrices(scene.camera, W, W)
	exp: Expanded_Draws
	defer expanded_draws_destroy(&exp)
	snapshot := draw_order(expand_draws(&exp, &scene, &g, view, proj, W, W), &g, nil, view, proj, &order, &exp)
	testing.expectf(t, snapshot == 1 && len(order) == 2 && order[0] == 1 && order[1] == 0, "opaque first, then transmissive: %v at %d", order, snapshot)
}

// A rough mirror's reflection hardens where things touch it: a white pole
// standing on it reflects sharp at its foot and spreads toward its top's
// image, as far as each part is from the mirror.
@(test)
test_contact_hardening :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	s: Software
	defer software_destroy(&s)
	W :: 96
	scene_clear(&scene)
	scene.camera = {position = {0, 1, 4}, target = {0, 0.1, 0}, fov = 40, near = 0.1, far = 50}
	scene.reflector = {normal = {0, 1, 0}, scale = 1}
	floor := MATERIAL_DEFAULT
	floor.color, floor.metalness, floor.roughness = {1, 1, 1}, 1, 0.35
	floor.flags += {.Reflector}
	append(&scene.draws, Draw{plane(&g, 30, 30), compose({}, {-math.PI / 2, 0, 0}), floor})
	pole := MATERIAL_DEFAULT
	pole.color, pole.flags = {1, 1, 1}, {.Basic}
	append(&scene.draws, Draw{box(&g, 0.12, 1.6, 0.12), compose({0, 0.8, 0}), pole})
	px := software_render(&s, &scene, &g, nil, W, W)
	// The row of the image of the pole at `h` above the mirror: the columns
	// at least half as bright as its brightest.
	spread :: proc(scene: ^Scene, px: []u8, h: f32) -> int {
		xy, _, _ := camera_project(scene.camera, W, W, {0, -h, 0})
		y := int(xy.y)
		peak: u8
		for x in 0 ..< W {
			peak = max(peak, px[(y * W + x) * 4])
		}
		n := 0
		for x in 0 ..< W {
			if int(px[(y * W + x) * 4]) * 2 >= int(peak) && peak > 20 {
				n += 1
			}
		}
		return n
	}
	foot, top := spread(&scene, px, 0.05), spread(&scene, px, 1.4)
	pole_px, _, _ := camera_project(scene.camera, W, W, {0.06, 0, 0})
	centre, _, _ := camera_project(scene.camera, W, W, {})
	width := int(math.ceil(2 * (pole_px.x - centre.x)))
	testing.expectf(t, foot > 0 && foot <= width + 2, "sharp at its foot: %v columns (the pole %v)", foot, width)
	testing.expectf(t, top >= 3 * foot, "spread toward its top: %v columns, %v at its foot", top, foot)
}

// A mirror floor (Scene.reflector) shows a box above it where its image
// is, and not a box below the floor (behind the plane, clipped); without
// the reflector the floor shows nothing there.
@(test)
test_reflector :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	s: Software
	defer software_destroy(&s)
	W, H :: 48, 36
	frame :: proc(s: ^Software, scene: ^Scene, g: ^Geometries, reflector: Reflector) -> []u8 {
		scene_clear(scene)
		scene.camera = {position = {0, 1.5, 4}, target = {0, 0, 0}, fov = 50, near = 0.1, far = 50}
		scene.reflector = reflector
		mirror := MATERIAL_DEFAULT
		mirror.color, mirror.metalness, mirror.roughness = {1, 1, 1}, 1, 0
		mirror.flags += {.Reflector}
		append(&scene.draws, Draw{plane(g, 30, 30), compose({}, {-math.PI / 2, 0, 0}), mirror})
		red := MATERIAL_DEFAULT
		red.color, red.flags = {1, 0, 0}, {.Basic}
		append(&scene.draws, Draw{box(g, 0.6, 0.6, 0.6), compose({0, 0.5, 0}), red})
		green := MATERIAL_DEFAULT
		green.color, green.flags = {0, 1, 0}, {.Basic}
		append(&scene.draws, Draw{box(g, 0.6, 0.6, 0.6), compose({0, -0.8, -1.5}), green})
		return software_render(s, scene, g, nil, W, H)
	}
	at :: proc(scene: ^Scene, px: []u8, p: Vec3) -> [4]u8 {
		xy, _, _ := camera_project(scene.camera, W, H, p)
		i := (int(xy.y) * W + int(xy.x)) * 4
		return {px[i], px[i + 1], px[i + 2], px[i + 3]}
	}
	floor := Reflector{normal = {0, 1, 0}, scale = 1}
	px := frame(&s, &scene, &g, floor)
	image := at(&scene, px, {0, -0.5, 0})
	testing.expectf(t, image.r > 150 && image.g < 40, "the box's image in the mirror: %v", image)
	below := at(&scene, px, {0, 0.8, -1.5})
	testing.expectf(t, below.g < 40, "a box below the mirror, clipped: %v", below)
	px = frame(&s, &scene, &g, {})
	none := at(&scene, px, {0, -0.5, 0})
	testing.expectf(t, none.r < 40, "no reflector: %v", none)
	// Behind the plane the camera sees no reflection.
	view, proj := camera_matrices(scene.camera, W, H)
	materials: [dynamic]Shading_Material
	defer delete(materials)
	shading_materials(scene_materials(&scene), &materials)
	scene.reflector = floor
	exp: Expanded_Draws
	defer expanded_draws_destroy(&exp)
	active := expand_draws(&exp, &scene, &g, view, proj, W, H)
	_, ok := mirror_view(active, materials[:], &g, view, proj, W, H, &exp)
	testing.expect(t, ok, "in front of the mirror")
	scene.reflector.point = {0, 3, 0}
	_, ok = mirror_view(active, materials[:], &g, view, proj, W, H, &exp)
	testing.expect(t, !ok, "behind it")
}

// Motion blur against the shutter rendered exactly (32 frames along it,
// averaged in light): a box moving across a striped wall, the camera panning
// over it, and both, each far closer to the exact frame than the sharp
// middle is; an instance at the opening blurs as a draw does; with
// nothing's state at the opening, or the shutter shut, the frame is drawn
// as without.
@(test)
test_motion_blur :: proc(t: ^testing.T) {
	W :: 160
	H :: 100
	SUB :: 32
	g: Geometries
	defer geometries_destroy(&g)
	sw: Software
	defer software_destroy(&sw)
	scene: Scene
	defer scene_destroy(&scene)
	cube := box(&g, 1, 1, 1)
	wall := plane(&g, 12, 8)
	build :: proc(scene: ^Scene, cube, wall: Geometry_Id, at, eye: Vec3) {
		scene_clear(scene)
		scene.camera = {position = eye, target = eye + {0, -0.5, -5}, fov = 45, near = 0.1, far = 100, max_blur = 0.3}
		append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 2.5, position = {2, 3, 4}}, Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.4})
		red, blue, dark := MATERIAL_DEFAULT, MATERIAL_DEFAULT, MATERIAL_DEFAULT
		red.color, blue.color, dark.color = {0.9, 0.25, 0.2}, {0.6, 0.7, 0.9}, {0.1, 0.15, 0.3}
		append(&scene.draws, Draw{wall, compose({0, 0, -2}), blue}, Draw{cube, compose(at, {0.3, 0.5, 0}), red})
		for i in 0 ..< 9 {
			append(&scene.draws, Draw{cube, compose({f32(i) - 4, 0, -1.9}, {}, {0.12, 6, 0.05}), dark})
		}
	}
	light :: proc(px: []u8, out: [][4]f32) {
		for i in 0 ..< len(out) {
			out[i] = {srgb_to_linear(f32(px[i * 4]) / 255), srgb_to_linear(f32(px[i * 4 + 1]) / 255), srgb_to_linear(f32(px[i * 4 + 2]) / 255), 1}
		}
	}
	psnr :: proc(a, b: [][4]f32) -> f64 {
		se: f64
		for i in 0 ..< len(a) {
			d := a[i].rgb - b[i].rgb
			se += f64(d.r * d.r + d.g * d.g + d.b * d.b)
		}
		return 10 * math.log10(f64(len(a) * 3) / max(se, 1e-12))
	}
	exact, frame, sharp := make([][4]f32, W * H), make([][4]f32, W * H), make([][4]f32, W * H)
	defer delete(exact)
	defer delete(frame)
	defer delete(sharp)
	Case :: struct {
		name:     string,
		at, eye:  [2]Vec3, // at the opening, at the middle
		min_gain: f64,
	}
	for c in ([]Case{{"box", {{-0.8, 0, 0}, {}}, {{0, 0.5, 5}, {0, 0.5, 5}}, 9}, {"pan", {{}, {}}, {{-0.6, 0.5, 5}, {0, 0.5, 5}}, 14}, {"both", {{0.5, -0.3, 0}, {}}, {{-0.4, 0.5, 5}, {0, 0.5, 5}}, 9}}) {
		slice.zero(exact)
		for k in 0 ..< SUB {
			s := 2 * (f32(k) + 0.5) / SUB - 1
			build(&scene, cube, wall, c.at[1] + s * (c.at[1] - c.at[0]), c.eye[1] + s * (c.eye[1] - c.eye[0]))
			light(software_render(&sw, &scene, &g, nil, W, H), frame)
			for i in 0 ..< W * H {
				exact[i] += frame[i] / SUB
			}
		}
		build(&scene, cube, wall, c.at[1], c.eye[1])
		light(software_render(&sw, &scene, &g, nil, W, H), sharp)
		scene.camera.shutter = 1.0 / 60
		if c.eye[0] != c.eye[1] {
			scene.camera.opened = Camera_Pose{position = c.eye[0], target = c.eye[0] + {0, -0.5, -5}, fov = 45}
		}
		if c.at[0] != c.at[1] {
			scene_set_draw_opened(&scene, 1, compose(c.at[0], {0.3, 0.5, 0}))
		}
		light(software_render(&sw, &scene, &g, nil, W, H), frame)
		blurred, still := psnr(frame, exact), psnr(sharp, exact)
		testing.expectf(t, blurred > still + c.min_gain, "%s: blurred %.1f dB from the exact frame, the sharp middle %.1f", c.name, blurred, still)
	}

	// An instance at the opening moves its instance: the box as one,
	// blurred as the box drawn on its own.
	build(&scene, cube, wall, {}, {0, 0.5, 5})
	scene.camera.shutter = 1.0 / 60
	scene_set_draw_opened(&scene, 1, compose({-0.8, 0, 0}, {0.3, 0.5, 0}))
	light(software_render(&sw, &scene, &g, nil, W, H), sharp)
	build(&scene, cube, wall, {}, {0, 0.5, 5})
	scene.camera.shutter = 1.0 / 60
	scene.draws[1].model = 1
	scene_set_draw_instances(&scene, 1, scene_instances(&scene, {{transform = compose({}, {0.3, 0.5, 0})}}))
	scene_set_draw_opened_instances(&scene, 1, scene_instances(&scene, {{transform = compose({-0.8, 0, 0}, {0.3, 0.5, 0})}}))
	light(software_render(&sw, &scene, &g, nil, W, H), frame)
	testing.expectf(t, psnr(frame, sharp) > 60, "instanced %.1f dB from drawn on its own", psnr(frame, sharp))

	// No state at the opening, or the shutter shut: the frame as drawn.
	build(&scene, cube, wall, {}, {0, 0.5, 5})
	light(software_render(&sw, &scene, &g, nil, W, H), sharp)
	scene.camera.shutter = 1.0 / 60
	light(software_render(&sw, &scene, &g, nil, W, H), frame)
	testing.expect(t, slice.equal(frame, sharp))
	scene.camera.shutter = 0
	scene_set_draw_opened(&scene, 1, compose({-0.8, 0, 0}))
	light(software_render(&sw, &scene, &g, nil, W, H), frame)
	testing.expect(t, slice.equal(frame, sharp))
}

// A custom material moving itself (its `position` hook shifts it by a parameter)
// blurs along that motion given only `scene_set_draw_opened_params` at the
// shutter's opening (its `position` hook run twice), close to the shutter rendered exactly.
@(test)
test_motion_blur_shader :: proc(t: ^testing.T) {
	W :: 160
	H :: 100
	SUB :: 32
	g: Geometries
	defer geometries_destroy(&g)
	sw: Software
	defer software_destroy(&sw)
	scene: Scene
	defer scene_destroy(&scene)
	shaders: Shaders
	defer shaders_destroy(&shaders)
	id, errors := shader(&shaders, {
		params   = "float shift;\n",
		position = `Vertex_Out position(Vertex_In v, Params p) {
	Vertex_Out o = vertex_out(v);
	o.position = v.position + vec3(p.shift, 0.0, 0.0);
	return o;
}`,
		surface  = `vec4 surface(Surface_In s, Params p) {
	return vec4(0.9, 0.3, 0.2, 1.0);
}`,
	})
	testing.expectf(t, len(errors) == 0, "%v", errors)
	cube, wall := box(&g, 1, 1, 1), plane(&g, 12, 8)
	build :: proc(scene: ^Scene, shaders: ^Shaders, cube, wall: Geometry_Id, id: Shader_Id, shift: f32) {
		scene_clear(scene)
		scene.camera = {position = {0, 0.5, 5}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 100, max_blur = 0.3}
		append(&scene.lights, Light{kind = .Ambient, color = {1, 1, 1}, intensity = 1})
		blue, own := MATERIAL_DEFAULT, MATERIAL_DEFAULT
		blue.color = {0.6, 0.7, 0.9}
		own.shader = id
		own.params = scene_pack_params(scene, shaders, id, {"shift", {shift}})
		append(&scene.draws, Draw{wall, compose({0, 0, -2}), blue}, Draw{cube, compose({}, {0.3, 0.5, 0}), own})
	}
	light :: proc(px: []u8, out: [][4]f32) {
		for i in 0 ..< len(out) {
			out[i] = {srgb_to_linear(f32(px[i * 4]) / 255), srgb_to_linear(f32(px[i * 4 + 1]) / 255), srgb_to_linear(f32(px[i * 4 + 2]) / 255), 1}
		}
	}
	psnr :: proc(a, b: [][4]f32) -> f64 {
		se: f64
		for i in 0 ..< len(a) {
			d := a[i].rgb - b[i].rgb
			se += f64(d.r * d.r + d.g * d.g + d.b * d.b)
		}
		return 10 * math.log10(f64(len(a) * 3) / max(se, 1e-12))
	}
	exact, frame, sharp := make([][4]f32, W * H), make([][4]f32, W * H), make([][4]f32, W * H)
	defer delete(exact)
	defer delete(frame)
	defer delete(sharp)
	for k in 0 ..< SUB {
		s := 2 * (f32(k) + 0.5) / SUB - 1
		build(&scene, &shaders, cube, wall, id, -s * 0.8)
		light(software_render(&sw, &scene, &g, &shaders, W, H), frame)
		for i in 0 ..< W * H {
			exact[i] += frame[i] / SUB
		}
	}
	build(&scene, &shaders, cube, wall, id, 0)
	light(software_render(&sw, &scene, &g, &shaders, W, H), sharp)
	scene.camera.shutter = 1.0 / 60
	scene_set_draw_opened_params(&scene, 1, scene_pack_params(&scene, &shaders, id, {"shift", {0.8}}))
	light(software_render(&sw, &scene, &g, &shaders, W, H), frame)
	blurred, still := psnr(frame, exact), psnr(sharp, exact)
	testing.expectf(t, blurred > still + 9, "blurred %.1f dB from the exact frame, the sharp middle %.1f", blurred, still)
}

// Depth of field gathered: none without an f-stop (the frame as drawn);
// with one, a quad at the focus as sharp as without, far stripes behind it
// blurred (their neighbouring pixels nearly alike).
@(test)
test_depth_of_field :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	scene: Scene
	defer scene_destroy(&scene)
	s: Software
	defer software_destroy(&s)
	W, H :: 128, 96
	stripes: [64 * 4]u8
	for x in 0 ..< 64 {
		v: u8 = 255 if x % 2 == 0 else 0
		stripes[x * 4], stripes[x * 4 + 1], stripes[x * 4 + 2], stripes[x * 4 + 3] = v, v, v, 255
	}
	far := MATERIAL_DEFAULT
	far.color_map, far.flags = texture_add(&textures, stripes[:], 64, 1), {.Basic}
	near := MATERIAL_DEFAULT
	near.color, near.flags = {1, 0, 0}, {.Basic}
	frame :: proc(s: ^Software, scene: ^Scene, g: ^Geometries, textures: ^Textures, far, near: Material, f_stop: f32) -> []u8 {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 0}, target = {0, 0, -1}, fov = 50, near = 0.1, far = 100, f_stop = f_stop, focus = 2}
		append(&scene.draws, Draw{plane(g, 40, 40), compose({0, 0, -20}), far})
		append(&scene.draws, Draw{plane(g, 0.6, 0.6), compose({0, 0, -2}), near})
		return slice.clone(software_render(s, scene, g, nil, W, H, textures), context.temp_allocator)
	}
	contrast :: proc(px: []u8, y: int) -> (sum: int) {
		for x in 0 ..< W - 1 {
			sum += abs(int(px[(y * W + x) * 4]) - int(px[(y * W + x + 1) * 4]))
		}
		return
	}
	sharp := frame(&s, &scene, &g, &textures, far, near, 0)
	// Stripes 3 pixels wide blurred by about 5 at infinity: the f-stop that
	// does it (the thin lens: 0.5 (f / N) f / (focus - f) / film * H).
	focal, _ := lens_of(scene.camera)
	f_stop := 0.5 * focal * focal / (2000 - focal) / FILM_HEIGHT * H / 5.5
	f, ok := focus_of(Camera{fov = 50, f_stop = f_stop, focus = 2}, H)
	testing.expectf(t, ok && abs(f.blur - 5.5) < 1e-3, "blur at infinity %v", f.blur)
	blurred := frame(&s, &scene, &g, &textures, far, near, f_stop)
	centre := (H / 2 * W + W / 2) * 4
	testing.expectf(t, slice.equal(blurred[centre:][:4], sharp[centre:][:4]), "at the focus: %v, sharp %v", blurred[centre:][:4], sharp[centre:][:4])
	testing.expectf(t, contrast(blurred, 4) * 4 < contrast(sharp, 4), "the far stripes blurred: %d, sharp %d", contrast(blurred, 4), contrast(sharp, 4))
}

// A view from a point of the aperture (`Camera.lens`): a point at the focus
// distance falls where it does through the centre, a nearer one moves
// against the lens's shift and a farther one with it; no gather then.
@(test)
test_lens_view :: proc(t: ^testing.T) {
	W, H :: 200, 100
	c := Camera{position = {0, 1, 5}, target = {0, 1, 0}, fov = 40, near = 0.1, far = 100, f_stop = 0.5, focus = 4}
	from := c
	from.lens = Vec2{1, 0}
	at :: proc(c: Camera, p: Vec3) -> Vec2 {
		px, _, _ := camera_project(c, W, H, p)
		return px
	}
	focused := Vec3{0.3, 1.2, 1} // 4 from the camera along its axis
	testing.expectf(t, linalg.length(at(from, focused) - at(c, focused)) < 1e-3, "in focus: %v, %v", at(from, focused), at(c, focused))
	nearer, farther := Vec3{0.3, 1.2, 3}, Vec3{0.3, 1.2, -5}
	testing.expectf(t, at(from, nearer).x < at(c, nearer).x - 0.5, "nearer: %v, %v", at(from, nearer), at(c, nearer))
	testing.expectf(t, at(from, farther).x > at(c, farther).x + 0.5, "farther: %v, %v", at(from, farther), at(c, farther))
	_, gathered := focus_of(from, H)
	testing.expect(t, !gathered, "a lens view is not gathered")
}

// A scene expanded (here for its points) keeps its settings: the
// reflector was left behind once.
@(test)
test_expanded_settings :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	exp: Expanded_Draws
	defer expanded_draws_destroy(&exp)
	scene_clear(&scene)
	scene.reflector = {point = {0, 1, 0}, normal = {0, 1, 0}, scale = 0.7}
	dots := MATERIAL_DEFAULT
	dots.mode = .Points
	append(&scene.draws, Draw{points(&g, {{0, 0, 0}, {1, 0, 0}}), compose(), dots})
	view, proj := camera_matrices(scene.camera, 32, 32)
	active := expand_draws(&exp, &scene, &g, view, proj, 32, 32)
	testing.expect(t, active != &scene, "expanded")
	testing.expect_value(t, active.reflector, scene.reflector)
}

// The geometries three.js makes as LatheGeometry, RingGeometry,
// CircleGeometry, RoundedBoxGeometry and a part of a SphereGeometry: their
// counts and a vertex each, as three.js r186 gives them.
@(test)
test_three_geometries :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	Want :: struct {
		vertices, indices, at: int,
		position, normal:      Vec3,
		uv:                    Vec2,
	}
	check :: proc(t: ^testing.T, g: ^Geometries, name: string, id: Geometry_Id, want: Want, unindexed := false) {
		verts, idx, ok := geometry_mesh(g, id)
		testing.expectf(t, ok, "%s: made", name)
		if !ok {
			return
		}
		if unindexed {
			testing.expectf(t, len(idx) == want.vertices, "%s: %d corners, three.js %d", name, len(idx), want.vertices)
		} else {
			testing.expectf(t, len(verts) == want.vertices && len(idx) == want.indices, "%s: %d vertices %d indices, three.js %d %d", name, len(verts), len(idx), want.vertices, want.indices)
		}
		v := verts[idx[want.at]] if unindexed else verts[want.at]
		close :: proc(a, b: $T) -> bool {
			for c in 0 ..< len(T) {
				if abs(a[c] - b[c]) > 1e-5 {
					return false
				}
			}
			return true
		}
		testing.expectf(t, close(v.position, want.position) && close(v.normal, want.normal) && close(v.uv, want.uv), "%s: vertex %d %v, three.js %v", name, want.at, v, want)
	}
	check(t, &g, "sphere part", sphere(&g, 1.2, 10, 6, 0.3, 4.0, 0.4, 1.9), {77, 360, 25, {-0.072917, 0.61435, 1.02823}, {-0.060764, 0.511958, 0.856858}, {0.3, 0.666667}})
	check(t, &g, "sphere cap", sphere(&g, 1, 16, 8, 0, 2 * math.PI, 0, 0.9), {153, 720, 51, {-0.331129, 0.943585, 0}, {-0.331129, 0.943585, 0}, {0, 0.625}})
	check(t, &g, "circle sector", circle(&g, 0.7, 9, 0.5, 2.5), {11, 27, 3, {0.344921, 0.609122, 0}, {0, 0, 1}, {0.746372, 0.935087}})
	check(t, &g, "ring sector", ring(&g, 0.2, 0.9, 7, 2, 1.0, 3.0), {24, 84, 8, {0.297166, 0.462809, 0}, {0, 0, 1}, {0.665092, 0.757116}})
	check(t, &g, "lathe", lathe(&g, {{0.1, -0.8}, {0.4, -0.5}, {0.6, -0.2}, {0.5, 0.1}, {0.3, 0.4}, {0.45, 0.7}}, 9, 0.2, 5.0), {60, 270, 20, {0.573929, -0.2, -0.174943}, {0.943534, -0.164399, -0.287605}, {0.333333, 0.4}})
	check(t, &g, "rounded box", rounded_box(&g, 2, 1, 1.5, 3, 0.2), {1764, 0, 588, {-0.91547, 0.41547, -0.66547}, {-0.57735, 0.57735, -0.57735}, {0, 1}}, unindexed = true)
	testing.expect(t, lathe(&g, {{1, 0}}) == 0, "a lathe needs two points")
	testing.expect(t, rounded_box(&g, 2, 1, 1.5, 3, 0.2) == rounded_box(&g, 2, 1, 1.5, 3, 0.2), "kept by its key")
}

// The bit conversions of half floats: every half reads as Odin's cast
// reads it; floats across every exponent (subnormal results, ties,
// overflow) round to the nearest half, ties to the even one (IEEE's; Odin's
// cast rounds ties up), and every half makes itself again.
@(test)
test_half_conversions :: proc(t: ^testing.T) {
	bad := 0
	for h in 0 ..< 1 << 16 {
		v := transmute(f16)u16(h)
		want, got := f32(v), from_half(v)
		if transmute(u32)want != transmute(u32)got && !(want != want && got != got) {
			bad += 1
		}
		if got == got && transmute(u16)to_half(got) != u16(h) {
			bad += 1
		}
	}
	testing.expectf(t, bad == 0, "%d halves read or made wrong", bad)
	bad = 0
	for i := u64(0); i < 1 << 31; i += 127 {
		f := transmute(f32)u32(i)
		if f != f {
			continue
		}
		if f >= 65520 {
			testing.expect(t, transmute(u16)to_half(f) == 0x7c00, "past the largest half, infinity")
			continue
		}
		h := transmute(u16)to_half(f)
		d := abs(f64(from_half(transmute(f16)h)) - f64(f))
		for n in ([2]u16{h - 1, h + 1}) {
			if h == 0 && n == 0xffff || n >= 0x7c00 {
				continue
			}
			dn := abs(f64(from_half(transmute(f16)n)) - f64(f))
			if dn < d || dn == d && h & 1 != 0 {
				bad += 1
			}
		}
	}
	testing.expectf(t, bad == 0, "%d floats rounded wrong", bad)
}

// that is off are not read.
@(test)
test_layer_map_slots :: proc(t: ^testing.T) {
	textures: Textures
	defer textures_destroy(&textures)
	px := [4]u8{255, 255, 255, 255}
	a := texture_add(&textures, px[:], 1, 1)
	b := texture_add(&textures, px[:], 1, 1)
	c := texture_add(&textures, px[:], 1, 1)
	m := MATERIAL_DEFAULT
	m.clearcoat, m.clearcoat_map, m.clearcoat_roughness_map, m.clearcoat_normal_map = 1, a, a, b
	m.sheen_color, m.sheen_color_map = {1, 1, 1}, c
	m.transmission_map = a // transmission off: not read
	out: [dynamic]Shading_Material
	defer delete(out)
	shading_materials([]Material{m}, &out, &textures)
	sm := out[0]
	testing.expect(t, sm.layer_textures == {a, b}, "the first two distinct textures")
	testing.expect(t, sm.layer_maps[.Clearcoat] == a && sm.layer_maps[.Clearcoat_Roughness] == a && sm.layer_maps[.Clearcoat_Normal] == b, "coat maps kept")
	testing.expect(t, sm.layer_maps[.Sheen_Color] == 0 && sm.layer_maps[.Transmission] == 0, "a third texture and an off layer's map dropped")
	testing.expect_value(t, sm.layer_slots, u32(1 | 1 << 4 | 2 << 8))
	testing.expect(t, .Layer_Maps in sm.flags && .Clearcoat_Normal_Map in sm.flags, "flags")
}

// An ior alone (no clear coat, sheen or transmission) still sets a
// dielectric's reflectance: a higher one reflects more at normal incidence.
@(test)
test_ior_without_layers :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	s: Software
	defer software_destroy(&s)
	W :: 16
	centre :: proc(s: ^Software, scene: ^Scene, g: ^Geometries, ior: f32) -> u8 {
		scene_clear(scene)
		scene.camera = {position = {0, 0, 5}, fov = 30, near = 0.1, far = 20}
		append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 3, position = {0, 0, 5}})
		m := MATERIAL_DEFAULT
		m.color, m.roughness, m.ior = {0.05, 0.05, 0.05}, 0.2, ior
		append(&scene.draws, Draw{plane(g, 2, 2), compose(), m})
		px := software_render(s, scene, g, nil, W, W)
		return px[(W / 2 * W + W / 2) * 4]
	}
	low, high := centre(&s, &scene, &g, 1.5), centre(&s, &scene, &g, 2.4)
	testing.expectf(t, high > low + 10, "ior 2.4 %d, 1.5 %d", high, low)
}

// equirect_uv's fast arcs agree with atan2 and asin all round, the diagonals
// too (a jump there breaks a panorama in two): under a quarter of a texel of
// a 4K map.
@(test)
test_equirect_uv_accurate :: proc(t: ^testing.T) {
	worst: f32
	for i in 0 ..< 7200 {
		a := f32(i) / 7200 * 2 * math.PI
		for k in 0 ..< 9 {
			y := f32(k - 4) / 4.5
			r := math.sqrt(1 - y * y)
			d := Vec3{r * math.cos(a), y, r * math.sin(a)}
			uv := equirect_uv(d)
			du := abs(uv.x - (math.atan2(d.z, d.x) * (0.5 / math.PI) + 0.5))
			worst = max(worst, min(du, 1 - du), abs(uv.y - (math.asin(d.y) * (1.0 / math.PI) + 0.5)))
		}
	}
	testing.expectf(t, worst < 0.25 / 4096, "%f of the map off", worst)
}

// A sky at its documented limit (g = 1, the sun's direction dividing by 0),
// and one with nothing to scatter, stays numbers: a NaN in the bake spreads
// across the prefiltered environment.
@(test)
test_sky_limits :: proc(t: ^testing.T) {
	sun := Vec3{0, 0.1, 0.995}
	skies := []Sky{{sun = sun, up = {0, 1, 0}, turbidity = 10, rayleigh = 0.5, mie_coefficient = 0.005, mie_directional_g = 1}, {sun = sun, up = {0, 1, 0}}}
	for sky in skies {
		for dir in ([]Vec3{{0, 1, 0}, sun, {1, 0, 0}, {0, 0.1, -0.995}}) {
			c := sky_radiance(sky, dir)
			testing.expectf(t, c == c, "%v towards %v", c, dir)
		}
	}
}

// A tile keeps the first velocity at the cap, as the GPU's fs_motion_rows:
// two past it are level, however long before the cut.
@(test)
test_motion_tile_at_the_cap :: proc(t: ^testing.T) {
	W, H :: 10, 10
	color, out: [W * H][4]f32
	velocity: [W * H][2]f32
	nearness: [W * H]f32
	velocity[0], velocity[1] = {100, 0}, {0, 11}
	tables: Motion_Tables
	defer motion_tables_destroy(&tables)
	motion_blur(&tables, color[:], velocity[:], nearness[:], W, H, {max_blur = 10, depth_scale = 1}, out[:])
	testing.expect_value(t, tables.tiles[0].xy, [2]f32{10, 0})
}

// A Basic material ignores shadows, textured or not: the same pixels with
// .Receive_Shadow under a shadow-casting light as without.
@(test)
test_basic_ignores_shadows :: proc(t: ^testing.T) {
	render :: proc(flags: Material_Flags) -> []u8 {
		g: Geometries
		defer geometries_destroy(&g)
		textures: Textures
		defer textures_destroy(&textures)
		scene: Scene
		defer scene_destroy(&scene)
		scene_clear(&scene)
		scene.camera = {position = {0, 0, 4}, target = {}, fov = 45, near = 0.1, far = 50}
		append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 2, position = {1, 2, 3}, cast_shadow = true, shadow = {map_size = 64}})
		px := [16]u8{255, 64, 64, 255, 64, 255, 64, 255, 64, 64, 255, 255, 255, 255, 64, 255}
		m := MATERIAL_DEFAULT
		m.color_map = texture_add(&textures, px[:], 2, 2)
		m.flags = flags
		append(&scene.draws, Draw{box(&g, 1, 1, 1), compose({}, {0.3, 0.5, 0}), m})
		sw: Software
		defer software_destroy(&sw)
		return slice.clone(software_render(&sw, &scene, &g, nil, 64, 64, &textures), context.temp_allocator)
	}
	testing.expect(t, slice.equal(render({.Basic}), render({.Basic, .Receive_Shadow, .Cast_Shadow})))
}

// A two-sided surface lights the side the eye sees, told by the triangle: a
// smooth normal leaning past a silhouette stays as it is, a flat normal
// already faces the eye, and a mirrored model's triangles wind backwards.
@(test)
test_two_sided :: proc(t: ^testing.T) {
	SIZE :: 96
	Shape :: enum {
		Plane,
		Sphere,
	}
	render :: proc(shape: Shape, side: Side, flags: Material_Flags, rotation: Vec3 = {}, scale: Vec3 = {1, 1, 1}) -> []u8 {
		g: Geometries
		defer geometries_destroy(&g)
		textures: Textures
		defer textures_destroy(&textures)
		scene: Scene
		defer scene_destroy(&scene)
		scene_clear(&scene)
		scene.camera = {position = {0, 0, 4}, target = {}, fov = 45, near = 0.1, far = 50}
		append(&scene.lights, Light{kind = .Directional, color = {1, 1, 1}, intensity = 3, position = {0, 1, 1}})
		m := MATERIAL_DEFAULT
		m.side, m.flags = side, flags
		id := plane(&g, 2, 2) if shape == .Plane else sphere(&g, 1, 8, 6)
		append(&scene.draws, Draw{id, compose({}, rotation, scale), m})
		sw: Software
		defer software_destroy(&sw)
		return slice.clone(software_render(&sw, &scene, &g, nil, SIZE, SIZE, &textures), context.temp_allocator)
	}
	centre :: proc(p: []u8) -> [3]int {
		i := (SIZE / 2 * SIZE + SIZE / 2) * 4
		return {int(p[i]), int(p[i + 1]), int(p[i + 2])}
	}
	near :: proc(a, b: [3]int) -> bool {
		return abs(a.r - b.r) <= 1 && abs(a.g - b.g) <= 1 && abs(a.b - b.b) <= 1
	}
	lit := centre(render(.Plane, .Double, {}))
	testing.expectf(t, lit.r > 40, "lit plane %v", lit)
	back := centre(render(.Plane, .Double, {}, {0, math.PI, 0}))
	testing.expectf(t, near(back, lit), "back of a plane %v, front %v", back, lit)
	flat := centre(render(.Plane, .Double, {.Flat_Shading}))
	flat_back := centre(render(.Plane, .Double, {.Flat_Shading}, {0, math.PI, 0}))
	testing.expectf(t, near(flat, lit) && near(flat_back, lit), "flat plane %v, its back %v, smooth %v", flat, flat_back, lit)
	mirrored := centre(render(.Plane, .Double, {}, {}, {-1, 1, 1}))
	testing.expectf(t, near(mirrored, lit), "mirrored plane %v, plane %v", mirrored, lit)
	// A closed mesh from outside: only its front faces show, however it is sided.
	one, two := render(.Sphere, .Front, {}), render(.Sphere, .Double, {})
	worst := 0
	for i in 0 ..< len(one) {
		worst = max(worst, abs(int(one[i]) - int(two[i])))
	}
	testing.expectf(t, worst <= 8, "two-sided sphere is off by %d levels", worst)
}

// Param_Range alignment, shader_params_check, and strict mismatch skipping
// (plus zero-param shaders needing no Param_Range).
@(test)
test_shader_params_and_validation :: proc(t: ^testing.T) {
	shaders: Shaders
	defer shaders_destroy(&shaders)
	id, errs := shader(&shaders, {
		params = "float weight;\nvec3 tint;\nint count;\n",
		surface = `vec4 surface(Surface_In s, Params p) { return vec4(p.tint * p.weight * float(p.count), 1.0); }`,
	})
	testing.expect_value(t, len(errs), 0)
	Good :: struct {
		weight: f32,
		tint:   [3]f32,
		count:  i32,
	}
	Wrong_Order :: struct {
		count:  i32,
		tint:   [3]f32,
		weight: f32,
	}
	Wrong_Size :: struct {
		weight: f32,
		tint:   [3]f32,
	}
	testing.expect(t, shader_params_check(&shaders, id, Good), "matching Odin struct passes")
	testing.expect(t, !shader_params_check(&shaders, id, Wrong_Order), "mismatched field names/types fail")
	testing.expect(t, !shader_params_check(&shaders, id, Wrong_Size), "mismatched struct size fails")

	empty_id, e2 := shader(&shaders, {surface = `vec4 surface(Surface_In s, Params p) { return vec4(0.8, 0.2, 0.2, 1.0); }`})
	testing.expect_value(t, len(e2), 0)
	Empty :: struct {}
	testing.expect(t, shader_params_check(&shaders, empty_id, Empty), "empty struct matches empty params")

	g: Geometries
	defer geometries_destroy(&g)
	scene: Scene
	defer scene_destroy(&scene)
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 20}
	r1 := scene_params(&scene, Good{weight = 1, tint = {0, 1, 0}, count = 1})
	r2 := scene_params(&scene, Wrong_Size{weight = 1, tint = {1, 0, 0}})
	testing.expect(t, r1.offset == 0 && r2.offset % 16 == 0 && r2.offset >= r1.size, "16-byte aligned Param_Range")

	// Empty params draw works with zero Param_Range behind; invalid Param_Range draw is skipped.
	back := MATERIAL_DEFAULT
	back.shader = empty_id
	append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, -0.5}), back})

	bad := MATERIAL_DEFAULT
	bad.shader = id
	bad.params = r2 // wrong size -> strictly skipped!
	append(&scene.draws, Draw{plane(&g, 4, 4), compose(), bad})

	oob := MATERIAL_DEFAULT
	oob.shader = id
	oob.params = {offset = 4096, size = u32(size_of(Good))}
	append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, 0.1}), oob})

	sw: Software
	defer software_destroy(&sw)
	W :: 16
	px := software_render(&sw, &scene, &g, &shaders, W, W)
	c := px[(W / 2 * W + W / 2) * 4:][:4]
	testing.expectf(t, c[0] > 200 && c[1] < 130 && c[3] == 255, "invalid Param_Range draws skipped, background empty-param plane shows: %v", c)

	// Explicitly setting zero-sized opened params for non-empty shader is skipped.
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 20}
	r_good := scene_params(&scene, Good{weight = 1, tint = {0, 1, 0}, count = 1})
	m_bad_open := MATERIAL_DEFAULT
	m_bad_open.shader = id
	m_bad_open.params = r_good
	append(&scene.draws, Draw{plane(&g, 4, 4), compose(), m_bad_open})
	scene_set_draw_opened_params(&scene, 0, {})
	px2 := software_render(&sw, &scene, &g, &shaders, W, W)
	c2 := px2[(W / 2 * W + W / 2) * 4:][:4]
	testing.expectf(t, c2[3] == 0, "draw with mismatched opened Param_Range is skipped: %v", c2)
}

// Opaque vs blended custom material handling + shadow-pass Vertex_In camera +
// mirror clipping / o_run + use_clip motion blur + fragment discard.
@(test)
test_shader_v3_semantics :: proc(t: ^testing.T) {
	g: Geometries
	defer geometries_destroy(&g)
	shaders: Shaders
	defer shaders_destroy(&shaders)
	scene: Scene
	defer scene_destroy(&scene)
	sw: Software
	defer software_destroy(&sw)
	W :: 32

	// 1. Opaque ignores surface alpha and forces alpha 1.0; Transparent premultiplies; Additive adds.
	half_red, herr := shader(&shaders, {surface = `vec4 surface(Surface_In s, Params p) { return vec4(1.0, 0.0, 0.0, 0.25); }`})
	testing.expect_value(t, len(herr), 0)
	blue_bg := MATERIAL_DEFAULT
	blue_bg.color, blue_bg.flags = {0, 0, 1}, {.Basic}

	opaque_red := MATERIAL_DEFAULT
	opaque_red.shader = half_red
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 20}
	append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, -0.5}), blue_bg}, Draw{plane(&g, 4, 4), compose(), opaque_red})
	px_op := software_render(&sw, &scene, &g, &shaders, W, W)
	cop := px_op[(W / 2 * W + W / 2) * 4:][:4]
	testing.expectf(t, cop[0] > 240 && cop[2] < 5 && cop[3] == 255, "opaque custom material ignores alpha=0.25: %v", cop)

	trans_red := opaque_red
	trans_red.flags = {.Transparent}
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 20}
	append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, -0.5}), blue_bg}, Draw{plane(&g, 4, 4), compose(), trans_red})
	px_tr := software_render(&sw, &scene, &g, &shaders, W, W)
	ctr := px_tr[(W / 2 * W + W / 2) * 4:][:4]
	testing.expectf(t, ctr[0] > 100 && ctr[2] > 180, "transparent custom material blends over background: %v", ctr)

	add_red := opaque_red
	add_red.flags = {.Additive}
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 20}
	append(&scene.draws, Draw{plane(&g, 4, 4), compose({0, 0, -0.5}), blue_bg}, Draw{plane(&g, 4, 4), compose(), add_red})
	px_ad := software_render(&sw, &scene, &g, &shaders, W, W)
	cad := px_ad[(W / 2 * W + W / 2) * 4:][:4]
	testing.expectf(t, cad[0] > 100 && cad[2] > 240, "additive custom material adds to blue background: %v", cad)

	// 2. Shadow-pass Vertex_In receives light camera (orthographic vs spot),
	//    displaced shadow caster casts slanted shadow onto unoccluded floor.
	caster_sh, cerr := shader(&shaders, {
		position = `Vertex_Out position(Vertex_In v, Params p) {
	Vertex_Out o = vertex_out(v);
	if (v.orthographic || !v.orthographic) {
		o.position.x -= 0.5; // shift box from x=0.5 onto x=0 in position()
	}
	return o;
}`,
		surface = `vec4 surface(Surface_In s, Params p) { return vec4(0.2, 0.2, 0.2, 1.0); }`,
	})
	testing.expect_value(t, len(cerr), 0)
	for spot in ([]bool{false, true}) {
		scene_clear(&scene)
		scene.camera = {position = {0, 6, 0.01}, target = {0, 0, 0}, orthographic = true, height = 4, near = 0.1, far = 20}
		l := Light{kind = .Spot if spot else .Directional, color = 1, intensity = 30 if spot else 3, position = {3, 5, 0}, target = {0, 0, 0}, cast_shadow = true, angle = math.PI / 3}
		append(&scene.lights, l)
		append(&scene.lights, Light{kind = .Ambient, color = 1, intensity = 0.05})
		floor_m := MATERIAL_DEFAULT
		floor_m.color, floor_m.flags = {1, 1, 1}, {.Receive_Shadow}
		append(&scene.draws, Draw{plane(&g, 6, 6), compose({0, 0, 0}, {-math.PI / 2, 0, 0}), floor_m})
		c_mat := MATERIAL_DEFAULT
		c_mat.shader, c_mat.flags = caster_sh, {.Cast_Shadow}
		// Box sits at x=0.5 in Scene, shifted to x=0, y=1.5 by position();
		// directional shadow lands at x=-0.9, spot shadow at x=-1.28, while x=+1.5 stays lit.
		append(&scene.draws, Draw{box(&g, 1.2, 0.2, 1.2), compose({0.5, 1.5, 0}), c_mat})
		px_sh := software_render(&sw, &scene, &g, &shaders, W, W)
		// Camera height=4 covers x in [-2, 2]: pixel x=7 -> x=-1.125 (in shadow), pixel x=28 -> x=+1.5 (lit floor).
		shadowed := px_sh[(W / 2 * W + 7) * 4]
		lit_floor := px_sh[(W / 2 * W + 28) * 4]
		testing.expectf(t, shadowed < 80 && lit_floor > 120, "spot=%v: custom position() shifts shadow caster over x<0: shadowed=%d lit_floor=%d", spot, shadowed, lit_floor)
	}

	// 3. Mirror clipping on custom material in a reflector scene (sunk sphere halves clipped at y=0).
	mirror_sh, merr := shader(&shaders, {surface = `vec4 surface(Surface_In s, Params p) { return vec4(0.0, 1.0, 0.0, 1.0); }`})
	testing.expect_value(t, len(merr), 0)
	scene_clear(&scene)
	scene.camera = {position = {0, 1.0, 3.0}, target = {0, 0.3, 0}, fov = 45, near = 0.1, far = 20}
	scene.reflector = {normal = {0, 1, 0}, scale = 1.0}
	append(&scene.lights, Light{kind = .Ambient, color = 1, intensity = 0.5})
	refl_floor := MATERIAL_DEFAULT
	refl_floor.color, refl_floor.roughness, refl_floor.flags = {0.1, 0.1, 0.1}, 0.05, {.Reflector}
	append(&scene.draws, Draw{plane(&g, 6, 6), compose({}, {-math.PI / 2, 0, 0}), refl_floor})
	under_box := MATERIAL_DEFAULT
	under_box.shader = mirror_sh
	// Wholly below the reflector plane (y < 0) so mirror clip must discard it!
	append(&scene.draws, Draw{box(&g, 1.5, 0.8, 1.5), compose({0, -0.6, 0}), under_box})
	px_mir := software_render(&sw, &scene, &g, &shaders, W, W)
	mir_px := px_mir[(W - 4) * W * 4 + (W / 2) * 4:][:4]
	testing.expectf(t, mir_px[1] < 40, "mirror clip discards custom geometry below reflector plane: %v", mir_px)

	// 4. use_clip = true under motion blur + fragment discard without .Cut.
	clip_sh, clerr := shader(&shaders, {
		params = "float off;\n",
		position = `Vertex_Out position(Vertex_In v, Params p) {
	Vertex_Out o = vertex_out(v);
	vec4 c = v.view_proj * (v.model * vec4(v.position, 1.0));
	c.x += p.off * c.w;
	o.clip_position = c;
	o.use_clip = true;
	return o;
}`,
		surface = `vec4 surface(Surface_In s, Params p) {
	if (s.uv.x > 0.5) {
		discard;
	}
	return vec4(0.2, 0.9, 0.3, 1.0);
}`,
	})
	testing.expect_value(t, len(clerr), 0)
	Clip_P :: struct {
		off: f32,
	}
	scene_clear(&scene)
	scene.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 20, shutter = 1.0 / 30, max_blur = 0.2}
	scene.background_color = {0.1, 0.1, 0.4, 1}
	cm := MATERIAL_DEFAULT
	cm.shader = clip_sh
	cm.params = scene_params(&scene, Clip_P{off = 0.0})
	append(&scene.draws, Draw{plane(&g, 2, 2), compose(), cm})
	scene_set_draw_opened_params(&scene, 0, scene_params(&scene, Clip_P{off = -0.3}))
	px_cl := software_render(&sw, &scene, &g, &shaders, W, W)
	right_half := px_cl[(W / 2 * W + W * 3 / 4) * 4:][:4]
	testing.expectf(t, right_half[2] > right_half[1], "discarded right half reveals blue background: %v", right_half)
}

// Custom materials' edges: errors kept past their pipeline, varyings,
// reserved names, the mirror, param ranges and flags that don't apply.
@(test)
test_shader_material_edges :: proc(t: ^testing.T) {
	shaders: Shaders
	defer shaders_destroy(&shaders)

	// clone_err clones ce.c so format_shader_errors works after destroy_pipeline (including cached errors).
	bad_binop := Shader_Desc{
		surface = `vec4 surface(Surface_In s, Params p) {
	float f = 1.0;
	f += vec3(1.0);
	return vec4(f);
}`,
	}
	id_b1, errs_b1 := shader(&shaders, bad_binop)
	testing.expect(t, id_b1 != 0 && shader_get(&shaders, id_b1) == nil && len(errs_b1) > 0)
	msg1 := format_shader_errors(errs_b1)
	defer delete(msg1)
	testing.expectf(t, strings.contains(msg1, "+") && strings.contains(msg1, "vec3"), "formatted error includes operator and rhs type: %q", msg1)
	id_b1_cached, errs_b1_cached := shader(&shaders, bad_binop)
	testing.expect_value(t, id_b1_cached, id_b1)
	msg1_cached := format_shader_errors(errs_b1_cached)
	defer delete(msg1_cached)
	testing.expect_value(t, msg1_cached, msg1)

	// unread varying in surface() is still a vertex stage_output and compiles without .Varyings_Missing_Keyword.
	unread_id, unread_errs := shader(&shaders, {
		varyings = "varying float v_extra;\n",
		position = `Vertex_Out position(Vertex_In v, Params p) {
	v_extra = v.position.y;
	return vertex_out(v);
}`,
		surface = `vec4 surface(Surface_In s, Params p) {
	return vec4(0.3, 0.7, 0.2, 1.0);
}`,
	})
	testing.expectf(t, unread_id != 0 && len(unread_errs) == 0, "unread varying should compile cleanly: %v", unread_errs)

	// o3d_-prefixed helpers do not collide with user functions; reserved varyings diagnose .Reserved_Name.
	user_helpers_id, user_helpers_errs := shader(&shaders, {
		params = "float amp;\n",
		position = `uvec4 vertex_joints() { return uvec4(0u); }
mat4 skin_matrix(uint b) { return mat4(1.0); }
vec3 opened_position() { return vec3(0.0); }
void opened_pose(out vec3 p, out vec3 n) { p = vec3(0.0); n = vec3(0.0, 1.0, 0.0); }
mat3 cofactor_normal(mat4 m) { return mat3(m); }
Vertex_Out position(Vertex_In v, Params p) {
	Vertex_Out o = vertex_out(v);
	o.position += opened_position() * p.amp + float(vertex_joints().x) * 0.0;
	vec3 op, on;
	opened_pose(op, on);
	o.normal = normalize(cofactor_normal(skin_matrix(0u)) * v.normal + on * 0.0);
	return o;
}`,
		surface = `vec4 surface(Surface_In s, Params p) { return vec4(0.5, 0.5, 0.5, 1.0); }`,
	})
	testing.expectf(t, user_helpers_id != 0 && len(user_helpers_errs) == 0, "user helpers must not collide with o3d_* internals: %v", user_helpers_errs)

	for item in ([2][2]string{{"v_world", "varying vec3 v_world;\n"}, {"v_opened", "varying vec3 v_opened;\n"}}) {
		reserved, vsrc := item[0], item[1]
		rid, rerrs := shader(&shaders, {
			varyings = vsrc,
			position = "Vertex_Out position(Vertex_In v, Params p) { return vertex_out(v); }",
			surface  = "vec4 surface(Surface_In s, Params p) { return vec4(1.0); }",
		})
		testing.expect(t, rid != 0 && shader_get(&shaders, rid) == nil && len(rerrs) > 0)
		if len(rerrs) > 0 {
			testing.expectf(t, rerrs[0].code == .Reserved_Name && rerrs[0].section == .Varyings && rerrs[0].name == reserved, "want Reserved_Name(%s, Varyings), got %v", reserved, rerrs[0])
		}
	}

	// Mirror variant executes surface() (allowing derivatives) before clip-plane discard.
	msl_shaders := Shaders{formats = {.MSL}}
	defer shaders_destroy(&msl_shaders)
	deriv_id, deriv_errs := shader(&msl_shaders, {
		surface = `vec4 surface(Surface_In s, Params p) {
	float dy = dFdy(s.world_pos.y);
	return vec4(0.1 + abs(dy) * 0.0, 0.8, 0.2, 1.0);
}`,
	})
	testing.expectf(t, len(deriv_errs) == 0, "derivative mirror shader failed: %v", deriv_errs)
	if sh_msl := shader_get(&msl_shaders, deriv_id); sh_msl != nil {
		msl_src := sh_msl.pipelines[.Mirror][0].fragment.msl
		dfdy_idx := strings.index(msl_src, "dfdy(")
		disc_idx := strings.index(msl_src, "discard_fragment()")
		testing.expectf(t, dfdy_idx >= 0 && disc_idx > dfdy_idx, "expected dfdy() before discard_fragment() in MSL (dfdy=%d, discard=%d)", dfdy_idx, disc_idx)
	}

	// scene_params_bytes handles source slices inside s.param_bytes across grows.
	sc_grow: Scene
	defer scene_destroy(&sc_grow)
	pattern := [64]u8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64}
	r0 := scene_params_bytes(&sc_grow, pattern[:])
	init_ptr := raw_data(sc_grow.param_bytes)
	blockers := make([dynamic][]u8)
	defer {
		for b in blockers {
			delete(b)
		}
		delete(blockers)
	}
	reallocated := false
	for _ in 0 ..< 128 {
		append(&blockers, make([]u8, 64))
		rk := scene_params_bytes(&sc_grow, sc_grow.param_bytes[r0.offset:][:r0.size])
		if raw_data(sc_grow.param_bytes) != init_ptr {
			reallocated = true
		}
		testing.expect_value(t, rk.size, u32(len(pattern)))
		testing.expect(t, slice.equal(sc_grow.param_bytes[rk.offset:][:rk.size], pattern[:]), "aliased copy preserves bytes across grow")
	}
	testing.expect(t, reallocated, "expected param_bytes backing buffer to reallocate during loop")

	// shader_draw_valid rejects unaligned Param_Range offsets for current and opened params.
	g: Geometries
	defer geometries_destroy(&g)
	textures: Textures
	defer textures_destroy(&textures)
	sw: Software
	defer software_destroy(&sw)
	align_id, align_errs := shader(&shaders, {
		params  = "float v;\n",
		surface = `vec4 surface(Surface_In s, Params p) { return vec4(clamp(p.v, 0.0, 1.0), 0.0, 0.0, 1.0); }`,
	})
	testing.expect_value(t, len(align_errs), 0)
	Align_P :: struct {
		v: f32,
	}
	scene_clear(&sc_grow)
	sc_grow.camera = {position = {0, 0, 3}, fov = 45, near = 0.1, far = 20}
	_ = scene_params(&sc_grow, Align_P{v = 1})
	_ = scene_params(&sc_grow, Align_P{v = 1})
	bad_curr := Param_Range{offset = 2, size = 4}
	testing.expect(t, !shader_draw_valid(&shaders, align_id, bad_curr, len(sc_grow.param_bytes)), "misaligned current Param_Range rejected")
	testing.expect(t, !shader_draw_valid(&shaders, align_id, {0, 4}, len(sc_grow.param_bytes), bad_curr, true), "misaligned opened Param_Range rejected")
	m_unaligned := MATERIAL_DEFAULT
	m_unaligned.shader = align_id
	m_unaligned.params = bad_curr
	append(&sc_grow.draws, Draw{plane(&g, 4, 4), compose(), m_unaligned})
	px_unaligned := software_render(&sw, &sc_grow, &g, &shaders, 16, 16)
	testing.expect_value(t, px_unaligned[(8 * 16 + 8) * 4 + 3], u8(0))

	// shading_materials clears .Alpha_Mask/.Color_Map/.Alpha_Map on custom draws; alpha_masked_out is false.
	no_pos_id, no_pos_errs := shader(&shaders, {
		surface = `vec4 surface(Surface_In s, Params p) { return vec4(0.9, 0.2, 0.1, 1.0); }`,
	})
	testing.expect_value(t, len(no_pos_errs), 0)
	zero_px := [4]u8{0, 0, 0, 0}
	zero_tex := texture_add(&textures, zero_px[:], 1, 1)
	scene_clear(&sc_grow)
	W :: 32
	sc_grow.camera = {position = {0, 4, 0.01}, target = {0, 0, 0}, orthographic = true, height = 4, near = 0.1, far = 20}
	sc_grow.depth = true
	append(&sc_grow.lights, Light{kind = .Directional, color = 1, intensity = 3, position = {0, 5, 0}, target = {0, 0, 0}, cast_shadow = true})
	append(&sc_grow.lights, Light{kind = .Ambient, color = 1, intensity = 0.05})
	floor_m := MATERIAL_DEFAULT
	floor_m.color, floor_m.flags = {1, 1, 1}, {.Receive_Shadow}
	append(&sc_grow.draws, Draw{plane(&g, 6, 6), compose({0, 0, 0}, {-math.PI / 2, 0, 0}), floor_m})
	custom_caster := MATERIAL_DEFAULT
	custom_caster.shader = no_pos_id
	custom_caster.side = .Double
	custom_caster.flags = {.Cast_Shadow, .Alpha_Mask}
	custom_caster.color_map = zero_tex
	custom_caster.alpha_map = zero_tex
	custom_caster.opacity = 0
	custom_caster.alpha_cutoff = 0.5
	append(&sc_grow.draws, Draw{box(&g, 1.5, 0.2, 1.5), compose({0, 1.5, 0}), custom_caster})
	smats := make([dynamic]Shading_Material)
	defer delete(smats)
	shading_materials(scene_materials(&sc_grow), &smats, &textures)
	testing.expect(t, smats[1].flags == {.Two_Sided}, "custom material keeps only Two_Sided/blend flags")
	testing.expect(t, !alpha_masked_out(&smats[1]), "alpha_masked_out is false for custom draws")
	testing.expect(t, depth_key(&smats[1], false, false).flags == {}, "depth_key has no MASKED/map flags")
	// Put a second box casting shadow onto floor, or check depth & shadow of the custom box:
	// From camera (0,4,0.01) looking at (0,0,0), center pixel hits top of custom box (y=1.6 -> z=2.4)
	// and if shadow light is angled, floor beside the box gets shadowed! Let's angle light slightly:
	sc_grow.lights[0].position = {2.5, 5, 0}
	_ = software_render(&sw, &sc_grow, &g, &shaders, W, W, &textures)
	depth := software_depth(&sw)
	testing.expectf(t, depth[W / 2 * W + W / 2] > 0, "custom draw with Alpha_Mask+opacity=0 still writes depth: %v", depth[W / 2 * W + W / 2])
	// Move camera up/side or inspect floor under directional shadow at x = -0.75 (pixel x=10, box is x in [-0.75, 0.75]):
	// Light at {2.5, 5, 0} casts box's shadow centered around x = -0.8 (pixel x=9) onto floor while x=+1.5 (pixel x=28) stays lit.
	px_b4 := software_render(&sw, &sc_grow, &g, &shaders, W, W, &textures)
	shad_px := px_b4[(W / 2 * W + 9) * 4]
	lit_px := px_b4[(W / 2 * W + 28) * 4]
	testing.expectf(t, shad_px < 80 && lit_px > 120, "custom draw with Alpha_Mask+opacity=0 casts solid shadow: shadowed=%d lit=%d", shad_px, lit_px)

	// The mirror at run time, a shader using dFdy() straddling a reflector plane:
	scene_clear(&sc_grow)
	sc_grow.camera = {position = {0, 1.0, 3.0}, target = {0, 0.3, 0}, fov = 45, near = 0.1, far = 20}
	sc_grow.reflector = {normal = {0, 1, 0}, scale = 1.0}
	append(&sc_grow.lights, Light{kind = .Ambient, color = 1, intensity = 0.5})
	refl_floor := MATERIAL_DEFAULT
	refl_floor.color, refl_floor.roughness, refl_floor.flags = {0.1, 0.1, 0.1}, 0.05, {.Reflector}
	append(&sc_grow.draws, Draw{plane(&g, 6, 6), compose({}, {-math.PI / 2, 0, 0}), refl_floor})
	under_box := MATERIAL_DEFAULT
	under_box.shader = deriv_id
	append(&sc_grow.draws, Draw{box(&g, 1.5, 0.8, 1.5), compose({0, -0.6, 0}), under_box})
	px_mir := software_render(&sw, &sc_grow, &g, &msl_shaders, W, W)
	testing.expectf(t, px_mir[(W - 4) * W * 4 + (W / 2) * 4 + 1] < 40, "mirror clip discards dFdy custom geometry below plane: %v", px_mir[(W - 4) * W * 4 + (W / 2) * 4:][:4])

	// Above-plane dFdy custom box IS reflected onto the floor:
	sc_grow.draws.model[1] = compose({0, 0.5, 0})
	px_above := software_render(&sw, &sc_grow, &g, &msl_shaders, W, W)
	refl_px := px_above[(W - 4) * W * 4 + (W / 2) * 4:][:4]
	testing.expectf(t, refl_px[1] > refl_px[0] + 15 && refl_px[1] > 40, "above-plane dFdy custom box reflects green onto floor: %v", refl_px)
}
