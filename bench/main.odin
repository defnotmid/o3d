package o3d_bench

import "base:intrinsics"
import "base:runtime"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:time"

import curves "deps:ocurves"
import "deps:oksl"
import work "deps:oplat/work"

import o3d ".."

Allocation_Guard :: struct {
	saved_allocator:      runtime.Allocator,
	saved_temp_allocator: runtime.Allocator,
}

@(deferred_out = allocation_guard_end)
no_allocations :: proc() -> Allocation_Guard {
	guard := Allocation_Guard {
		saved_allocator      = context.allocator,
		saved_temp_allocator = context.temp_allocator,
	}
	panic_alloc := mem.panic_allocator()
	context.allocator = panic_alloc
	context.temp_allocator = panic_alloc
	return guard
}

allocation_guard_end :: proc(guard: Allocation_Guard) {
	context.allocator = guard.saved_allocator
	context.temp_allocator = guard.saved_temp_allocator
}

fnv1a64 :: proc(bytes: []u8) -> u64 {
	h: u64 = 0xcbf29ce484222325
	for b in bytes {
		h = (h ~ u64(b)) * 0x100000001b3
	}
	return h
}

build_small_scene :: proc(scene: ^o3d.Scene, geos: ^o3d.Geometries, textures: ^o3d.Textures = nil) {
	o3d.scene_clear(scene)
	scene.camera = {position = {2.5, 2, 5}, target = {0, 0.5, 0}, fov = 45, near = 0.1, far = 50}
	append(&scene.lights, o3d.Light{kind = .Hemisphere, color = {0.8, 0.9, 1}, ground = {0.3, 0.2, 0.25}, intensity = 1.5})
	append(&scene.lights, o3d.Light{kind = .Directional, color = {1, 0.95, 0.9}, intensity = 2.5, position = {3, 5, 2}})
	append(&scene.lights, o3d.Light{kind = .Point, color = {0.3, 0.6, 1}, intensity = 8, position = {-1.5, 1, 1.5}, distance = 6, decay = 2})
	append(&scene.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.2})

	red := o3d.MATERIAL_DEFAULT
	red.color, red.roughness = {1, 0.35, 0.3}, 0.35
	metal := o3d.MATERIAL_DEFAULT
	metal.color, metal.metalness, metal.roughness = {0.9, 0.8, 0.5}, 1, 0.3
	floor := o3d.MATERIAL_DEFAULT
	floor.color, floor.roughness = {0.4, 0.42, 0.5}, 0.9
	glass := o3d.MATERIAL_DEFAULT
	glass.color, glass.opacity, glass.flags, glass.side = {0.4, 0.8, 1}, 0.45, {.Transparent}, .Double
	glow := o3d.MATERIAL_DEFAULT
	glow.color, glow.emissive, glow.emissive_intensity, glow.flags = {0.1, 0.1, 0.1}, {1, 0.6, 0.1}, 1.5, {.Flat_Shading}

	if textures != nil {
		TW, TH :: 64, 64
		color_px: [TW * TH * 4]u8
		normal_px: [TW * TH * 4]u8
		rough_px: [TW * TH * 4]u8
		emissive_px: [TW * TH * 4]u8
		for y in 0 ..< TH {
			for x in 0 ..< TW {
				i := (y * TW + x) * 4
				u := f32(x) / f32(TW - 1)
				v := f32(y) / f32(TH - 1)
				color_px[i + 0] = u8(clamp(0.25 + 0.65 * (0.5 + 0.5 * math.cos(u * math.TAU * 2)), 0, 1) * 255)
				color_px[i + 1] = u8(clamp(0.25 + 0.65 * (0.5 + 0.5 * math.sin(v * math.TAU * 2)), 0, 1) * 255)
				color_px[i + 2] = u8(clamp(0.35 + 0.50 * u * v, 0, 1) * 255)
				color_px[i + 3] = 255

				nx := 0.25 * math.sin(u * math.TAU * 2)
				ny := 0.25 * math.cos(v * math.TAU * 2)
				nz := math.sqrt(max(1 - nx * nx - ny * ny, 0))
				normal_px[i + 0] = u8(clamp((nx * 0.5 + 0.5) * 255, 0, 255))
				normal_px[i + 1] = u8(clamp((ny * 0.5 + 0.5) * 255, 0, 255))
				normal_px[i + 2] = u8(clamp((nz * 0.5 + 0.5) * 255, 0, 255))
				normal_px[i + 3] = 255

				rough := u8(clamp((0.35 + 0.55 * (0.5 + 0.5 * math.sin((u + v) * math.TAU))) * 255, 0, 255))
				rough_px[i + 0] = rough
				rough_px[i + 1] = rough
				rough_px[i + 2] = rough
				rough_px[i + 3] = 255

				emissive_px[i + 0] = u8(clamp(0.4 * u * 255, 0, 255))
				emissive_px[i + 1] = u8(clamp(0.2 * v * 255, 0, 255))
				emissive_px[i + 2] = u8(clamp(0.5 * (1 - u) * 255, 0, 255))
				emissive_px[i + 3] = 255
			}
		}
		color_id := o3d.texture_add(textures, color_px[:], TW, TH)
		normal_id := o3d.texture_add(textures, normal_px[:], TW, TH)
		rough_id := o3d.texture_add(textures, rough_px[:], TW, TH)
		emissive_id := o3d.texture_add(textures, emissive_px[:], TW, TH)

		floor.color_map = color_id
		floor.roughness_map = rough_id
		red.color_map = color_id
		red.normal_map = normal_id
		red.roughness_map = rough_id
		metal.normal_map = normal_id
		metal.emissive = {1, 1, 1}
		metal.emissive_intensity = 0.6
		metal.emissive_map = emissive_id
	}

	append(&scene.draws, o3d.Draw{o3d.plane(geos, 6, 6), o3d.compose({0, 0, 0}, {-math.PI / 2, 0, 0}), floor})
	append(&scene.draws, o3d.Draw{o3d.sphere(geos, 0.7, 48, 24), o3d.compose({-0.6, 0.7, 0}), red})
	append(&scene.draws, o3d.Draw{o3d.box(geos, 0.8, 0.8, 0.8), o3d.compose({1, 0.4, -0.4}, {0, 0.6, 0}), metal})
	append(&scene.draws, o3d.Draw{o3d.torus(geos, 0.45, 0.15, 12, 32), o3d.compose({0.4, 1.4, 0.6}, {0.5, 0.3, 0}), glow})
	append(&scene.draws, o3d.Draw{o3d.plane(geos, 1.4, 1.2), o3d.compose({0.2, 0.6, 1.4}, {0, 0.3, 0}), glass})
}

// A case's frames on `lanes` lanes (work.run_lanes once, the frames inside
// it: every lane calls software_render, lane 0 times it).
run_case :: proc(
	label: string,
	sw: ^o3d.Software,
	scene: ^o3d.Scene,
	geos: ^o3d.Geometries,
	textures: ^o3d.Textures,
	lanes: int,
	width, height: int,
	warmup, iters: int,
	shaders: ^o3d.Shaders = nil,
) -> u64 {
	Case :: struct {
		sw:            ^o3d.Software,
		scene:         ^o3d.Scene,
		geos:          ^o3d.Geometries,
		shaders:       ^o3d.Shaders,
		textures:      ^o3d.Textures,
		width, height: int,
		warmup:        int,
		samples_us:    []f64,
		digest:        u64,
	}
	samples_us := make([]f64, iters)
	defer delete(samples_us)
	c := Case{sw, scene, geos, shaders, textures, width, height, warmup, samples_us, 0}
	work.run_lanes(lanes, proc(data: rawptr) {
		c := (^Case)(data)
		lane, lanes := work.lane_here()
		// Warmup allocates all internal scratch tables on Software and Scene.
		pixels: []u8
		for _ in 0 ..< c.warmup {
			pixels = o3d.software_render(c.sw, c.scene, c.geos, c.shaders, c.width, c.height, c.textures)
		}
		if lane == 0 {
			c.digest = fnv1a64(pixels)
		}
		// Measured iterations enforce zero heap/temp allocations on one lane.
		for i in 0 ..< len(c.samples_us) {
			t0 := time.tick_now()
			if lanes == 1 {
				no_allocations()
			}
			o3d.software_render(c.sw, c.scene, c.geos, c.shaders, c.width, c.height, c.textures)
			if lane == 0 {
				c.samples_us[i] = time.duration_microseconds(time.tick_since(t0))
			}
		}
	}, &c)
	digest := c.digest

	slice.sort(samples_us)
	p50 := samples_us[iters / 2]
	p95 := samples_us[(iters * 95) / 100]
	p99 := samples_us[(iters * 99) / 100]
	max_us := samples_us[iters - 1]
	fmt.printf(
		"%-28s  %dx%-4d  p50=%7.1f us  p95=%7.1f us  p99=%7.1f us  max=%7.1f us  digest=%016x\n",
		label,
		width,
		height,
		p50,
		p95,
		p99,
		max_us,
		digest,
	)
	return digest
}

Wave_Params :: struct {
	time:   f32,
	amount: f32,
	color:  [3]f32,
	pad0:   f32,
	pad1:   [4]f32,
	pad2:   [4]f32,
	pad3:   [2]f32,
}
#assert(size_of(Wave_Params) == 64)

Pulse_Params :: struct {
	time:  f32,
	color: [3]f32,
	pad1:  [4]f32,
	pad2:  [4]f32,
	pad3:  [4]f32,
}
#assert(size_of(Pulse_Params) == 64)

WAVE_PARAMS_GLSL :: `
	float time;
	float amount;
	vec3  color;
	float pad0;
	vec4  pad1;
	vec4  pad2;
	vec2  pad3;
`

PULSE_PARAMS_GLSL :: `
	float time;
	vec3  color;
	vec4  pad1;
	vec4  pad2;
	vec4  pad3;
`

WAVE_DESC :: o3d.Shader_Desc {
	params   = WAVE_PARAMS_GLSL,
	position = `Vertex_Out position(Vertex_In v, Params p) {
	Vertex_Out o = vertex_out(v);
	float phase = p.time * 3.0 + v.position.y * 6.0;
	o.position = v.position + v.normal * (p.amount * sin(phase));
	o.normal = normalize(v.normal - vec3(0.0, p.amount * 6.0 * cos(phase), 0.0));
	return o;
}`,
	surface  = `vec4 surface(Surface_In s, Params p) {
	vec3 n = s.front_facing ? s.normal : -s.normal;
	float lit = 0.35 + 0.65 * max(dot(n, normalize(vec3(0.4, 0.8, 1.0))), 0.0);
	return vec4(p.color * lit + vec3(s.uv * 0.12, 0.0), 1.0);
}`,
}

PULSE_DESC :: o3d.Shader_Desc {
	params  = PULSE_PARAMS_GLSL,
	surface = `vec4 surface(Surface_In s, Params p) {
	vec2 d = s.uv - 0.5;
	float r = length(d);
	float w = 0.5 + 0.5 * sin(r * 28.0 - p.time * 4.0);
	vec3 c = p.color * (0.3 + 0.7 * w) + vec3(s.uv.x * 0.15, s.uv.y * 0.15, 0.0);
	return vec4(c, 1.0);
}`,
}

SPARSE_PRELUDE :: `struct Vertex {
	vec3 position;
	vec3 normal;
	vec2 uv;
	vec2 uv1;
	uint color;
};
struct Instance_Row {
	vec4 model[4];
	vec4 normal[3];
	vec4 tint;
	vec4 emissive;
	vec4 opened[4];
};
struct Draw_Block {
	mat4  view_proj;
	mat4  opened_view_proj;
	uvec4 skin;
	uvec4 instance;
	uvec4 morph_info;
	uvec4 morph_bases;
	vec4  morph_weights;
	uvec4 opened_morph_info;
	uvec4 opened_morph_bases;
	vec4  opened_morph_weights;
};
`

add_sparse_shader :: proc(shaders: ^o3d.Shaders, vert_src, frag_src: string, params_size: int) -> o3d.Shader_Id {
	p, errs, ok := oksl.compile_pipeline(
		{vertex = vert_src, fragment = frag_src, vertex_prelude = SPARSE_PRELUDE, fragment_prelude = SPARSE_PRELUDE},
		o3d.shader_options({}),
	)
	if !ok {
		fmt.eprintfln("sparse compile error: %s", oksl.format_errors(errs, context.temp_allocator))
		os.exit(1)
	}
	sh := o3d.Shader {
		has_position = true,
		params_size  = params_size,
	}
	sh.pipelines[.Main][0] = p
	sh.varying_floats[.Main] = p.vertex.varying_floats
	sh.corners[.Main] = o3d.corner_floats(p)
	append(&shaders.list, sh)
	return o3d.Shader_Id(len(shaders.list))
}

WAVE_VERT_SPARSE :: `struct Params {` + WAVE_PARAMS_GLSL + `};
push O3d_Push {
	readonly Vertex* verts;
	readonly uint* _skin;
	readonly uint* _deltas;
	readonly uint* _joints;
	readonly Instance_Row* rows;
	readonly Draw_Block* draw;
	readonly uint* _material;
	readonly uint* _frame;
	readonly uint* _sprites;
	readonly uint* _words;
	readonly Params* params;
	readonly Params* params_opened;
	readonly uint* _custom_textures;
};
out vec3 v_normal;
out vec2 v_uv;
void main() {
	float phase = params[0].time * 3.0 + verts[gl_VertexID].position.y * 6.0;
	vec3 pos = verts[gl_VertexID].position + verts[gl_VertexID].normal * (params[0].amount * sin(phase));
	vec3 norm = normalize(verts[gl_VertexID].normal - vec3(0.0, params[0].amount * 6.0 * cos(phase), 0.0));
	uint r = draw[0].instance.x + uint(gl_InstanceID);
	mat4 model = mat4(rows[r].model[0], rows[r].model[1], rows[r].model[2], rows[r].model[3]);
	mat3 norm_mat = mat3(rows[r].normal[0].xyz, rows[r].normal[1].xyz, rows[r].normal[2].xyz);
	gl_Position = draw[0].view_proj * (model * vec4(pos, 1.0));
	v_normal = norm_mat * norm;
	v_uv = verts[gl_VertexID].uv;
}
`

WAVE_FRAG_SPARSE :: `struct Params {` + WAVE_PARAMS_GLSL + `};
push O3d_Push {
	readonly Vertex* verts;
	readonly uint* _skin;
	readonly uint* _deltas;
	readonly uint* _joints;
	readonly Instance_Row* rows;
	readonly Draw_Block* draw;
	readonly uint* _material;
	readonly uint* _frame;
	readonly uint* _sprites;
	readonly uint* _words;
	readonly Params* params;
	readonly Params* params_opened;
	readonly uint* _custom_textures;
};
in vec3 v_normal;
in vec2 v_uv;
layout(location = 0) out vec4 o_light;
void main() {
	vec3 n = length(v_normal) > 0.0 ? normalize(v_normal) : vec3(0.0);
	if (!gl_FrontFacing) {
		n = -n;
	}
	float lit = 0.35 + 0.65 * max(dot(n, normalize(vec3(0.4, 0.8, 1.0))), 0.0);
	o_light = vec4(params[0].color * lit + vec3(v_uv * 0.12, 0.0), 1.0);
}
`

PULSE_VERT_SPARSE :: `struct Params {` + PULSE_PARAMS_GLSL + `};
push O3d_Push {
	readonly Vertex* verts;
	readonly uint* _skin;
	readonly uint* _deltas;
	readonly uint* _joints;
	readonly Instance_Row* rows;
	readonly Draw_Block* draw;
	readonly uint* _material;
	readonly uint* _frame;
	readonly uint* _sprites;
	readonly uint* _words;
	readonly Params* params;
	readonly Params* params_opened;
	readonly uint* _custom_textures;
};
out vec2 v_uv;
void main() {
	uint r = draw[0].instance.x + uint(gl_InstanceID);
	mat4 model = mat4(rows[r].model[0], rows[r].model[1], rows[r].model[2], rows[r].model[3]);
	gl_Position = draw[0].view_proj * (model * vec4(verts[gl_VertexID].position, 1.0));
	v_uv = verts[gl_VertexID].uv;
}
`

PULSE_FRAG_SPARSE :: `struct Params {` + PULSE_PARAMS_GLSL + `};
push O3d_Push {
	readonly Vertex* verts;
	readonly uint* _skin;
	readonly uint* _deltas;
	readonly uint* _joints;
	readonly Instance_Row* rows;
	readonly Draw_Block* draw;
	readonly uint* _material;
	readonly uint* _frame;
	readonly uint* _sprites;
	readonly uint* _words;
	readonly Params* params;
	readonly Params* params_opened;
	readonly uint* _custom_textures;
};
in vec2 v_uv;
layout(location = 0) out vec4 o_light;
void main() {
	vec2 d = v_uv - 0.5;
	float r = length(d);
	float w = 0.5 + 0.5 * sin(r * 28.0 - params[0].time * 4.0);
	vec3 c = params[0].color * (0.3 + 0.7 * w) + vec3(v_uv.x * 0.15, v_uv.y * 0.15, 0.0);
	o_light = vec4(c, 1.0);
}
`

bench_compile_shader :: proc(label: string, desc: o3d.Shader_Desc, formats: o3d.Shader_Formats) {
	RUNS :: 5
	samples_ms: [RUNS]f64
	sum: f64
	for r in 0 ..< RUNS {
		shaders := o3d.Shaders{formats = formats}
		t0 := time.tick_now()
		id, errs := o3d.shader(&shaders, desc)
		dt := time.duration_milliseconds(time.tick_since(t0))
		assert(id != 0 && len(errs) == 0)
		samples_ms[r] = dt
		sum += dt
		o3d.shaders_destroy(&shaders)
	}
	slice.sort(samples_ms[:])
	fmt.printf("COMPILE %-28s  median=%6.2f ms  mean=%6.2f ms\n", label, samples_ms[RUNS / 2], sum / f64(RUNS))
}

main :: proc() {
	W, H :: 320, 240
	WARMUP :: 8
	ITERS :: 64

	sw: o3d.Software
	defer o3d.software_destroy(&sw)

	LANES :: 5

	{
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)
		build_small_scene(&scene, &geos, nil)

		d0 := run_case("small_untextured (1T, 0-alloc)", &sw, &scene, &geos, nil, 1, W, H, WARMUP, ITERS)
		d1 := run_case("small_untextured (5 lanes)", &sw, &scene, &geos, nil, LANES, W, H, WARMUP, ITERS)
		assert(d0 == d1, "small_untextured 1T vs lanes digest mismatch")
	}

	{
		// Exact shapes (curve.odin) over the small scene: a circle opaque
		// (coverage by sample) and transparent (by area).
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)
		build_small_scene(&scene, &geos, nil)
		path: curves.Contours
		defer curves.contours_destroy(&path)
		k: f32 = 0.5522847498
		curves.contours_begin(&path, {1, 0})
		curves.contours_cubic(&path, {1, k}, {k, 1}, {0, 1})
		curves.contours_cubic(&path, {-k, 1}, {-1, k}, {-1, 0})
		curves.contours_cubic(&path, {-1, -k}, {-k, -1}, {0, -1})
		curves.contours_cubic(&path, {k, -1}, {1, -k}, {1, 0})
		curves.contours_end(&path, true, false)
		circle := o3d.exact_shape_geometry(&geos, &path)
		solid := o3d.MATERIAL_DEFAULT
		solid.color = {0.95, 0.3, 0.3}
		clear := solid
		clear.color, clear.flags = {0.3, 0.6, 0.95}, {.Transparent}
		append(&scene.draws, o3d.Draw{circle, o3d.compose({-1, 1.2, 0.8}, {0, 0.3, 0}, {0.5, 0.5, 0.5}), solid})
		append(&scene.draws, o3d.Draw{circle, o3d.compose({1, 1.2, 0.8}, {0, -0.3, 0}, {0.5, 0.5, 0.5}), clear})

		d0 := run_case("small_curves     (1T, 0-alloc)", &sw, &scene, &geos, nil, 1, W, H, WARMUP, ITERS)
		d1 := run_case("small_curves     (5 lanes)", &sw, &scene, &geos, nil, LANES, W, H, WARMUP, ITERS)
		assert(d0 == d1, "small_curves 1T vs lanes digest mismatch")
	}

	{
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		textures: o3d.Textures
		defer o3d.textures_destroy(&textures)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)
		build_small_scene(&scene, &geos, &textures)

		dt0 := run_case("small_textured   (1T, 0-alloc)", &sw, &scene, &geos, &textures, 1, W, H, WARMUP, ITERS)
		dt1 := run_case("small_textured   (5 lanes)", &sw, &scene, &geos, &textures, LANES, W, H, WARMUP, ITERS)
		assert(dt0 == dt1, "small_textured 1T vs lanes digest mismatch")

		EW, EH :: 64, 32
		env_px: [EW * EH * 4]u8
		for y in 0 ..< EH {
			v := 1 - (f32(y) + 0.5) / f32(EH)
			for x in 0 ..< EW {
				u := (f32(x) + 0.5) / f32(EW)
				dir := o3d.equirect_dir({u, v})
				sky := clamp(dir.y * 0.5 + 0.5, 0, 1)
				col := o3d.Vec3{0.55, 0.3, 0.15} * (1 - sky) + o3d.Vec3{0.2, 0.5, 0.95} * sky
				i := (y * EW + x) * 4
				env_px[i + 0] = u8(col.r * 255)
				env_px[i + 1] = u8(col.g * 255)
				env_px[i + 2] = u8(col.b * 255)
				env_px[i + 3] = 255
			}
		}
		env_id := o3d.texture_add(&textures, env_px[:], EW, EH)
		o3d.environment_prefilter(&textures, env_id)
		scene.environment = env_id
		scene.background = env_id

		de0 := run_case("small_env        (1T, 0-alloc)", &sw, &scene, &geos, &textures, 1, W, H, WARMUP, ITERS)
		de1 := run_case("small_env        (5 lanes)", &sw, &scene, &geos, &textures, LANES, W, H, WARMUP, ITERS)
		assert(de0 == de1, "small_env 1T vs lanes digest mismatch")
	}

	{
		Skinned_Bin :: struct #packed {
			pos:      [6][3]f32,
			norm:     [6][3]f32,
			d_pos0:   [6][3]f32,
			d_norm0:  [6][3]f32,
			joints:   [6][4]u16,
			weights:  [6][4]f32,
			idx:      [12]u16,
			ibm:      [2]o3d.Mat4,
			times:    [2]f32,
			rot:      [2][4]f32,
			mweights: [2]f32,
		}
		s45 := math.sqrt_f32(0.5)
		ibm0 := o3d.Mat4(1)
		ibm1 := o3d.Mat4(1)
		ibm1[1, 3] = -1
		b := Skinned_Bin {
			pos      = {{-0.3, 0, 0}, {0.3, 0, 0}, {-0.3, 1, 0}, {0.3, 1, 0}, {-0.3, 2, 0}, {0.3, 2, 0}},
			norm     = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}},
			d_pos0   = {{0, 0, 0}, {0, 0, 0}, {-0.2, 0, 0.2}, {0.2, 0, 0.2}, {-0.4, 0.2, 0}, {0.4, 0.2, 0}},
			d_norm0  = {{0, 0, 0}, {0, 0, 0}, {-0.2, 0.1, 0}, {0.2, 0.1, 0}, {-0.3, 0.2, 0}, {0.3, 0.2, 0}},
			joints   = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 1, 0, 0}, {0, 1, 0, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}},
			weights  = {{1, 0, 0, 0}, {1, 0, 0, 0}, {0.5, 0.5, 0, 0}, {0.5, 0.5, 0, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}},
			idx      = {0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4},
			ibm      = {ibm0, ibm1},
			times    = {0, 1},
			rot      = {{0, 0, 0, 1}, {0, 0, s45, s45}},
			mweights = {0, 1},
		}
		// Build a minimal GLB in memory (12-byte header + JSON chunk + BIN chunk).
		json_str := `{"asset":{"version":"2.0"},"buffers":[{"byteLength":632}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":72},{"buffer":0,"byteOffset":72,"byteLength":72},{"buffer":0,"byteOffset":144,"byteLength":72},{"buffer":0,"byteOffset":216,"byteLength":72},{"buffer":0,"byteOffset":288,"byteLength":48},{"buffer":0,"byteOffset":336,"byteLength":96},{"buffer":0,"byteOffset":432,"byteLength":24},{"buffer":0,"byteOffset":456,"byteLength":128},{"buffer":0,"byteOffset":584,"byteLength":8},{"buffer":0,"byteOffset":592,"byteLength":32},{"buffer":0,"byteOffset":624,"byteLength":8}],"accessors":[{"bufferView":0,"componentType":5126,"count":6,"type":"VEC3"},{"bufferView":1,"componentType":5126,"count":6,"type":"VEC3"},{"bufferView":2,"componentType":5126,"count":6,"type":"VEC3"},{"bufferView":3,"componentType":5126,"count":6,"type":"VEC3"},{"bufferView":4,"componentType":5123,"count":6,"type":"VEC4"},{"bufferView":5,"componentType":5126,"count":6,"type":"VEC4"},{"bufferView":6,"componentType":5123,"count":12,"type":"SCALAR"},{"bufferView":7,"componentType":5126,"count":2,"type":"MAT4"},{"bufferView":8,"componentType":5126,"count":2,"type":"SCALAR"},{"bufferView":9,"componentType":5126,"count":2,"type":"VEC4"},{"bufferView":10,"componentType":5126,"count":2,"type":"SCALAR"}],"materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0.9,0.4,0.2,1],"metallicFactor":0.1,"roughnessFactor":0.4},"doubleSided":true}],"meshes":[{"weights":[0],"extras":{"targetNames":["Flare"]},"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"JOINTS_0":4,"WEIGHTS_0":5},"targets":[{"POSITION":2,"NORMAL":3}],"indices":6,"material":0}]}],"skins":[{"inverseBindMatrices":7,"joints":[1,2]}],"nodes":[{"mesh":0,"skin":0},{"children":[2]},{"translation":[0,1,0]}],"scenes":[{"nodes":[0,1]}],"scene":0,"animations":[{"name":"bend","samplers":[{"input":8,"output":9,"interpolation":"LINEAR"},{"input":8,"output":10,"interpolation":"LINEAR"}],"channels":[{"sampler":0,"target":{"node":2,"path":"rotation"}},{"sampler":1,"target":{"node":0,"path":"weights"}}]}]}`
		jlen := (len(json_str) + 3) & ~int(3)
		blen := size_of(Skinned_Bin)
		total := 12 + 8 + jlen + 8 + blen
		glb := make([]u8, total)
		defer delete(glb)
		intrinsics.unaligned_store((^u32le)(&glb[0]), u32le(0x46546C67)) // "glTF"
		intrinsics.unaligned_store((^u32le)(&glb[4]), u32le(2))
		intrinsics.unaligned_store((^u32le)(&glb[8]), u32le(u32(total)))
		intrinsics.unaligned_store((^u32le)(&glb[12]), u32le(u32(jlen)))
		intrinsics.unaligned_store((^u32le)(&glb[16]), u32le(0x4E4F534A)) // "JSON"
		for i in 0 ..< jlen {
			glb[20 + i] = json_str[i] if i < len(json_str) else ' '
		}
		boff := 20 + jlen
		intrinsics.unaligned_store((^u32le)(&glb[boff]), u32le(u32(blen)))
		intrinsics.unaligned_store((^u32le)(&glb[boff + 4]), u32le(0x004E4942)) // "BIN\0"
		mem.copy(&glb[boff + 8], &b, blen)

		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		model, _ := o3d.gltf_parse(glb, &geos)
		defer o3d.model_destroy(&model)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)

		samples_us := make([]f64, ITERS)
		defer delete(samples_us)
		pixels: []u8
		for w in 0 ..< WARMUP {
			o3d.scene_clear(&scene)
			scene.camera = {position = {0.4, 1.4, 3.8}, target = {-0.2, 0.8, 0}, fov = 45, near = 0.1, far = 30}
			append(&scene.lights, o3d.Light{kind = .Directional, color = {1, 0.95, 0.85}, intensity = 2.6, position = {2, 4, 3}})
			o3d.gltf_draw(&scene, &model, anim = 0, time = f32(w) * 0.1, morphs = {{name = "Flare", weight = 0.8}})
			pixels = o3d.software_render(&sw, &scene, &geos, nil, W, H, nil)
		}
		for i in 0 ..< ITERS {
			t0 := time.tick_now()
			{
				no_allocations()
				o3d.scene_clear(&scene)
				scene.camera = {position = {0.4, 1.4, 3.8}, target = {-0.2, 0.8, 0}, fov = 45, near = 0.1, far = 30}
				append(&scene.lights, o3d.Light{kind = .Directional, color = {1, 0.95, 0.85}, intensity = 2.6, position = {2, 4, 3}})
				o3d.gltf_draw(&scene, &model, anim = 0, time = 0.65, morphs = {{name = "Flare", weight = 0.8}})
				pixels = o3d.software_render(&sw, &scene, &geos, nil, W, H, nil)
			}
			samples_us[i] = time.duration_microseconds(time.tick_since(t0))
		}
		slice.sort(samples_us)
		fmt.printf(
			"%-28s  %dx%-4d  p50=%7.1f us  p95=%7.1f us  p99=%7.1f us  max=%7.1f us  digest=%016x\n",
			"small_skinned    (1T, 0-alloc)",
			W,
			H,
			samples_us[ITERS / 2],
			samples_us[(ITERS * 95) / 100],
			samples_us[(ITERS * 99) / 100],
			samples_us[ITERS - 1],
			fnv1a64(pixels),
		)
	}

	{
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)

		sphere_id := o3d.sphere(&geos, 0.2, 16, 12)
		helix_pts := [8]o3d.Vec3{{-1, -0.4, 0}, {-0.6, -0.1, 0.5}, {-0.2, 0.2, 0.7}, {0.2, 0.5, 0.5}, {0.6, 0.8, 0}, {0.8, 1.0, -0.4}, {0.4, 1.2, -0.6}, {0, 1.3, -0.2}}
		line_id := o3d.polyline(&geos, helix_pts[:])
		wire_id := o3d.wireframe(&geos, o3d.box(&geos, 0.8, 0.8, 0.8))
		pt_id := o3d.points(&geos, helix_pts[:])

		inst_mat := o3d.MATERIAL_DEFAULT
		inst_mat.color, inst_mat.roughness = {1, 1, 1}, 0.35
		line_mat := o3d.MATERIAL_DEFAULT
		line_mat.color, line_mat.size, line_mat.flags = {1, 0.8, 0.2}, 0.04, {.Basic}
		wire_mat := o3d.MATERIAL_DEFAULT
		wire_mat.color, wire_mat.size, wire_mat.flags = {0.3, 0.85, 1}, 3.0, {.Basic, .No_Size_Attenuation}
		pt_mat := o3d.MATERIAL_DEFAULT
		pt_mat.color, pt_mat.size, pt_mat.flags = {1, 0.4, 0.7}, 0.08, {.Basic}
		insts := [4]o3d.Instance {
			{transform = o3d.compose({-0.9, 0, 0}), color = {1, 0.3, 0.3}, has_color = true},
			{transform = o3d.compose({-0.3, 0.3, 0}), color = {0.3, 1, 0.3}, has_color = true},
			{transform = o3d.compose({ 0.3, -0.2, 0}), color = {0.3, 0.5, 1}, has_color = true},
			{transform = o3d.compose({ 0.9, 0.2, 0}), color = {1, 0.9, 0.3}, has_color = true},
		}

		o3d.scene_clear(&scene)
		scene.camera = {position = {2.0, 1.6, 3.6}, target = {0, 0.2, 0}, fov = 45, near = 0.1, far = 30}
		scene.tone_mapping = .AgX
		scene.tone_mapping_exposure = 1.1
		scene.fog = {kind = .Linear, color = {0.08, 0.1, 0.14}, near = 2.5, far = 10.0}
		append(&scene.lights, o3d.Light{kind = .Spot, color = {1, 0.95, 0.85}, intensity = 20, position = {2, 4, 3}, target = {0, 0.2, 0}, angle = math.PI / 3, penumbra = 0.3})
		append(&scene.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.35})
		append(&scene.draws, o3d.Draw{sphere_id, o3d.compose(), inst_mat})
		o3d.scene_set_draw_instances(&scene, 0, o3d.scene_instances(&scene, insts[:]))
		append(&scene.draws, o3d.Draw{line_id, o3d.compose(), line_mat})
		append(&scene.draws, o3d.Draw{wire_id, o3d.compose({-0.6, 0.4, 0.2}), wire_mat})
		append(&scene.draws, o3d.Draw{pt_id, o3d.compose(), pt_mat})

		run_case("small_manim      (1T, 0-alloc)", &sw, &scene, &geos, nil, 1, W, H, WARMUP, ITERS)
	}

	{
		shaders: o3d.Shaders
		defer o3d.shaders_destroy(&shaders)
		wave_id, werrs := o3d.shader(&shaders, WAVE_DESC)
		assert(wave_id != 0 && len(werrs) == 0)
		wave_sp := add_sparse_shader(&shaders, WAVE_VERT_SPARSE, WAVE_FRAG_SPARSE, size_of(Wave_Params))
		pulse_id, perrs := o3d.shader(&shaders, PULSE_DESC)
		assert(pulse_id != 0 && len(perrs) == 0)
		pulse_sp := add_sparse_shader(&shaders, PULSE_VERT_SPARSE, PULSE_FRAG_SPARSE, size_of(Pulse_Params))

		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)

		sph := o3d.sphere(&geos, 0.9, 48, 24)
		o3d.scene_clear(&scene)
		wp := o3d.scene_params(&scene, Wave_Params{time = 1.25, amount = 0.08, color = {0.25, 0.72, 0.95}})
		scene.camera = {position = {2.5, 2, 5}, target = {0, 0.5, 0}, fov = 45, near = 0.1, far = 50}
		wm := o3d.MATERIAL_DEFAULT
		wm.shader = wave_id
		wm.params = wp
		append(&scene.draws, o3d.Draw{sph, o3d.compose({0, 0.5, 0}), wm})
		d_wave := run_case("small_custom_wave (1T,0-alloc)", &sw, &scene, &geos, nil, 1, W, H, WARMUP, ITERS, &shaders)

		scene.draws.material[0].shader = wave_sp
		d_wave_sp := run_case("small_custom_wave_sparse", &sw, &scene, &geos, nil, 1, W, H, WARMUP, ITERS, &shaders)
		assert(d_wave == d_wave_sp, "wave full vs sparse digest mismatch")

		o3d.scene_clear(&scene)
		scene.camera = {position = {0, 0, 2}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 50}
		pm := o3d.MATERIAL_DEFAULT
		pm.shader = pulse_id
		pm.params = o3d.scene_params(&scene, Pulse_Params{time = 1.75, color = {0.95, 0.35, 0.55}})
		append(&scene.draws, o3d.Draw{o3d.plane(&geos, 4.0, 3.0), o3d.compose({0, 0, 0}), pm})
		d_pulse := run_case("small_custom_pulse(1T,0-alloc)", &sw, &scene, &geos, nil, 1, W, H, WARMUP, ITERS, &shaders)

		scene.draws.material[0].shader = pulse_sp
		d_pulse_sp := run_case("small_custom_pulse_sparse", &sw, &scene, &geos, nil, 1, W, H, WARMUP, ITERS, &shaders)
		assert(d_pulse == d_pulse_sp, "pulse full vs sparse digest mismatch")
	}

	if len(os.args) > 1 && os.args[1] == "--compile" {
		bench_compile_shader("pulse_4v_cpu", PULSE_DESC, {})
		bench_compile_shader("pulse_4v_spirv", PULSE_DESC, {.SPIRV})
		bench_compile_shader("pulse_4v_msl", PULSE_DESC, {.MSL})
		bench_compile_shader("pulse_4v_spirv_msl", PULSE_DESC, {.SPIRV, .MSL})
		bench_compile_shader("wave_8v_cpu", WAVE_DESC, {})
		bench_compile_shader("wave_8v_spirv", WAVE_DESC, {.SPIRV})
		bench_compile_shader("wave_8v_msl", WAVE_DESC, {.MSL})
		bench_compile_shader("wave_8v_spirv_msl", WAVE_DESC, {.SPIRV, .MSL})
	}
}

