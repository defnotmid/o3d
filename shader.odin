package o3d

// Custom materials: a single GLSL ES 3.0 authoring model (`Shader_Desc`)
// compiled eagerly via oksl (`Layout.Oplat`) into 4 or 8 push-block pipeline
// variants (`Main`, `Mirror`, plus `Shadow` and `Velocity` when `position` is
// given) for both `oplatgpu` and the CPU software renderer.
//
// Shaders expose `Vertex_In` / `Vertex_Out` in `position(v, p)` (called twice
// in the `Velocity` pass for shutter-open motion) and `Surface_In` in
// `surface(s, p)`, returning straight linear RGBA. Per-draw parameters are
// packed into raw Odin-layout bytes (`Param_Range`, `scene_params` /
// `scene_pack_params`).

import "base:runtime"
import "core:fmt"
import "core:reflect"
import "core:slice"
import "core:strings"

import "deps:oksl"

// 0 is the standard built-in material.
Shader_Id :: distinct u32

Shader_Stage :: enum u8 {
	Vertex,
	Fragment,
}

Shader_Pass :: enum u8 {
	Main,
	Mirror,
	Shadow,
	Velocity,
}

Shader_Section :: enum u8 {
	Params,
	Varyings,
	Position,
	Surface,
	Textures,
}

// Varying floats a shader may pass per vertex (16 vec4s).
MAX_VARYING_FLOATS :: 64

// Maximum custom fragment textures per shader (`Material.shader_maps`).
SHADER_MAPS :: oksl.CHANNEL_COUNT

// Custom material source strings (GLSL ES 3.0).
Shader_Desc :: struct {
	params:   string,   // GLSL struct body fields of `Params` (empty -> 0 parameter bytes)
	varyings: string,   // optional shared declarations (`varying vec3 v_view; flat varying int v_face;`)
	textures: []string, // declared fragment texture names (max SHADER_MAPS = 16)
	position: string,   // optional: helpers + `Vertex_Out position(Vertex_In v, Params p)`
	surface:  string,   // required: helpers + `vec4 surface(Surface_In s, Params p)`
}

// Reflected field of `Params` under Odin layout.
Param_Field :: struct {
	name:   string,
	type:   oksl.Type,
	offset: int,
	size:   int,
	count:  int, // 0 for non-arrays, > 0 for fixed arrays
	stride: int, // array element stride (Odin layout)
}

// Byte slice in `Scene.param_bytes` (16-byte aligned offset).
Param_Range :: struct {
	offset: u32,
	size:   u32,
}

// Named parameter value for dynamic hosts / tests (`scene_pack_params`).
Param :: struct {
	name:  string,
	value: []f32, // column-major floats; int/uint converted per field type
}

// What the software renderer keeps of a vertex stage's record at each
// corner of a triangle: the floats its fragment stage reads (by their
// offsets in the record, in order), `flat` those taken from the first
// corner as they are, the rest divided by w.
Corner_Floats :: struct {
	from:         [MAX_VARYING_FLOATS]u8,
	flat:         bit_set[0 ..< MAX_VARYING_FLOATS],
	count:        int,
	smooth:       [MAX_VARYING_FLOATS]u8,
	flats:        [MAX_VARYING_FLOATS]u8,
	smooth_count: int,
	flat_count:   int,
}

// A pipeline's corner floats: its fragment stage's inputs.
corner_floats :: proc "contextless" (p: ^oksl.Pipeline) -> (c: Corner_Floats) {
	for in_ in p.fragment.stage_inputs {
		for k in 0 ..< type_floats(in_.type) * max(int(in_.type.array), 1) {
			if in_.flat {
				c.flat += {c.count}
				c.flats[c.flat_count] = u8(c.count)
				c.flat_count += 1
			} else {
				c.smooth[c.smooth_count] = u8(c.count)
				c.smooth_count += 1
			}
			c.from[c.count] = u8(in_.offset + k)
			c.count += 1
		}
	}
	return
}

@(private = "file")
type_floats :: proc "contextless" (t: oksl.Type) -> int {
	return int(t.rows) * max(int(t.cols), 1)
}

Shader_Error_Code :: enum u8 {
	None,
	Compile,
	Missing_Surface,
	Bad_Position_Signature,
	Bad_Surface_Signature,
	Reserved_Main,
	Reserved_Name,
	Varyings_Without_Position,
	Varyings_Missing_Keyword,
	Too_Many_Textures,
	Bad_Texture_Name,
	Too_Many_Varyings,
	Bad_Params,
	Push_Layout,
}

Shader_Error :: struct {
	code:    Shader_Error_Code,
	stage:   Shader_Stage,
	section: Shader_Section,
	line:    int,
	col:     int,
	compile: oksl.Error,
	name:    string,
	n, m:    i64,
}

// A shader error's text, without its stage/section and position.
shader_error_message :: proc(e: Shader_Error, allocator := context.allocator) -> string {
	switch e.code {
	case .None:
		return ""
	case .Compile:
		return oksl.error_message(e.compile, allocator)
	case .Missing_Surface:
		return fmt.aprintf("custom shader requires `vec4 surface(Surface_In s, Params p)`", allocator = allocator)
	case .Bad_Position_Signature:
		return fmt.aprintf("vertex hook expects `Vertex_Out position(Vertex_In v, Params p)`", allocator = allocator)
	case .Bad_Surface_Signature:
		return fmt.aprintf("fragment hook expects `vec4 surface(Surface_In s, Params p)`", allocator = allocator)
	case .Reserved_Main:
		return fmt.aprintf("`main` is reserved; define `position` and `surface` instead", allocator = allocator)
	case .Reserved_Name:
		return fmt.aprintf("`%s` is reserved by o3d", e.name, allocator = allocator)
	case .Varyings_Without_Position:
		return fmt.aprintf("`varyings` requires a `position` function", allocator = allocator)
	case .Varyings_Missing_Keyword:
		return fmt.aprintf("each declaration in `varyings` must include `varying`", allocator = allocator)
	case .Too_Many_Textures:
		return fmt.aprintf("%d textures, more than o3d's %d", e.n, e.m, allocator = allocator)
	case .Bad_Texture_Name:
		return fmt.aprintf("invalid or duplicate texture name %q", e.name, allocator = allocator)
	case .Too_Many_Varyings:
		return fmt.aprintf("%d varying floats, more than o3d's %d", e.n, e.m, allocator = allocator)
	case .Bad_Params:
		return fmt.aprintf("invalid type in `params` (bool, pointers, and handles are disallowed)", allocator = allocator)
	case .Push_Layout:
		return fmt.aprintf("push block layout mismatch: %s", strings.trim_space(e.name), allocator = allocator)
	}
	return ""
}

// Formatted error lines for printing.
format_shader_errors :: proc(errors: []Shader_Error, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	for e in errors {
		if e.code == .Compile {
			if e.line > 0 {
				fmt.sbprintf(&b, "%v:%d:%d: %s\n", e.section, e.line, max(e.col, 1), oksl.error_message(e.compile, context.temp_allocator))
			} else {
				fmt.sbprintf(&b, "%v: %s\n", e.section, oksl.error_message(e.compile, context.temp_allocator))
			}
			continue
		}
		if e.line > 0 {
			fmt.sbprintf(&b, "%v:%d: %s\n", e.section, e.line, shader_error_message(e, context.temp_allocator))
		} else {
			fmt.sbprintf(&b, "%v: %s\n", e.section, shader_error_message(e, context.temp_allocator))
		}
	}
	return strings.to_string(b)
}

// A compiled custom shader.
Shader :: struct {
	errors:         []Shader_Error,
	has_position:   bool,
	pipelines:      [Shader_Pass][2]^oksl.Pipeline, // [Main..Velocity][Mesh, Skinned]
	varying_floats: [Shader_Pass]int,
	corners:        [Shader_Pass]Corner_Floats,
	params:         []Param_Field,
	params_size:    int,
	textures:       []string,
	reads_shadow:   bool,
}

// The GPU code oksl compiles a shader to, beside the program the software
// renderer runs: SPIR-V for Vulkan, MSL for Metal.
Shader_Format :: enum u8 {
	SPIRV,
	MSL,
}
Shader_Formats :: bit_set[Shader_Format; u8]

// oksl's options for `formats`, `extra` beside.
shader_options :: proc "contextless" (formats: Shader_Formats, extra := oksl.Options{}) -> oksl.Options {
	o := extra
	o.no_spirv, o.no_msl = .SPIRV not_in formats, .MSL not_in formats
	return o
}

Shaders :: struct {
	generation: Generation, // of these contents, for the GPU's pipelines
	// Set before calling `o3d.shader()` (`oplatgpu.shader_formats(&g)` or `{}` for CPU only).
	formats:    Shader_Formats,
	list:       [dynamic]Shader,
	keys:       map[string]Shader_Id,
	arena_strs: [dynamic]string,
}

shaders_destroy :: proc(s: ^Shaders) {
	for &sh in s.list {
		for pass in Shader_Pass {
			for g in 0 ..< 2 {
				if sh.pipelines[pass][g] != nil {
					oksl.destroy_pipeline(sh.pipelines[pass][g])
				}
			}
		}
		delete(sh.errors)
		delete(sh.params)
		for t in sh.textures {
			delete(t)
		}
		delete(sh.textures)
	}
	for str in s.arena_strs {
		delete(str)
	}
	delete(s.arena_strs)
	for k in s.keys {
		delete(k)
	}
	delete(s.list)
	delete(s.keys)
	s^ = {}
}

// Compiles `desc` once (deduplicated) into 4 (without `position`) or 8 (with
// `position`) push-block pipelines for all geometries and passes. Broken
// shaders keep a cached non-zero `Shader_Id` with `shader_get(s, id) == nil`
// so draws referencing them are omitted cleanly.
shader :: proc(s: ^Shaders, desc: Shader_Desc) -> (id: Shader_Id, errors: []Shader_Error) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	key := shader_key(desc)
	if found, ok := s.keys[key]; ok {
		return found, s.list[found - 1].errors
	}
	generation_take(&s.generation)
	append(&s.list, make_shader(s, desc, s.formats))
	id = Shader_Id(len(s.list))
	s.keys[strings.clone(key)] = id
	return id, s.list[id - 1].errors
}

// Looks up a previously compiled shader by `desc` without mutating `s`
// (safe under a shared read lock).
shader_find :: proc(s: ^Shaders, desc: Shader_Desc) -> (id: Shader_Id, errors: []Shader_Error, found: bool) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	id, found = s.keys[shader_key(desc)]
	if !found {
		return 0, nil, false
	}
	return id, s.list[id - 1].errors, true
}

@(private = "file")
shader_key :: proc(desc: Shader_Desc) -> string {
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, desc.params)
	strings.write_byte(&b, 0)
	strings.write_string(&b, desc.varyings)
	strings.write_byte(&b, 0)
	for t, i in desc.textures {
		if i > 0 {
			strings.write_byte(&b, 2)
		}
		strings.write_string(&b, t)
	}
	strings.write_byte(&b, 0)
	strings.write_string(&b, desc.position)
	strings.write_byte(&b, 0)
	strings.write_string(&b, desc.surface)
	return strings.to_string(b)
}

// The compiled shader, or nil (no such id, or compilation failed).
shader_get :: proc "contextless" (s: ^Shaders, id: Shader_Id) -> ^Shader {
	if s == nil || id == 0 || int(id) > len(s.list) || len(s.list[id - 1].errors) > 0 {
		return nil
	}
	return &s.list[id - 1]
}

shader_params :: proc "contextless" (s: ^Shaders, id: Shader_Id) -> []Param_Field {
	sh := shader_get(s, id)
	return sh.params if sh != nil else nil
}

shader_params_size :: proc "contextless" (s: ^Shaders, id: Shader_Id) -> int {
	sh := shader_get(s, id)
	return sh.params_size if sh != nil else 0
}

shader_params_check :: proc(s: ^Shaders, id: Shader_Id, $T: typeid) -> bool {
	sh := shader_get(s, id)
	if sh == nil {
		return false
	}
	ti := type_info_of(T)
	if sh.params_size == 0 {
		return ti.size == 0
	}
	if ti.size != sh.params_size {
		return false
	}
	fields := reflect.struct_fields_zipped(T)
	if len(fields) != len(sh.params) {
		return false
	}
	for pf, i in sh.params {
		f := fields[i]
		if f.name != pf.name || int(f.offset) != pf.offset || f.type.size != pf.size {
			return false
		}
	}
	return true
}

shader_texture :: proc "contextless" (s: ^Shaders, id: Shader_Id, name: string) -> int {
	sh := shader_get(s, id)
	if sh == nil || name == "" {
		return -1
	}
	for t, i in sh.textures {
		if t == name {
			return i
		}
	}
	return -1
}

// Returns true when a custom material (`id != 0`) refers to a compiled
// shader and carries valid current (and optional opened) parameter ranges.
shader_draw_valid :: proc "contextless" (
	s: ^Shaders,
	id: Shader_Id,
	params: Param_Range,
	param_len: int,
	opened: Param_Range = {},
	has_opened := false,
) -> bool {
	sh := shader_get(s, id)
	if sh == nil || int(params.size) != sh.params_size {
		return false
	}
	if sh.params_size > 0 && (params.offset & 15 != 0 || int(params.offset) + int(params.size) > param_len) {
		return false
	}
	if has_opened {
		if int(opened.size) != sh.params_size {
			return false
		}
		if sh.params_size > 0 && (opened.offset & 15 != 0 || int(opened.offset) + int(opened.size) > param_len) {
			return false
		}
	}
	return true
}

// Packs named `values` into Odin-layout parameter bytes `dst` (matching
// `shader_params_size`). Unknown parameter names are ignored.
shader_pack_params :: proc(s: ^Shaders, id: Shader_Id, dst: []u8, values: ..Param) {
	sh := shader_get(s, id)
	if sh == nil || sh.params_size == 0 || len(dst) < sh.params_size {
		return
	}
	for v in values {
		for pf in sh.params {
			if pf.name != v.name {
				continue
			}
			comps := pf.size / 4
			n := min(len(v.value), comps)
			words := ([^]u32)(raw_data(dst[pf.offset:]))[:comps]
			switch pf.type.base {
			case .Float:
				fwords := ([^]f32)(raw_data(dst[pf.offset:]))[:comps]
				for k in 0 ..< n {
					fwords[k] = v.value[k]
				}
			case .Int:
				iwords := ([^]i32)(raw_data(dst[pf.offset:]))[:comps]
				for k in 0 ..< n {
					iwords[k] = i32(v.value[k])
				}
			case .Uint:
				for k in 0 ..< n {
					words[k] = u32(v.value[k])
				}
			case .Bool, .Struct, .Void, .Sampler, .Image, .Texture, .Sampler_Handle:
			}
		}
	}
}

@(private = "file")
VALID_BUILTIN_VARYINGS := [?]string{"v_world", "v_normal", "v_color", "v_instance_id", "v_instance_color", "v_uv", "v_uv1"}

@(private = "file")
is_reserved_varying :: proc(name: string) -> bool {
	if name == "v_opened" {
		return true
	}
	for bn in VALID_BUILTIN_VARYINGS {
		if name == bn {
			return true
		}
	}
	return false
}

@(private = "file")
is_valid_glsl_ident :: proc(name: string) -> bool {
	if len(name) == 0 || name == "_unused" || strings.has_prefix(name, "gl_") {
		return false
	}
	for r, i in name {
		alpha := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '_'
		digit := r >= '0' && r <= '9'
		if i == 0 && !alpha {
			return false
		}
		if !alpha && !digit {
			return false
		}
	}
	return true
}

@(private = "file")
write_custom_struct_and_push :: proc(b: ^strings.Builder, params: string, textures: []string) {
	has_params := strings.trim_space(params) != ""
	strings.write_string(b, "struct Params {\n#line 100001\n")
	if has_params {
		strings.write_string(b, params)
		strings.write_byte(b, '\n')
	}
	strings.write_string(b, "#line 200001\n")
	if !has_params {
		strings.write_string(b, "\tuint _unused;\n")
	}
	strings.write_string(b, "};\nstruct Custom_Textures {\n")
	if len(textures) == 0 {
		strings.write_string(b, "\tuint _unused;\n")
	} else {
		for t in textures {
			fmt.sbprintf(b, "\ttexture2D %s;\n", t)
		}
	}
	strings.write_string(b, `};
push O3d_Push {
	readonly Vertex* verts;
	readonly Skin_Vertex* skin;
	readonly Morph_Delta* deltas;
	readonly mat4* joints;
	readonly Instance_Row* rows;
	readonly Draw_Block* draw;
	readonly Material_Block* material;
	readonly Frame_Block* frame;
	readonly Sprite_Row* sprites;
	readonly uint* words;
	readonly Params* params;
	readonly Params* params_opened;
	readonly Custom_Textures* custom_textures;
};
`)
}

@(private = "file")
VERTEX_TYPES_GLSL :: `struct Vertex_In {
	vec3  position;
	vec3  normal;
	vec2  uv;
	vec2  uv1;
	vec4  color;
	uint  vertex_id;
	uint  instance_id;
	vec3  instance_color;
	mat4  model;
	mat3  normal_matrix;
	mat4  view;
	mat4  proj;
	mat4  view_proj;
	vec3  camera_pos;
	bool  orthographic;
};
struct Vertex_Out {
	vec3 position;
	vec3 normal;
	vec4 clip_position;
	bool use_clip;
};
Vertex_Out vertex_out(Vertex_In v) {
	return Vertex_Out(v.position, v.normal, vec4(0.0), false);
}
`

@(private = "file")
FRAGMENT_PRELUDE_GLSL :: `in vec3 v_world;
in vec3 v_normal;
in vec4 v_color;
flat in uint v_instance_id;
flat in vec3 v_instance_color;
in vec2 v_uv;
in vec2 v_uv1;
layout(location = 0) out vec4 o_light;
struct Surface_In {
	vec3  world_pos;
	vec3  normal;
	vec2  uv;
	vec2  uv1;
	vec4  color;
	bool  front_facing;
	vec4  frag_coord;
	uint  instance_id;
	vec3  instance_color;
	vec3  camera_pos;
	vec3  view_dir;
	mat4  view;
	mat4  proj;
	mat4  view_proj;
	bool  orthographic;
	vec2  resolution;
};
vec3 srgb_to_linear(vec3 c) {
	return linear_rgb(c);
}
vec4 srgb_to_linear(vec4 c) {
	return vec4(linear_rgb(c.rgb), c.a);
}
`

@(private = "file")
FRAGMENT_HELPERS_GLSL :: `#define tex(name) (custom_textures[0].name)
vec4 tex_sample(texture2D t, vec2 uv) {
	return texture(t, frame[0].map_sampler, vec2(uv.x, 1.0 - uv.y));
}
vec4 tex_sample_lod(texture2D t, vec2 uv, float lod) {
	return textureLod(t, frame[0].map_sampler, vec2(uv.x, 1.0 - uv.y), lod);
}
vec4 tex_sample_grad(texture2D t, vec2 uv, vec2 dx, vec2 dy) {
	return textureGrad(t, frame[0].map_sampler, vec2(uv.x, 1.0 - uv.y), vec2(dx.x, -dx.y), vec2(dy.x, -dy.y));
}
vec4 tex_fetch(texture2D t, ivec2 p, int lod) {
	return texelFetch(t, ivec2(p.x, textureSize(t, lod).y - 1 - p.y), lod);
}
ivec2 tex_size(texture2D t, int lod) {
	return textureSize(t, lod);
}
float o3d_shadow_factor(texture2D map, mat4 m, vec4 params, vec4 from, vec3 world, vec3 normal) {
	if (params.x <= 0.0) {
		return 1.0;
	}
	vec3 p = world + normal * params.z;
	vec3 toward = from.xyz - p * from.w;
	float len2 = dot(toward, toward);
	p -= (len2 > 0.0 ? toward * inversesqrt(len2) : vec3(0.0)) * params.y;
	vec4 c = m * vec4(p, 1.0);
	if (c.w <= 1e-6) {
		return 1.0;
	}
	float inv_w = 1.0 / c.w;
	float u = c.x * inv_w * 0.5 + 0.5;
	float v = 0.5 - c.y * inv_w * 0.5;
	float z = c.z * inv_w;
	if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 || z < 0.0 || z > 1.0) {
		return 1.0;
	}
	int size = int(params.x);
	float s = u * float(size) - 0.5;
	float t = v * float(size) - 0.5;
	float x0 = floor(s);
	float y0 = floor(t);
	float fx = s - x0;
	float fy = t - y0;
	float lit = 0.0;
	for (int j = 0; j < 4; j++) {
		int row = clamp(int(y0) - 1 + j, 0, size - 1);
		float wy = j == 0 ? 1.0 - fy : (j == 3 ? fy : 1.0);
		float acc = 0.0;
		for (int i = 0; i < 4; i++) {
			int col = clamp(int(x0) - 1 + i, 0, size - 1);
			float wx = i == 0 ? 1.0 - fx : (i == 3 ? fx : 1.0);
			float depth = textureLod(map, frame[0].nearest_sampler, (vec2(float(col), float(row)) + 0.5) / float(size), 0.0).r;
			acc += wx * (z >= depth ? 1.0 : 0.0);
		}
		lit += wy * acc;
	}
	return lit / 9.0;
}
float shadow_at(int index, vec3 world_pos, vec3 world_normal) {
	vec3 n = length(world_normal) > 0.0 ? normalize(world_normal) : vec3(0.0);
	switch (index) {
	case 0: return o3d_shadow_factor(frame[0].shadow_maps[0], frame[0].shadow_matrix[0], frame[0].shadow_params[0], frame[0].shadow_from[0], world_pos, n);
	case 1: return o3d_shadow_factor(frame[0].shadow_maps[1], frame[0].shadow_matrix[1], frame[0].shadow_params[1], frame[0].shadow_from[1], world_pos, n);
	case 2: return o3d_shadow_factor(frame[0].shadow_maps[2], frame[0].shadow_matrix[2], frame[0].shadow_params[2], frame[0].shadow_from[2], world_pos, n);
	case 3: return o3d_shadow_factor(frame[0].shadow_maps[3], frame[0].shadow_matrix[3], frame[0].shadow_params[3], frame[0].shadow_from[3], world_pos, n);
	}
	return 1.0;
}
float shadow_at(vec3 world_pos, vec3 world_normal) {
	vec3 n = length(world_normal) > 0.0 ? normalize(world_normal) : vec3(0.0);
	float m = 1.0;
	m *= o3d_shadow_factor(frame[0].shadow_maps[0], frame[0].shadow_matrix[0], frame[0].shadow_params[0], frame[0].shadow_from[0], world_pos, n);
	m *= o3d_shadow_factor(frame[0].shadow_maps[1], frame[0].shadow_matrix[1], frame[0].shadow_params[1], frame[0].shadow_from[1], world_pos, n);
	m *= o3d_shadow_factor(frame[0].shadow_maps[2], frame[0].shadow_matrix[2], frame[0].shadow_params[2], frame[0].shadow_from[2], world_pos, n);
	m *= o3d_shadow_factor(frame[0].shadow_maps[3], frame[0].shadow_matrix[3], frame[0].shadow_params[3], frame[0].shadow_from[3], world_pos, n);
	return m;
}
vec3 fogged(vec3 color, vec3 world_pos) {
	float f = 0.0;
	if (frame[0].fog.z > 0.0) {
		float d = frame[0].fog.z * length(world_pos - frame[0].eye.xyz);
		f = clamp(1.0 - exp(-d * d), 0.0, 1.0);
	} else if (frame[0].fog.y > frame[0].fog.x) {
		float dist = length(world_pos - frame[0].eye.xyz);
		f = clamp((dist - frame[0].fog.x) / max(frame[0].fog.y - frame[0].fog.x, 1e-6), 0.0, 1.0);
	}
	return mix(color, frame[0].fog_color.rgb, f);
}
`

@(private = "file")
MIRROR_RUN_HELPER_GLSL :: `vec4 o3d_mirror_run_of(vec3 world, vec4 color) {
	vec3 n = frame[0].clip_plane.xyz;
	float h = max(dot(n, world) + frame[0].clip_plane.w, 0.0);
	float below = -(dot(n, frame[0].eye.xyz) + frame[0].clip_plane.w);
	float run = length(world - frame[0].eye.xyz) * h / max(h + below, 1e-6);
	return vec4(run * color.a, color.a, 0.0, color.a);
}
`

@(private = "file")
compile_variant :: proc(s: ^Shaders, desc: Shader_Desc, pass: Shader_Pass, skinned: bool, formats: Shader_Formats) -> (p: ^oksl.Pipeline, raw_errs: []Shader_Error, ok: bool) {
	has_pos := strings.trim_space(desc.position) != ""

	vp := strings.builder_make(context.temp_allocator)
	strings.write_string(&vp, O3D_COMMON)
	fmt.sbprintf(&vp, "#define GEOMETRY %d\n", 1 if skinned else 0)
	vpass := 1 if pass == .Shadow else (2 if pass == .Velocity else 0)
	fmt.sbprintf(&vp, "#define PASS %d\n", vpass)
	strings.write_string(&vp, "#define CUSTOM_MATERIAL 1\n")
	if has_pos {
		strings.write_string(&vp, "#define CUSTOM_POSITION 1\n")
	}
	write_push_struct_decls(&vp)
	strings.write_string(&vp, VERTEX_TYPES_GLSL)

	vs := strings.builder_make(context.temp_allocator)
	write_custom_struct_and_push(&vs, desc.params, desc.textures)
	if strings.trim_space(desc.varyings) != "" {
		strings.write_string(&vs, "#define varying out\n#line 50001\n")
		strings.write_string(&vs, desc.varyings)
		strings.write_string(&vs, "\n#undef varying\n")
	}
	if has_pos {
		strings.write_string(&vs, "#line 1\n")
		strings.write_string(&vs, desc.position)
		strings.write_byte(&vs, '\n')
	}
	strings.write_string(&vs, "#line 300001\n")
	strings.write_string(&vs, VERTEX_PUSH_GLSL)

	fp := strings.builder_make(context.temp_allocator)
	strings.write_string(&fp, O3D_COMMON)
	write_push_struct_decls(&fp)
	if pass == .Main || pass == .Mirror {
		strings.write_string(&fp, FRAGMENT_PRELUDE_GLSL)
		if pass == .Mirror {
			strings.write_string(&fp, "layout(location = 1) out vec4 o_run;\n")
		}
	}

	fs := strings.builder_make(context.temp_allocator)
	write_custom_struct_and_push(&fs, desc.params, desc.textures)
	if pass == .Shadow || pass == .Velocity {
		fmt.sbprintf(&fs, "#define ENTRY %d\n#line 300001\n", 7 if pass == .Velocity else 6)
		strings.write_string(&fs, DEPTH_PUSH_GLSL)
	} else {
		strings.write_string(&fs, FRAGMENT_HELPERS_GLSL)
		if pass == .Mirror {
			strings.write_string(&fs, MIRROR_RUN_HELPER_GLSL)
		}
		if strings.trim_space(desc.varyings) != "" {
			strings.write_string(&fs, "#define varying in\n#line 50001\n")
			strings.write_string(&fs, desc.varyings)
			strings.write_string(&fs, "\n#undef varying\n")
		}
		strings.write_string(&fs, "#line 1\n")
		strings.write_string(&fs, desc.surface)
		strings.write_string(&fs, `
#line 300001
void main() {
	bool ortho = frame[0].camera.z != 0.0;
	vec3 view_dir = ortho
		? vec3(frame[0].view[0][2], frame[0].view[1][2], frame[0].view[2][2])
		: normalize(frame[0].eye.xyz - v_world);
	Surface_In sin_val = Surface_In(
		v_world, length(v_normal) > 0.0 ? normalize(v_normal) : vec3(0.0), v_uv, v_uv1, v_color,
		gl_FrontFacing, gl_FragCoord, v_instance_id, v_instance_color,
		frame[0].eye.xyz, view_dir,
		frame[0].view, frame[0].proj, frame[0].view_proj,
		ortho, frame[0].frame.xy
	);
	vec4 c = surface(sin_val, params[0]);
`)
		if pass == .Mirror {
			strings.write_string(&fs, `	if (dot(frame[0].clip_plane, vec4(v_world, 1.0)) < 0.0) {
		discard;
	}
`)
		}
		strings.write_string(&fs, `	if (draw[0].instance.z == 0u) {
		o_light = vec4(c.rgb, 1.0);
	} else {
		float a = clamp(c.a, 0.0, 1.0);
		o_light = vec4(c.rgb * a, a);
	}
`)
		if pass == .Mirror {
			strings.write_string(&fs, `	o_run = o3d_mirror_run_of(v_world, o_light);
`)
		}
		strings.write_string(&fs, "}\n")
	}

	cerrs: []oksl.Error
	p, cerrs, ok = oksl.compile_pipeline(
		{vertex = strings.to_string(vs), fragment = strings.to_string(fs), vertex_prelude = strings.to_string(vp), fragment_prelude = strings.to_string(fp)},
		shader_options(formats, {layout = .Oplat}),
	)
	if !ok {
		out := make([dynamic]Shader_Error, context.temp_allocator)
		for ce in cerrs {
			append(&out, remap_compile_error(s, ce, has_pos))
		}
		oksl.destroy_pipeline(p)
		return nil, dedup_errors(out[:]), false
	}
	bad := strings.builder_make(context.temp_allocator)
	push_check(p.vertex, Push, PUSH_STRUCTS[:], &bad)
	push_check(p.fragment, Push, PUSH_STRUCTS[:], &bad)
	if strings.builder_len(bad) > 0 {
		msg := strings.clone(strings.to_string(bad))
		append(&s.arena_strs, msg)
		oksl.destroy_pipeline(p)
		errs := make([]Shader_Error, 1, context.temp_allocator)
		errs[0] = {code = .Push_Layout, section = .Params, name = msg}
		return nil, errs, false
	}
	return p, nil, true
}

@(private = "file")
remap_compile_error :: proc(s: ^Shaders, ce: oksl.Error, has_pos: bool) -> Shader_Error {
	clone_err :: proc(s: ^Shaders, ce: oksl.Error) -> oksl.Error {
		out := ce
		if out.name != "" {
			out.name = strings.clone(out.name)
			append(&s.arena_strs, out.name)
		}
		if out.a != "" {
			out.a = strings.clone(out.a)
			append(&s.arena_strs, out.a)
		}
		if out.b != "" {
			out.b = strings.clone(out.b)
			append(&s.arena_strs, out.b)
		}
		if out.c != "" {
			out.c = strings.clone(out.c)
			append(&s.arena_strs, out.c)
		}
		return out
	}

	is_vertex := ce.pos.src == .Vertex || ce.pos.src == .Vertex_Prelude
	stage := Shader_Stage.Vertex if is_vertex else .Fragment
	line := ce.pos.line
	c := clone_err(s, ce)

	if line >= 300001 {
		if ce.name == "main" {
			return {code = .Reserved_Main, stage = stage, section = .Position if is_vertex else .Surface}
		}
		if ce.code == .Already_Declared || ce.code == .Already_Declared_At || ce.code == .Already_Defined_At {
			sec := Shader_Section.Varyings if is_reserved_varying(ce.name) else (.Position if is_vertex else .Surface)
			return {code = .Reserved_Name, stage = stage, section = sec, name = c.name}
		}
		if is_vertex && has_pos {
			return {code = .Bad_Position_Signature, stage = stage, section = .Position}
		}
		if ce.code == .Unknown_Function && ce.name == "surface" {
			return {code = .Missing_Surface, stage = stage, section = .Surface}
		}
		return {code = .Bad_Surface_Signature, stage = stage, section = .Surface}
	}
	if line >= 200001 {
		if ce.name == "params" || ce.name == "params_opened" || strings.contains(ce.a, "bool") || strings.contains(ce.name, "Params") {
			return {code = .Bad_Params, stage = stage, section = .Params}
		}
		return {code = .Compile, stage = stage, section = .Params, compile = c}
	}
	if line >= 100001 {
		c.pos.line = line - 100000
		return {code = .Compile, stage = stage, section = .Params, line = int(c.pos.line), col = int(ce.pos.col), compile = c}
	}
	if line >= 50001 {
		c.pos.line = line - 50000
		if (ce.code == .Already_Declared || ce.code == .Already_Declared_At) && is_reserved_varying(ce.name) {
			return {code = .Reserved_Name, stage = stage, section = .Varyings, line = int(c.pos.line), col = int(ce.pos.col), name = c.name}
		}
		return {code = .Compile, stage = stage, section = .Varyings, line = int(c.pos.line), col = int(ce.pos.col), compile = c}
	}
	return {code = .Compile, stage = stage, section = .Position if is_vertex else .Surface, line = int(line), col = int(ce.pos.col), compile = c}
}

@(private = "file")
dedup_errors :: proc(errs: []Shader_Error) -> []Shader_Error {
	out := make([dynamic]Shader_Error, context.temp_allocator)
	for e in errs {
		seen := false
		for prev in out {
			if prev.code == e.code && prev.section == e.section && prev.line == e.line && prev.col == e.col && prev.compile.code == e.compile.code && prev.name == e.name {
				seen = true
				break
			}
		}
		if !seen {
			append(&out, e)
		}
	}
	return out[:]
}

@(private = "file")
make_shader :: proc(s: ^Shaders, desc: Shader_Desc, formats: Shader_Formats) -> (sh: Shader) {
	fail_single :: proc(sh: ^Shader, err: Shader_Error) {
		sh.errors = make([]Shader_Error, 1)
		sh.errors[0] = err
	}
	if strings.trim_space(desc.surface) == "" {
		fail_single(&sh, {code = .Missing_Surface, stage = .Fragment, section = .Surface})
		return
	}
	has_pos := strings.trim_space(desc.position) != ""
	has_var := strings.trim_space(desc.varyings) != ""
	if has_var && !has_pos {
		fail_single(&sh, {code = .Varyings_Without_Position, stage = .Vertex, section = .Varyings})
		return
	}
	if len(desc.textures) > SHADER_MAPS {
		fail_single(&sh, {code = .Too_Many_Textures, stage = .Fragment, section = .Textures, n = i64(len(desc.textures)), m = SHADER_MAPS})
		return
	}
	for t, i in desc.textures {
		if !is_valid_glsl_ident(t) {
			name := strings.clone(t)
			append(&s.arena_strs, name)
			fail_single(&sh, {code = .Bad_Texture_Name, stage = .Fragment, section = .Textures, name = name})
			return
		}
		for j in 0 ..< i {
			if desc.textures[j] == t {
				name := strings.clone(t)
				append(&s.arena_strs, name)
				fail_single(&sh, {code = .Bad_Texture_Name, stage = .Fragment, section = .Textures, name = name})
				return
			}
		}
	}

	sh.has_position = has_pos
	main_p, errs, ok := compile_variant(s, desc, .Main, false, formats)
	if !ok {
		sh.errors = slice.clone(errs)
		return
	}
	sh.pipelines[.Main][0] = main_p
	sh.varying_floats[.Main] = main_p.vertex.varying_floats
	sh.corners[.Main] = corner_floats(main_p)

	if main_p.vertex.varying_floats > MAX_VARYING_FLOATS {
		fail_single(&sh, {code = .Too_Many_Varyings, stage = .Vertex, section = .Varyings, n = i64(main_p.vertex.varying_floats), m = MAX_VARYING_FLOATS})
		return
	}

	if has_var {
		extra_outputs := 0
		for out_ in main_p.vertex.stage_outputs {
			builtin := false
			for bn in VALID_BUILTIN_VARYINGS {
				if out_.name == bn {
					builtin = true
					break
				}
			}
			if !builtin {
				extra_outputs += 1
			}
		}
		if extra_outputs == 0 {
			fail_single(&sh, {code = .Varyings_Missing_Keyword, stage = .Vertex, section = .Varyings})
			return
		}
	}

	// Eagerly compile remaining variants: Mirror (mesh), Mesh/Skinned for all active passes.
	passes: [4]Shader_Pass = {.Main, .Mirror, .Shadow, .Velocity}
	n_passes := 4 if has_pos else 2
	for pass in passes[:n_passes] {
		for skinned in 0 ..< 2 {
			if pass == .Main && skinned == 0 {
				continue
			}
			vp, verrs, vok := compile_variant(s, desc, pass, skinned == 1, formats)
			if !vok {
				sh.errors = slice.clone(verrs)
				return
			}
			sh.pipelines[pass][skinned] = vp
			if skinned == 0 {
				sh.varying_floats[pass] = vp.vertex.varying_floats
				sh.corners[pass] = corner_floats(vp)
			}
		}
	}

	if strings.trim_space(desc.params) != "" {
		for st in main_p.fragment.structs {
			if st.name != "Params" {
				continue
			}
			sh.params_size = st.size
			fields := make([]Param_Field, len(st.fields))
			for f, i in st.fields {
				name := strings.clone(f.name)
				append(&s.arena_strs, name)
				fsize := oksl_type_size(f.type, main_p.fragment.structs)
				count := int(f.type.array)
				stride := fsize / count if count > 0 else 0
				fields[i] = {
					name   = name,
					type   = f.type,
					offset = f.offset,
					size   = fsize,
					count  = count,
					stride = stride,
				}
			}
			sh.params = fields
			break
		}
	}

	if len(desc.textures) > 0 {
		texs := make([]string, len(desc.textures))
		for t, i in desc.textures {
			texs[i] = strings.clone(t)
		}
		sh.textures = texs
	}

	// Detect whether fragment calls shadow_at() via oplat_channels reading Frame_Block.shadow_maps.
	sm_lo := i32(offset_of(Frame_Block, shadow_maps))
	sm_hi := sm_lo + i32(size_of([MAX_SHADOWS]Gpu_Texture))
	frame_ptr_off := i32(offset_of(Push, frame))
	for ch in main_p.fragment.program.oplat_channels {
		if ch.tex.ptr_offset == frame_ptr_off && ch.tex.offset >= sm_lo && ch.tex.offset < sm_hi {
			sh.reads_shadow = true
			break
		}
	}
	return
}
