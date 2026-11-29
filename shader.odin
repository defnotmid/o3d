package o3d

import "base:runtime"
import "core:fmt"
import "core:mem"
import "core:strings"

import "deps:oksl"

// Custom materials, three.js's ShaderMaterial: a vertex and a fragment
// shader in GLSL ES (three.js's GLSL 1 style with `attribute`, `varying`
// and `gl_FragColor`, or GLSL 3 with `in` / `out`), compiled once by oksl to
// SPIR-V and MSL for the GPU and to programs the software renderer runs,
// and referred to by id like geometry. Each stage gets three.js's prefix as
// an oksl prelude, made from the tables below: the built-in uniforms
// (`BUILTINS`), the vertex attributes (`VERTEX_ATTRIBUTES`) and the GLSL 1
// defines. A draw's uniforms are filled each frame: the built-ins at the
// offsets found when the shader was compiled, the material's own by name
// (`scene_uniforms`). The output is written as the shader leaves it (no
// colour conversion, as three.js's ShaderMaterial); a transparent material
// is blended over what is behind. The fragment prelude declares o3d's
// functions a shader calls (`Prelude_Function`): the scene's shadows, tone
// mapping, fog and output encoding.

// 0 is the standard material.
Shader_Id :: distinct u32

Shader_Stage :: enum u8 {
	Vertex,
	Fragment,
}

// The uniforms three.js declares for a ShaderMaterial, filled per draw;
// `fragment` ones are declared in both stages. Its instance's (modelMatrix,
// modelViewMatrix, normalMatrix, instanceColor and instanceId) come from
// the frame's instance rows instead (INSTANCE_PRELUDE).
Builtin :: enum u8 {
	Projection_Matrix,
	View_Matrix,
	Camera_Position,
	Is_Orthographic,
	// The draw's first row in the frame's Instance_Rows, and 1 in the
	// depth pass's tap toward the shutter's opening (the instances' models
	// then), else 0.
	Instance_Base,
	Opened,
	// `shadowAt`'s: the first shadow-casting light's view-projection, its
	// map's size, bias, normal bias and 1 (0: no light casts), and where
	// its light comes from (`Shadow.from`).
	Shadow_Matrix,
	Shadow_Params,
	Shadow_From,
	// `fogged`'s: the fog's linear colour; its kind (`Fog_Kind`), near, far
	// and density (`fog_terms`).
	Fog_Color,
	Fog_Params,
}

@(rodata)
BUILTINS := [Builtin]struct {
	name, type: string,
	fragment:   bool,
	// Declared only for these functions (none: always).
	functions:  bit_set[Prelude_Function],
} {
	.Projection_Matrix = {"projectionMatrix", "mat4", false, {}},
	.View_Matrix       = {"viewMatrix", "mat4", true, {}},
	.Camera_Position   = {"cameraPosition", "vec3", true, {}},
	.Is_Orthographic   = {"isOrthographic", "bool", true, {}},
	.Instance_Base     = {"o3dInstanceBase", "uint", false, {}},
	.Opened            = {"o3dOpened", "float", false, {}},
	.Shadow_Matrix     = {"o3dShadowMatrix", "mat4", true, {.Shadow_At}},
	.Shadow_Params     = {"o3dShadowParams", "vec4", true, {.Shadow_At}},
	.Shadow_From       = {"o3dShadowFrom", "vec4", true, {.Shadow_At}},
	.Fog_Color         = {"o3dFogColor", "vec3", true, {.Fogged}},
	.Fog_Params        = {"o3dFogParams", "vec4", true, {.Fogged}},
}

// The functions the fragment prelude declares for a shader that calls them
// (its source names them), with the built-ins they read, so a
// ShaderMaterial can finish its colour as the standard material does:
//
//	gl_FragColor = linearToOutputTexel(vec4(fogged(toneMapping(c), worldPosition), a));
//
// A ShaderMaterial writes light, as three.js's does into its
// EffectComposer's render target: the frame is tone mapped and encoded
// after, whole, so `toneMapping` and `linearToOutputTexel` are as is (kept
// for three.js's sources). three.js's names where it has the function.
Prelude_Function :: enum u8 {
	// `float shadowAt(vec3 worldPosition, vec3 worldNormal)` (SHADOW_PRELUDE).
	Shadow_At,
	// `vec3 toneMapping(vec3 color)`: as is (the frame's tone mapping comes
	// after).
	Tone_Mapping,
	// `vec3 fogged(vec3 color, vec3 worldPosition)`: towards the scene's
	// fog's colour by the distance from the camera, linear.
	Fogged,
	// `vec4 linearToOutputTexel(vec4 value)`: as is (light; the frame is
	// encoded after).
	Linear_To_Output,
	// `vec4 sRGBTransferEOTF(vec4 value)`: a display (sRGB) colour as light,
	// alpha as is: what a colour picked by eye is, to write it.
	Srgb_To_Linear,
}

@(rodata)
PRELUDE_FUNCTIONS := [Prelude_Function]struct {
	name, glsl: string,
} {
	.Shadow_At        = {"shadowAt", SHADOW_PRELUDE},
	.Tone_Mapping     = {"toneMapping", TONE_PRELUDE},
	.Fogged           = {"fogged", FOG_PRELUDE},
	.Linear_To_Output = {"linearToOutputTexel", OUTPUT_PRELUDE},
	.Srgb_To_Linear   = {"sRGBTransferEOTF", SRGB_PRELUDE},
}

// The shadow map's sampler `shadowAt` reads (a channel of its own).
SHADOW_SAMPLER :: "o3dShadowMap"

// A fragment shader that calls `shadowAt(worldPosition, worldNormal)` gets
// it: how lit the point is by the first shadow-casting light, 0 to 1, as
// the standard material's shadows (shadow_factor: the normal bias, the
// bias, three.js's PCF over 4 x 4 texels), so a ShaderMaterial receives
// shadows (three.js's getShadow with lights: true). Its map takes the
// first sampler channel; `shader_map` finds the shader's own by name.
@(private = "file")
SHADOW_PRELUDE :: `uniform sampler2D o3dShadowMap;
float shadowAt(vec3 worldPosition, vec3 worldNormal) {
	if (o3dShadowParams.w == 0.0) {
		return 1.0;
	}
	vec3 p = worldPosition + normalize(worldNormal) * o3dShadowParams.z;
	vec3 toward = o3dShadowFrom.xyz - p * o3dShadowFrom.w;
	p -= (dot(toward, toward) > 0.0 ? normalize(toward) : vec3(0.0)) * o3dShadowParams.y;
	vec4 c = o3dShadowMatrix * vec4(p, 1.0);
	if (c.w <= 1e-6) {
		return 1.0;
	}
	float u = c.x / c.w * 0.5 + 0.5;
	float v = 0.5 - c.y / c.w * 0.5;
	float z = c.z / c.w;
	if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 || z < 0.0 || z > 1.0) {
		return 1.0;
	}
	float size = o3dShadowParams.x;
	float s = u * size - 0.5;
	float t = v * size - 0.5;
	float x0 = floor(s);
	float y0 = floor(t);
	float fx = s - x0;
	float fy = t - y0;
	float lit = 0.0;
	for (int j = 0; j < 4; j++) {
		float row = clamp(y0 - 1.0 + float(j), 0.0, size - 1.0);
		float wy = j == 0 ? 1.0 - fy : (j == 3 ? fy : 1.0);
		float acc = 0.0;
		for (int i = 0; i < 4; i++) {
			float col = clamp(x0 - 1.0 + float(i), 0.0, size - 1.0);
			float wx = i == 0 ? 1.0 - fx : (i == 3 ? fx : 1.0);
			// The texel's centre, rows from the top (the macro flips v).
			float d = textureLod(o3dShadowMap, vec2((col + 0.5) / size, 1.0 - (row + 0.5) / size), 0.0).r;
			acc += wx * (z >= d ? 1.0 : 0.0);
		}
		lit += wy * acc;
	}
	return lit / 9.0;
}
`

// A render target's (three.js's): the frame's tone mapping comes after.
@(private = "file")
TONE_PRELUDE :: `vec3 toneMapping(vec3 color) {
	return color;
}
`

// The scene's fog as shaders/o3d.frag applies it, the terms resolved
// (fog_terms).
@(private = "file")
FOG_PRELUDE :: `vec3 fogged(vec3 color, vec3 worldPosition) {
	float dist = length(worldPosition - cameraPosition);
	float f = 0.0;
	if (o3dFogParams.x == 1.0) {
		f = clamp((dist - o3dFogParams.y) / max(o3dFogParams.z - o3dFogParams.y, 1e-6), 0.0, 1.0);
	} else if (o3dFogParams.x == 2.0) {
		float d = o3dFogParams.w * dist;
		f = clamp(1.0 - exp(-d * d), 0.0, 1.0);
	}
	return mix(color, o3dFogColor, f);
}
`

// A render target's (three.js's, linear): the frame is encoded after.
@(private = "file")
OUTPUT_PRELUDE :: `vec4 linearToOutputTexel(vec4 value) {
	return value;
}
`

// three.js's, the sRGB curve exactly.
@(private = "file")
SRGB_PRELUDE :: `vec4 sRGBTransferEOTF(vec4 value) {
	return vec4(mix(pow(value.rgb * 0.9478672986 + vec3(0.0521327014), vec3(2.4)), value.rgb * 0.0773993808, vec3(lessThanEqual(value.rgb, vec3(0.04045)))), value.a);
}
`

// The vertex attributes a shader may read, where they are in a `Vertex`.
Vertex_Attribute :: enum u8 {
	Position,
	Normal,
	Uv,
}

@(rodata)
VERTEX_ATTRIBUTES := [Vertex_Attribute]struct {
	name, type: string,
	offset:     uintptr,
	components: int,
} {
	.Position = {"position", "vec3", offset_of(Vertex, position), 3},
	.Normal   = {"normal", "vec3", offset_of(Vertex, normal), 3},
	.Uv       = {"uv", "vec2", offset_of(Vertex, uv), 2},
}

// Varying floats a shader may pass per vertex (15 vec4s and a bit, beyond
// what GLSL ES 3.0 guarantees).
MAX_VARYING_FLOATS :: 64

// What the software renderer keeps of a vertex stage's record at each
// corner of a triangle: the floats its fragment stage reads (by their
// offsets in the record, in order), `flat` those taken from the first
// corner as they are, the rest divided by w. The fragment reads them at
// their offsets in the record, where `quad_values` puts them back.
Corner_Floats :: struct {
	from:  [MAX_VARYING_FLOATS]u8,
	flat:  bit_set[0 ..< MAX_VARYING_FLOATS],
	count: int,
	// The kept floats by kind (their indices in `from`): interpolated, and
	// flat (the first corner's), for a pixel's to sweep each without a
	// test.
	smooth:       [MAX_VARYING_FLOATS]u8,
	flats:        [MAX_VARYING_FLOATS]u8,
	smooth_count: int,
	flat_count:   int,
}

// A pipeline's corner floats: its fragment stage's inputs (oksl lists the
// ones it reads, at their vertex outputs' offsets).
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

// A ShaderMaterial's textures: `Material.shader_maps`, one per oksl
// channel (its `uniform sampler2D`s in declaration order).
SHADER_MAPS :: oksl.CHANNEL_COUNT

// Why a shader cannot draw: oksl's diagnostics, or what o3d does not
// provide. Values (a code and its operands); text only at the edge
// (`shader_error_message`, `format_shader_errors`).
Shader_Error_Code :: enum u8 {
	None,
	// oksl's diagnostic (`compile`: its position, code and operands).
	Compile,
	// The vertex stage samples a texture (`name`: the sampler).
	Vertex_Sampler,
	// A vertex attribute o3d does not provide (`name`).
	Unknown_Attribute,
	// The fragment stage writes no colour.
	No_Colour,
	// `n` varying floats, more than `m` (MAX_VARYING_FLOATS).
	Too_Many_Varyings,
}

Shader_Error :: struct {
	code:    Shader_Error_Code,
	stage:   Shader_Stage,
	compile: oksl.Error,
	name:    string,
	n, m:    i64,
}

// A shader error's text, without its stage and position.
shader_error_message :: proc(e: Shader_Error, allocator := context.allocator) -> string {
	switch e.code {
	case .None:
		return ""
	case .Compile:
		return oksl.error_message(e.compile, allocator)
	case .Vertex_Sampler:
		return fmt.aprintf("sampler %s: o3d samples textures in fragment shaders only", e.name, allocator = allocator)
	case .Unknown_Attribute:
		return fmt.aprintf("attribute %s is not one o3d provides (position, normal, uv)", e.name, allocator = allocator)
	case .No_Colour:
		return fmt.aprintf("the shader writes no colour", allocator = allocator)
	case .Too_Many_Varyings:
		return fmt.aprintf("%d varying floats, more than o3d's %d", e.n, e.m, allocator = allocator)
	}
	return ""
}

// "Stage:line:col: message" lines (o3d's own: "Stage: message"), for printing.
format_shader_errors :: proc(errors: []Shader_Error, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	for e in errors {
		if e.code == .Compile {
			strings.write_string(&b, oksl.format_errors({e.compile}, context.temp_allocator))
			continue
		}
		fmt.sbprintf(&b, "%v: %s\n", e.stage, shader_error_message(e, context.temp_allocator))
	}
	return strings.to_string(b)
}

// A compiled shader and what its stages read, found once.
Shader :: struct {
	// Kept when it failed too: `errors`' operands are its strings.
	pipeline:       ^oksl.Pipeline,
	// Why it cannot draw (none: it can).
	errors:         []Shader_Error,
	// Per stage, each built-in's offset in its uniform block (-1: unused).
	builtins:       [Shader_Stage][Builtin]i32,
	// Each attribute's location (-1: unused).
	attributes:     [Vertex_Attribute]i32,
	// The varyings: floats per vertex, and what a triangle's corners keep
	// of them.
	varying_floats: int,
	corners:        Corner_Floats,
	// `shadowAt`'s map's channel (-1: the shader does not call it).
	shadow_channel: i32,
	// The frame's depth pass (shaders/o3d_depth.frag's Velocity entry's
	// for a ShaderMaterial): its own vertex stage, run once more by a tap toward
	// where its position was at the shutter's opening (its uniforms then,
	// its position and normal then as twins), and DEPTH_FRAGMENT. Its
	// built-ins' offsets (each tap's `block_stride` on), its attributes'
	// and their twins' locations (-1: unused), where the tap's position is
	// among its varyings, and the fragment's frame uniforms' offsets.
	depth:            ^oksl.Pipeline,
	depth_corners:    Corner_Floats,
	depth_builtins:   [Builtin]i32,
	depth_attributes: [Vertex_Attribute]i32,
	depth_twins:      [2]i32,
	depth_frame:      [2]i32,
}

// The vertex stage's instance, after the built-ins and attributes: its
// row (o3d.Instance_Row, as o3d.vert reads it) and three.js's names for
// it. The shader's main runs inside o3d's, which first passes the
// instance's colour and index on to the fragment stage (when it reads
// them: INSTANCE_FRAGMENT). A view matrix is rigid (a camera's, or a
// mirror's), so the model-view's normal matrix is the view's turn times
// the model's normal matrix.
@(private = "file")
INSTANCE_PRELUDE :: `struct O3dInstanceRow {
	vec4 m0;
	vec4 m1;
	vec4 m2;
	vec4 m3;
	vec4 n0;
	vec4 n1;
	vec4 n2;
	vec4 o0;
	vec4 o1;
	vec4 o2;
	vec4 o3;
	vec4 tint;
	vec4 emissive;
};
layout(std430) readonly buffer Instance_Rows {
	O3dInstanceRow rows[];
} o3dInstanceRows;
O3dInstanceRow o3dRow() {
	return o3dInstanceRows.rows[o3dInstanceBase + uint(gl_InstanceID)];
}
mat4 o3dModel() {
	O3dInstanceRow r = o3dRow();
	return o3dOpened > 0.5 ? mat4(r.o0, r.o1, r.o2, r.o3) : mat4(r.m0, r.m1, r.m2, r.m3);
}
mat3 o3dNormalMatrix() {
	O3dInstanceRow r = o3dRow();
	return mat3(r.n0.xyz, r.n1.xyz, r.n2.xyz);
}
#define modelMatrix o3dModel()
#define modelViewMatrix (viewMatrix * o3dModel())
#define normalMatrix (mat3(viewMatrix) * o3dNormalMatrix())
#define instanceColor (o3dRow().tint.rgb)
#define instanceId (o3dRow().tint.w)
`

// The fragment stage's instance colour and index, from the vertex stage's
// main.
@(private = "file")
INSTANCE_FRAGMENT :: `flat in vec3 o3dInstanceColor;
flat in float o3dInstanceId;
#define instanceColor o3dInstanceColor
#define instanceId o3dInstanceId
`

// The depth pass's vertex prelude after the shader's (DEPTH_FRAGMENT's
// input, and the twins the tap reads), and its fragment: the depth, and
// the velocity and nearness as shaders/o3d_depth.frag writes them.
@(private = "file")
DEPTH_VERTEX_PRELUDE :: `out vec4 o3dOpenedPosition;
in vec3 o3dOpenPosition;
in vec3 o3dOpenNormal;
`

@(private = "file")
DEPTH_FRAGMENT :: `precision highp float;
in vec4 o3dOpenedPosition;
uniform vec4 o3dVelocityFrame;
uniform float o3dVelocityOrtho;
layout(location = 0) out float o3dDepth;
layout(location = 1) out vec2 o3dVelocity;
layout(location = 2) out float o3dNearness;
void main() {
	float z = gl_FragCoord.z;
	o3dDepth = z;
	vec3 o = o3dOpenedPosition.xyw;
	o3dVelocity = vec2(0.0);
	if (o.z > 1e-6) {
		vec2 ndc = o.xy / o.z;
		o3dVelocity = gl_FragCoord.xy - vec2((ndc.x * 0.5 + 0.5) * o3dVelocityFrame.x, (0.5 - ndc.y * 0.5) * o3dVelocityFrame.y);
	}
	float near = o3dVelocityFrame.z;
	float far = o3dVelocityFrame.w;
	float d = o3dVelocityOrtho > 0.5 ? far - z * (far - near) : near * far / (near + z * (far - near));
	o3dNearness = -log(d);
}
`

// The GPU code oksl compiles a shader to, beside the program the software
// renderer runs: SPIR-V for Vulkan, MSL for Metal, DXBC for Direct3D 12.
Shader_Format :: enum u8 {
	SPIRV,
	MSL,
	DXBC,
}
Shader_Formats :: bit_set[Shader_Format; u8]

// oksl's options for `formats`, `extra` beside.
shader_options :: proc "contextless" (formats: Shader_Formats, extra := oksl.Options{}) -> oksl.Options {
	o := extra
	o.no_spirv, o.no_msl, o.dxbc = .SPIRV not_in formats, .MSL not_in formats, .DXBC in formats
	return o
}

Shaders :: struct {
	generation: Generation, // of these contents, for the GPU's pipelines
	// The GPU code each ShaderMaterial compiles to (currently `sdlgpu.shader_formats`);
	// none when only the software renderer or `oplatgpu` draws. Set before the first shader.
	formats: Shader_Formats,
	list: [dynamic]Shader,
	keys: map[string]Shader_Id,
}

shaders_destroy :: proc(s: ^Shaders) {
	for &sh in s.list {
		oksl.destroy_pipeline(sh.pipeline)
		if sh.depth != nil {
			oksl.destroy_pipeline(sh.depth)
		}
		delete(sh.errors)
	}
	for k in s.keys {
		delete(k)
	}
	delete(s.list)
	delete(s.keys)
	s^ = {}
}

// The shader for these sources (`glsl3`: written in GLSL 3, three.js's
// `glslVersion: THREE.GLSL3`, declaring its own output), compiled the first
// time it is asked for. When it does not compile or reads what o3d does not
// provide, `errors` says why (values kept with the shader: oksl's
// diagnostics with their stage and position, or o3d's; text by
// `format_shader_errors`) and
// draws with it are left out, by both renderers; the id is the shader's
// either way, so a broken one never stands in as the standard material.
shader :: proc(s: ^Shaders, vertex, fragment: string, glsl3 := false) -> (id: Shader_Id, errors: []Shader_Error) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	key := shader_key(vertex, fragment, glsl3)
	if found, ok := s.keys[key]; ok {
		return found, s.list[found - 1].errors
	}
	generation_take(&s.generation)
	append(&s.list, make_shader(vertex, fragment, glsl3, s.formats))
	id = Shader_Id(len(s.list))
	s.keys[strings.clone(key)] = id
	return id, s.list[id - 1].errors
}

// The shader for these sources if `shader` has made it, compiled or not
// (`errors` says why not), without making it: only reads `s`, so a host
// may look up under a shared lock and make under an exclusive one.
shader_find :: proc(s: ^Shaders, vertex, fragment: string, glsl3 := false) -> (id: Shader_Id, errors: []Shader_Error, found: bool) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	id, found = s.keys[shader_key(vertex, fragment, glsl3)]
	if !found {
		return 0, nil, false
	}
	return id, s.list[id - 1].errors, true
}

@(private = "file")
shader_key :: proc(vertex, fragment: string, glsl3: bool) -> string {
	return strings.concatenate({vertex, "\x00", fragment, "\x01" if glsl3 else "\x00"}, context.temp_allocator)
}

// The compiled shader, or nil (no such id, or it failed).
shader_get :: proc "contextless" (s: ^Shaders, id: Shader_Id) -> ^Shader {
	if s == nil || id == 0 || int(id) > len(s.list) || len(s.list[id - 1].errors) > 0 {
		return nil
	}
	return &s.list[id - 1]
}

// The channel of the shader's `uniform sampler2D` named `name`: its index
// in `Material.shader_maps` (-1: no such sampler). Found once, kept.
shader_map :: proc "contextless" (s: ^Shaders, id: Shader_Id, name: string) -> int {
	sh := shader_get(s, id)
	if sh == nil || sh.pipeline == nil {
		return -1
	}
	for n, i in sh.pipeline.fragment.channel_names {
		if n == name && n != "" {
			return i
		}
	}
	return -1
}

shader_module :: proc "contextless" (sh: ^Shader, stage: Shader_Stage) -> ^oksl.Module {
	return sh.pipeline.vertex if stage == .Vertex else sh.pipeline.fragment
}

@(private = "file")
make_shader :: proc(vertex, fragment: string, glsl3: bool, formats: Shader_Formats) -> (sh: Shader) {
	functions: bit_set[Prelude_Function]
	for f in Prelude_Function {
		if strings.contains(fragment, PRELUDE_FUNCTIONS[f].name) {
			functions += {f}
		}
	}
	instance := strings.contains(fragment, "instanceColor") || strings.contains(fragment, "instanceId")
	p, errors, ok := oksl.compile_pipeline({vertex = vertex, fragment = fragment, vertex_prelude = prelude(.Vertex, glsl3, {}, instance), fragment_prelude = prelude(.Fragment, glsl3, functions, instance)}, shader_options(formats))
	sh.pipeline = p
	fail :: proc(sh: ^Shader, e: Shader_Error) {
		sh.errors = make([]Shader_Error, 1)
		sh.errors[0] = e
	}
	if !ok {
		sh.errors = make([]Shader_Error, len(errors))
		for e, i in errors {
			stage := Shader_Stage.Vertex if e.pos.src == .Vertex || e.pos.src == .Vertex_Prelude else .Fragment
			sh.errors[i] = {code = .Compile, stage = stage, compile = e}
		}
		return
	}
	sh.attributes = {.Position = -1, .Normal = -1, .Uv = -1}
	sh.shadow_channel = -1
	for n, i in p.fragment.channel_names {
		if n == SHADOW_SAMPLER {
			sh.shadow_channel = i32(i)
		}
	}
	for &offsets, stage in sh.builtins {
		m := shader_module(&sh, stage)
		if stage == .Vertex && m.num_samplers > 0 {
			fail(&sh, {code = .Vertex_Sampler, stage = .Vertex, name = m.channel_names[0]})
			return
		}
		for b in Builtin {
			offset, _, found := oksl.uniform_offset(m, BUILTINS[b].name)
			offsets[b] = i32(offset) if found else -1
		}
	}
	inputs: for v in p.vertex.stage_inputs {
		for a in Vertex_Attribute {
			if v.name == VERTEX_ATTRIBUTES[a].name {
				sh.attributes[a] = i32(v.location)
				continue inputs
			}
		}
		fail(&sh, {code = .Unknown_Attribute, stage = .Vertex, name = v.name})
		return
	}
	if len(p.fragment.stage_outputs) == 0 {
		fail(&sh, {code = .No_Colour, stage = .Fragment})
		return
	}
	sh.varying_floats = p.vertex.varying_floats
	if sh.varying_floats > MAX_VARYING_FLOATS {
		fail(&sh, {code = .Too_Many_Varyings, stage = .Vertex, n = i64(sh.varying_floats), m = MAX_VARYING_FLOATS})
		return
	}
	sh.corners = corner_floats(p)
	// The depth pass's: what compiled above compiles here too, with the tap.
	taps := []oksl.Tap{{position = "o3dOpenedPosition", attributes = {{"position", "o3dOpenPosition"}, {"normal", "o3dOpenNormal"}}}}
	vertex_prelude := strings.concatenate({prelude(.Vertex, glsl3, {}, false), DEPTH_VERTEX_PRELUDE}, context.temp_allocator)
	d, depth_errors, depth_ok := oksl.compile_pipeline({vertex = vertex, fragment = DEPTH_FRAGMENT, vertex_prelude = vertex_prelude}, shader_options(formats, {taps = taps}))
	sh.depth = d
	if !depth_ok {
		sh.errors = make([]Shader_Error, len(depth_errors))
		for e, i in depth_errors {
			sh.errors[i] = {code = .Compile, stage = .Vertex, compile = e}
		}
		return
	}
	sh.depth_corners = corner_floats(d)
	for b in Builtin {
		offset, _, found := oksl.uniform_offset(d.vertex, BUILTINS[b].name)
		sh.depth_builtins[b] = i32(offset) if found else -1
	}
	sh.depth_attributes, sh.depth_twins = {.Position = -1, .Normal = -1, .Uv = -1}, {-1, -1}
	for v in d.vertex.stage_inputs {
		switch v.name {
		case "o3dOpenPosition":
			sh.depth_twins[0] = i32(v.location)
		case "o3dOpenNormal":
			sh.depth_twins[1] = i32(v.location)
		case:
			for a in Vertex_Attribute {
				if v.name == VERTEX_ATTRIBUTES[a].name {
					sh.depth_attributes[a] = i32(v.location)
				}
			}
		}
	}
	for name, k in ([2]string{"o3dVelocityFrame", "o3dVelocityOrtho"}) {
		offset, _, found := oksl.uniform_offset(d.fragment, name)
		sh.depth_frame[k] = i32(offset) if found else -1
	}
	return
}

// three.js's prefix for a ShaderMaterial stage, with the functions the
// shader calls; `instance`: its fragment stage reads its instance's colour
// or index.
@(private = "file")
prelude :: proc(stage: Shader_Stage, glsl3: bool, functions: bit_set[Prelude_Function], instance: bool) -> string {
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, "precision highp float;\nprecision highp int;\n")
	if stage == .Vertex {
		strings.write_string(&b, "#define attribute in\n#define varying out\n")
	} else {
		strings.write_string(&b, "#define varying in\n")
		if !glsl3 {
			strings.write_string(&b, "layout(location = 0) out highp vec4 pc_fragColor;\n#define gl_FragColor pc_fragColor\n")
		}
	}
	strings.write_string(&b, "#define texture2D texture\n#define texture2DLodEXT textureLod\n#define texture2DProj textureProj\n")
	if stage == .Fragment {
		// three.js's uv runs up the image (flipY); o3d's images and the
		// GPU's sampling run down it.
		strings.write_string(&b, "#define texture(s, c) texture(s, vec2((c).x, 1.0 - (c).y))\n")
		strings.write_string(&b, "#define textureLod(s, c, l) textureLod(s, vec2((c).x, 1.0 - (c).y), l)\n")
		strings.write_string(&b, "#define texelFetch(s, p, l) texelFetch(s, ivec2((p).x, textureSize(s, l).y - 1 - (p).y), l)\n")
	}
	for row in BUILTINS {
		if (stage == .Vertex || row.fragment) && (row.functions == {} || row.functions & functions != {}) {
			fmt.sbprintf(&b, "uniform %s %s;\n", row.type, row.name)
		}
	}
	for f in functions {
		strings.write_string(&b, PRELUDE_FUNCTIONS[f].glsl)
	}
	if stage == .Vertex {
		for row in VERTEX_ATTRIBUTES {
			fmt.sbprintf(&b, "in %s %s;\n", row.type, row.name)
		}
		strings.write_string(&b, INSTANCE_PRELUDE)
		if instance {
			strings.write_string(&b, "flat out vec3 o3dInstanceColor;\nflat out float o3dInstanceId;\n")
		}
		strings.write_string(&b, "void o3dMain();\nvoid main() {\n")
		if instance {
			strings.write_string(&b, "\tO3dInstanceRow r = o3dRow();\n\to3dInstanceColor = r.tint.rgb;\n\to3dInstanceId = r.tint.w;\n")
		}
		strings.write_string(&b, "\to3dMain();\n}\n#define main o3dMain\n")
	} else if instance {
		strings.write_string(&b, INSTANCE_FRAGMENT)
	}
	return strings.to_string(b)
}

@(private = "file")
type_floats :: proc "contextless" (t: oksl.Type) -> int {
	return int(t.rows) * max(int(t.cols), 1)
}

// ---- uniforms per frame -----------------------------------------------------------------

// The frame's uniform blocks: per draw and stage, where its block starts in
// `bytes` (-1: no shader, or the stage reads no uniforms). The GPU pushes
// these bytes; the software renderer runs the programs on them.
Shader_Blocks :: struct {
	bytes: [dynamic]u8,
	at:    [dynamic][Shader_Stage]i32,
}

shader_blocks_destroy :: proc(b: ^Shader_Blocks) {
	delete(b.bytes)
	delete(b.at)
	b^ = {}
}

// Fills every custom draw's blocks: the built-ins its stages read (the
// first of the frame's `shadows` for `shadowAt`), then the material's
// uniforms by name. `rows` are the draws' instance rows
// (Expanded_Draws.draw_rows). `eye` (the camera's position when nil) is
// cameraPosition: the mirror's pass draws through its image.
shader_blocks :: proc(scene: ^Scene, shaders: ^Shaders, rows: []Instance_Range, view, proj: Mat4, shadows: []Shadow, out: ^Shader_Blocks, eye: Maybe(Vec3) = nil) {
	n := len(scene.draws)
	clear(&out.bytes)
	table_grow_non_zero(&out.at, n)
	materials := scene_materials(scene)
	for m, i in materials {
		out.at[i] = {.Vertex = -1, .Fragment = -1}
		sh := shader_get(shaders, m.shader)
		if sh == nil {
			continue
		}
		values := builtin_values(scene, rows[i].first, view, proj, eye.? or_else scene.camera.position, shadows)
		for stage in Shader_Stage {
			mod := shader_module(sh, stage)
			if mod.block_size == 0 {
				continue
			}
			at := len(out.bytes)
			table_grow(&out.bytes, at + mod.block_size)
			out.at[i][stage] = i32(at)
			write_builtins(out.bytes[at:], sh.builtins[stage], &values)
			write_uniforms(scene, mod, out.bytes[at:], m.uniforms)
		}
	}
}

// The frame's depth pass's blocks (Shader.depth's): the vertex stage's
// environment now, then at the shutter's opening (the instances' models
// and the camera then, each as now when it has none, and the uniforms
// given then over the ones now), and the fragment's frame (`width x
// height` through the scene's camera).
depth_blocks :: proc(scene: ^Scene, shaders: ^Shaders, rows: []Instance_Range, view, proj, opened_view, opened_proj: Mat4, width, height: int, shadows: []Shadow, out: ^Shader_Blocks) {
	n := len(scene.draws)
	clear(&out.bytes)
	table_grow_non_zero(&out.at, n)
	materials := scene_materials(scene)
	c := scene.camera
	opened_eye := (opened_camera(c) or_else c).position
	near := c.near if c.near > 0 else 0.1
	far := c.far if c.far > near else near * 1e4
	for m, i in materials {
		out.at[i] = {.Vertex = -1, .Fragment = -1}
		sh := shader_get(shaders, m.shader)
		if sh == nil || sh.depth == nil {
			continue
		}
		vm, fm := sh.depth.vertex, sh.depth.fragment
		if vm.block_size > 0 {
			at := len(out.bytes)
			table_grow(&out.bytes, at + vm.block_size)
			out.at[i][.Vertex] = i32(at)
			block := out.bytes[at:]
			now := builtin_values(scene, rows[i].first, view, proj, c.position, shadows)
			write_builtins(block, sh.depth_builtins, &now)
			write_uniforms(scene, vm, block, m.uniforms)
			then := builtin_values(scene, rows[i].first, opened_view, opened_proj, opened_eye, shadows)
			then.opened = 1
			for tap in 1 ..= vm.taps {
				env := block[tap * vm.block_stride:]
				write_builtins(env, sh.depth_builtins, &then)
				// Those given at the opening over the ones now.
				write_uniforms(scene, vm, env, m.uniforms)
				if r, ok := scene_draw_opened_uniforms(scene, i); ok {
					write_uniforms(scene, vm, env, r)
				}
			}
		}
		if fm.block_size > 0 {
			at := len(out.bytes)
			table_grow(&out.bytes, at + fm.block_size)
			out.at[i][.Fragment] = i32(at)
			if o := sh.depth_frame[0]; o >= 0 {
				put(out.bytes[at + int(o):], [4]f32{f32(width), f32(height), near, far})
			}
			if o := sh.depth_frame[1]; o >= 0 {
				put(out.bytes[at + int(o):], f32(1 if c.orthographic else 0))
			}
		}
	}
}

// What a draw's built-ins hold through a camera.
@(private = "file")
Builtin_Values :: struct {
	view, proj:        Mat4,
	eye:               Vec3,
	ortho:             bool,
	instance_base:     u32,
	opened:            f32,
	shadow:            Maybe(Shadow),
	fog_color:         Vec3,
	fog_params:        [4]f32,
}

@(private = "file")
builtin_values :: proc(scene: ^Scene, instance_base: u32, view, proj: Mat4, eye: Vec3, shadows: []Shadow) -> Builtin_Values {
	fog_near, fog_far, fog_density := fog_terms(scene.fog)
	return {
		view          = view,
		proj          = proj,
		eye           = eye,
		ortho         = scene.camera.orthographic,
		instance_base = instance_base,
		shadow        = shadows[0] if len(shadows) > 0 else nil,
		fog_color  = linear(scene.fog.color),
		fog_params = {f32(scene.fog.kind), fog_near, fog_far, fog_density},
	}
}

// The built-ins a stage reads (at `offsets`, -1: unread) into its block.
@(private = "file")
write_builtins :: proc(block: []u8, offsets: [Builtin]i32, v: ^Builtin_Values) {
	for offset, b in offsets {
		if offset < 0 {
			continue
		}
		dst := block[offset:]
		switch b {
		case .Projection_Matrix:
			put(dst, v.proj)
		case .View_Matrix:
			put(dst, v.view)
		case .Camera_Position:
			put(dst, v.eye)
		case .Is_Orthographic:
			put(dst, u32(1 if v.ortho else 0))
		case .Instance_Base:
			put(dst, v.instance_base)
		case .Opened:
			put(dst, v.opened)
		case .Shadow_Matrix:
			sh, ok := v.shadow.?
			put(dst, sh.view_proj if ok else Mat4{})
		case .Shadow_Params:
			sh, ok := v.shadow.?
			put(dst, [4]f32{f32(sh.size), sh.bias, sh.normal_bias, 1} if ok else [4]f32{})
		case .Shadow_From:
			sh, ok := v.shadow.?
			put(dst, sh.from if ok else Vec4{})
		case .Fog_Color:
			put(dst, v.fog_color)
		case .Fog_Params:
			put(dst, v.fog_params)
		}
	}
}

// A material's uniforms (`r`, from `scene_uniforms`) by name into a block.
@(private = "file")
write_uniforms :: proc(scene: ^Scene, m: ^oksl.Module, block: []u8, r: Uniform_Range) {
	for u in scene.uniforms[r.first:][:r.count] {
		write_uniform(m, block, u.name, scene.uniform_floats[u.first:][:u.count])
	}
}

@(private = "file")
put :: #force_inline proc(dst: []u8, value: $T) {
	value := value
	mem.copy(raw_data(dst), &value, size_of(T))
}

// A uniform's components by name; an array takes its elements in order.
// Names the stage does not read are skipped.
@(private = "file")
write_uniform :: proc(m: ^oksl.Module, block: []u8, name: string, values: []f32) {
	for info in m.uniforms {
		if info.name != name {
			continue
		}
		if info.count == 0 {
			oksl.set_uniform(m, block, name, values)
			return
		}
		elem := info.type
		elem.array = 0
		per := type_floats(elem)
		for e in 0 ..< min(int(info.count), len(values) / max(per, 1)) {
			oksl.set_uniform(m, block, name, values[e * per:][:per], e)
		}
		return
	}
}
