package o3d

// o3d's own shading: shaders/o3d.vert, o3d.frag, o3d_depth.frag and the
// fullscreen passes, oksl GLSL (Layout.Oplat) compiled at load into push-block
// programs for both oplatgpu and the CPU software renderer.
//
// A variant's shape is fixed when it compiles: its entry (what the draw is
// and which pass draws it), its geometry (a mesh, skinned, or quads), the
// material's flags, each map's uv set and where each layer map is, and the
// frame's lights (each one's kind and shadow), shadow maps, environment and
// fog.

import "base:runtime"
import "core:fmt"
import "core:reflect"
import "core:strings"

import "deps:oksl"
import curves "deps:ocurves"

// shaders/o3d.frag reads an exact shape's words (its entry's fill rule,
// curve.odin's CURVE_EVEN_ODD) in this layout of ocurves'.
#assert(curves.FORMAT == 2, "ocurves' words have another layout than shaders/o3d.frag reads: use the ocurves this o3d's tag names")

// Both stages' helpers, ahead of their declarations.
@(private)
O3D_COMMON :: `precision highp float;
precision highp int;
const float PI = 3.14159265358979323846;
float srgb_to_linear(float c) {
	return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}
vec3 linear_rgb(vec3 c) {
	return vec3(srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b));
}
// A direction's equirectangular coordinates, top-down (v = 0 the first row).
vec2 equirect_uv(vec3 d) {
	float u = atan(d.z, d.x) * (0.5 / PI) + 0.5;
	float v = 0.5 - asin(clamp(d.y, -1.0, 1.0)) * (1.0 / PI);
	return vec2(u, v);
}
`

// The vertex stage's block: the pass's view-projection, the draw's
// active morph targets (bases into the deltas and weights, 4 a row; their
// count in morph_info.x), where a skinned draw's joints are in the frame's
// joint table (`joint_table`: x now, y at the shutter's opening), and its
// instances (x: its first row in the frame's Instance_Rows, the instance's
// gl_InstanceID past it; y: 1 when its triplanar maps project in its
// object's frame); the frame's depth pass with motion blur: the same at
// the shutter's opening.
Draw_Block :: struct {
	view_proj:            Mat4,
	morph_bases:          [2][4]u32,
	morph_weights:        [2][4]f32,
	morph_info:           [4]u32,
	skin:                 [4]u32,
	instance:             [4]u32,
	opened_view_proj:     Mat4,
	opened_morph_bases:   [2][4]u32,
	opened_morph_weights: [2][4]f32,
	opened_morph_info:    [4]u32,
}

// The fragment stage's block: the material's part, from its
// Shading_Material and its geometry.
Material_Block :: struct {
	color:           [4]f32, // linear base, opacity
	emissive:        [4]f32, // linear, times intensity
	surface:         [4]f32, // metalness, roughness, ao intensity, alpha cutoff
	uv_transforms:   [2 * len(Texture_Slot)][4]f32,
	triplanar:       [4]f32, // repeats per unit, the weights' power
	layers:          [4]f32, // f0, clear coat, its roughness, sheen roughness
	sheen:           [4]f32, // sheen colour (linear); w the material's environment intensity
	normal_scales:   [4]f32, // the normal map's x and y scale, the coat normal map's
	transmission:    [4]f32, // transmission, thickness (the model's units), ior
	attenuation:     [4]f32, // absorption per world unit
	particle:        [4]f32, // particles: fade distance before the frame's depth
	table:           [4]u32, // the geometry's table: an exact shape's curve sets, particles' rows
	// The push-block form's: each slot's map (a layer's the texture it is
	// in), the renderer's to fill.
	maps:            [Texture_Slot]Gpu_Texture,
}

// The fragment stage's block: the pass's part.
Frame_Block :: struct {
	eye:           [4]f32,
	view_proj:     Mat4, // glass's refraction
	frame:         [4]f32, // the pass's width and height
	camera:        [4]f32, // near, far, 1 when orthographic
	reflect:       [4]f32, // the reflection's last level, its focal (Mirror_View.focal)
	shadow_matrix: [MAX_SHADOWS]Mat4,
	shadow_params: [MAX_SHADOWS][4]f32, // map size, bias, normal bias
	shadow_from:   [MAX_SHADOWS][4]f32,
	env:           [4]f32, // intensity, the radiance's last level
	fog:           [4]f32, // near, far, density
	fog_color:     [4]f32, // linear
	clip_plane:    [4]f32, // the mirror's pass: what is behind it is left out
	// Per light: colour times intensity (w: a spot's cos outer), ground
	// (w: cos inner; a spot's axis), its direction or position, and
	// distance and decay.
	light_color:   [MAX_LIGHTS][4]f32,
	light_ground:  [MAX_LIGHTS][4]f32,
	light_vector:  [MAX_LIGHTS][4]f32,
	light_falloff: [MAX_LIGHTS][4]f32,
	// The push-block form's, the renderer's to fill: the environment's
	// maps, the shadow maps, the frame's depth (particles), the frame before
	// glass, the reflection's light and runs, and the samplers (SAMPLER_MAP
	// and the rest).
	env_radiance:    Gpu_Texture,
	env_irradiance:  Gpu_Texture,
	shadow_maps:     [MAX_SHADOWS]Gpu_Texture,
	scene_depth:     Gpu_Texture,
	snapshot:        Gpu_Texture,
	reflection:      Gpu_Texture,
	reflection_runs: Gpu_Texture,
	map_sampler:     Gpu_Sampler,
	env_sampler:     Gpu_Sampler,
	nearest_sampler: Gpu_Sampler,
	frame_sampler:   Gpu_Sampler,
	view:            Mat4,
	proj:            Mat4,
	opened_view:     Mat4,
	opened_proj:     Mat4,
	opened_eye:      [4]f32,
}

// What a draw is and which pass draws it (o3d.frag's ENTRY).
Program_Entry :: enum u8 {
	Main, // replaces what is behind it
	Cut, // masked, blended or added
	Mirror, // in the mirror's pass
	Sprite, // a particle quad
	Curves, // an exact shape
	Curves_Mirror, // an exact shape in the mirror's pass
	Shadow, // a shadow map's caster (o3d_depth.frag)
	Velocity, // in the frame's depth pass with motion blur (o3d_depth.frag)
}

// o3d.vert's GEOMETRY.
Program_Geometry :: enum u8 {
	Mesh,
	Skinned,
	Quads, // an exact shape's or particles' quads
}

// The frame's part of a variant's shape: its lights (kind + 1, 0 none;
// shadow slot + 1, 0 none), shadow maps, environment and fog.
Frame_Shape :: struct {
	lights:  [MAX_LIGHTS][2]u8,
	shadows: u8,
	env:     bool,
	env_hdr: bool,
	fog:     Fog_Kind,
}

Program_Key :: struct {
	flags:       Shading_Flags,
	uv_sets:     u32,
	layer_slots: u32,
	entry:       Program_Entry,
	geometry:    Program_Geometry,
	frame:       Frame_Shape,
}

// A compiled variant.
Program :: struct {
	key:      Program_Key,
	// nil: it failed (`errors`).
	pipeline: ^oksl.Pipeline,
	errors:   string,
	// What the software renderer's triangle corners keep of the vertex
	// stage's record.
	corners:  Corner_Floats,
}

// A renderer's variants, compiled the first time a draw needs one, and
// its fullscreen passes' programs (`pass_get`).
Programs :: struct {
	// The GPU code each program is compiled to (Shaders.formats): the GPU
	// renderer's one, none for the software renderer's.
	formats: Shader_Formats,
	list:    [dynamic]Program,
	keys:    map[Program_Key]i32,
	passes:  [Pass]Pass_Program,
}

programs_destroy :: proc(p: ^Programs) {
	for &x in p.list {
		if x.pipeline != nil {
			oksl.destroy_pipeline(x.pipeline)
		}
		delete(x.errors)
	}
	for &x in p.passes {
		if x.pipeline != nil {
			oksl.destroy_pipeline(x.pipeline)
		}
		delete(x.errors)
	}
	delete(p.list)
	delete(p.keys)
	p^ = {}
}

frame_shape :: proc "contextless" (lights: []Shading_Light, shadows: int, env: Shading_Environment, env_hdr: bool, fog: Fog_Kind) -> (f: Frame_Shape) {
	for l, i in lights {
		f.lights[i] = {u8(l.kind) + 1, u8(l.shadowed)}
	}
	f.shadows = u8(shadows)
	f.env = env.radiance != 0 && env.intensity > 0
	f.env_hdr = f.env && env_hdr
	f.fog = fog
	return
}

// A draw's key: its material's shape, how it is drawn (`mirrored`: in the
// mirror's pass) and the frame's.
program_key :: proc "contextless" (m: ^Shading_Material, skinned, mirrored: bool, frame: Frame_Shape) -> Program_Key {
	entry: Program_Entry
	geometry := Program_Geometry.Skinned if skinned else .Mesh
	switch {
	case .Sprite in m.flags:
		entry, geometry = .Sprite, .Quads
	case .Curves in m.flags:
		entry, geometry = .Curves_Mirror if mirrored else .Curves, .Quads
	case mirrored:
		entry = .Mirror
	case blend_of(m) != .Opaque:
		entry = .Cut
	}
	layer_slots := m.layer_slots if m.flags & {.Layer_Maps, .Clearcoat_Normal_Map} != {} else 0
	return {flags = m.flags, uv_sets = m.uv_sets, layer_slots = layer_slots, entry = entry, geometry = geometry, frame = frame}
}

// A draw's key in a depth pass (`velocity`: the frame's, with motion
// blur; else a shadow map's): only what those read of its material.
depth_key :: proc "contextless" (m: ^Shading_Material, skinned, velocity: bool) -> Program_Key {
	DEPTH_FLAGS :: Shading_Flags{.Alpha_Mask, .Color_Map, .Alpha_Map, .Triplanar, .Curves}
	geometry := Program_Geometry.Skinned if skinned else .Mesh
	if .Curves in m.flags || .Sprite in m.flags {
		geometry = .Quads
	}
	sets := m.uv_sets & (1 << u32(Texture_Slot.Color) | 1 << u32(Texture_Slot.Alpha))
	return {flags = m.flags & DEPTH_FLAGS, uv_sets = sets, entry = .Velocity if velocity else .Shadow, geometry = geometry}
}

// The variant for `key` (-1: it does not compile; `errors` says why, once
// on stderr), compiled the first time it is asked for.
program_get :: proc(p: ^Programs, key: Program_Key) -> i32 {
	if found, ok := p.keys[key]; ok {
		return found if p.list[found].pipeline != nil else -1
	}
	x := program_compile(key, p.formats)
	if x.pipeline == nil {
		fmt.eprintfln("o3d: shader variant %v failed:\n%s", key, x.errors)
	}
	append(&p.list, x)
	id := i32(len(p.list) - 1)
	p.keys[key] = id
	return id if x.pipeline != nil else -1
}

@(private)
vertex_prelude :: proc(key: Program_Key) -> string {
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, O3D_COMMON)
	fmt.sbprintf(&b, "#define GEOMETRY %d\n", int(key.geometry))
	pass := 1 if key.entry == .Shadow else (2 if key.entry == .Velocity else 0)
	fmt.sbprintf(&b, "#define PASS %d\n", pass)
	for f in key.flags & {.Triplanar, .Transmission, .Instance_Tint} {
		fmt.sbprintf(&b, "#define FLAG_%s 1\n", strings.to_upper(reflect.enum_string(f), context.temp_allocator))
	}
	write_structs(&b)
	return strings.to_string(b)
}

// The uv sets a variant's fragment reads (o3d.frag and o3d_depth.frag
// declare a set's varying only then, so a map that reads another fails to
// compile): its maps' sets (a slot is read when its map's flag is set, a
// layer's when the material has that layer's texture; triplanar maps read
// none), a particle's sprite set 0, an exact shape's coverage set 1. The
// depth passes read one set, for an alpha mask: the colour map's, else
// the alpha map's.
#assert(int(Texture_Slot.Clearcoat_Normal) - int(Texture_Slot.Clearcoat) == int(Layer_Map.Clearcoat_Normal) && int(Texture_Slot.Thickness) - int(Texture_Slot.Clearcoat) == int(Layer_Map.Thickness))

@(private = "file")
uv_sets_read :: proc "contextless" (key: Program_Key) -> (sets: bit_set[0 ..< 2]) {
	if .Curves in key.flags {
		sets += {1}
	}
	if key.entry == .Sprite {
		sets += {0}
	}
	if .Triplanar in key.flags {
		return
	}
	slots: bit_set[Texture_Slot]
	if key.entry == .Shadow || key.entry == .Velocity {
		if .Alpha_Mask in key.flags && .Color_Map in key.flags {
			slots += {.Color}
		} else if .Alpha_Mask in key.flags && .Alpha_Map in key.flags {
			slots += {.Alpha}
		}
	} else {
		MAPS :: [?]struct {
			flag: Shading_Flag,
			slot: Texture_Slot,
		}{{.Color_Map, .Color}, {.Normal_Map, .Normal}, {.Roughness_Map, .Roughness}, {.Emissive_Map, .Emissive}, {.Metalness_Map, .Metalness}, {.Ao_Map, .Ao}, {.Alpha_Map, .Alpha}}
		for m in MAPS {
			if m.flag in key.flags {
				slots += {m.slot}
			}
		}
		// A layer's slot follows the clear coat's in Texture_Slot as Layer_Map
		// lists them.
		for lm in Layer_Map {
			t := (key.layer_slots >> (4 * u32(lm))) & 15
			flag := Shading_Flag.Clearcoat_Normal_Map if lm == .Clearcoat_Normal else .Layer_Maps
			if (t == 1 || t == 2) && flag in key.flags {
				slots += {Texture_Slot(u8(Texture_Slot.Clearcoat) + u8(lm))}
			}
		}
	}
	for s in slots {
		sets += {1} if key.uv_sets & (1 << u32(s)) != 0 else {0}
	}
	return
}

@(private)
fragment_prelude :: proc(key: Program_Key) -> string {
	b := strings.builder_make(context.temp_allocator)
	u :: "frame[0]."
	strings.write_string(&b, O3D_COMMON)
	fmt.sbprintf(&b, "#define ENTRY %d\n", int(key.entry))
	for f in key.flags {
		fmt.sbprintf(&b, "#define FLAG_%s 1\n", strings.to_upper(reflect.enum_string(f), context.temp_allocator))
	}
	// The depth passes' alpha mask (shadow_mask's).
	if .Alpha_Mask in key.flags && key.flags & {.Color_Map, .Alpha_Map} != {} && .Triplanar not_in key.flags {
		strings.write_string(&b, "#define MASKED 1\n")
	}
	lit := key.flags & {.Basic, .Shadow_Only} == {}
	if lit {
		strings.write_string(&b, "#define LIT 1\n")
	}
	if key.frame.env {
		strings.write_string(&b, "#define ENV 1\n")
	}
	if key.frame.env_hdr {
		strings.write_string(&b, "#define ENV_HDR 1\n")
	}
	fmt.sbprintf(&b, "#define FOG %d\n", int(key.frame.fog))
	shadow_maps := 0
	if .Shadow_Only in key.flags || lit && .Receive_Shadow in key.flags {
		shadow_maps = int(key.frame.shadows)
	}
	fmt.sbprintf(&b, "#define SHADOW_MAPS %d\n", shadow_maps)
	// Each slot's transform rows and uv set (its varying and derivatives),
	// and the sets the variant reads.
	for s in Texture_Slot {
		name := strings.to_upper(reflect.enum_string(s), context.temp_allocator)
		fmt.sbprintf(&b, "#define ROW0_%s %d\n#define ROW1_%s %d\n#define SLOT_%s %d\n", name, 2 * int(s), name, 2 * int(s) + 1, name, int(s))
		if key.uv_sets & (1 << u32(s)) != 0 {
			fmt.sbprintf(&b, "#define UV_%s v_uv1\n#define DUV_%s g_d1x, g_d1y\n", name, name)
		} else {
			fmt.sbprintf(&b, "#define UV_%s v_uv\n#define DUV_%s g_d0x, g_d0y\n", name, name)
		}
	}
	for set in uv_sets_read(key) {
		fmt.sbprintf(&b, "#define UV%d 1\n", set)
	}
	// The layers' maps: in their slots, or none (white).
	textures := 0
	for lm in Layer_Map {
		t := (key.layer_slots >> (4 * u32(lm))) & 15
		name := strings.to_upper(reflect.enum_string(lm), context.temp_allocator)
		if t == 1 || t == 2 {
			fmt.sbprintf(&b, "#define LAYER_%s MAP(%s)\n#define LAYER_TEX_%s %d\n", name, name, name, t)
			textures = max(textures, int(t))
		} else {
			fmt.sbprintf(&b, "#define LAYER_%s vec4(1.0)\n#define LAYER_TEX_%s 0\n", name, name)
		}
	}
	fmt.sbprintf(&b, "#define LAYER_TEXTURES %d\n", textures)
	// The shadow maps' factors at the point.
	strings.write_string(&b, "#define RECEIVE_SHADOWS")
	for i in 0 ..< shadow_maps {
		fmt.sbprintf(&b, " g_shadows[%d] = shadow_factor(frame[0].shadow_maps[%d], %sshadow_matrix[%d], %sshadow_params[%d], %sshadow_from[%d], v_world, n);", i, i, u, i, u, i, u, i)
	}
	strings.write_string(&b, "\n#define SHADOW_ONLY_MASK")
	for i in 0 ..< shadow_maps {
		fmt.sbprintf(&b, " mask *= shadow_factor(frame[0].shadow_maps[%d], %sshadow_matrix[%d], %sshadow_params[%d], %sshadow_from[%d], v_world, sn);", i, u, i, u, i, u, i)
	}
	// The lights, each by its kind (no braces: fmt reads them).
	strings.write_string(&b, "\n#define O3D_LIGHTS")
	for l, k in key.frame.lights {
		if l[0] == 0 {
			continue
		}
		shadow := fmt.tprintf("g_shadows[%d]", l[1] - 1) if l[1] > 0 && int(l[1]) <= MAX_SHADOWS else "1.0"
		switch Light_Kind(l[0] - 1) {
		case .Ambient:
			fmt.sbprintf(&b, " s_out_d += %slight_color[%d].rgb * g_diffuse * (g_ao / PI);", u, k)
		case .Hemisphere:
			fmt.sbprintf(&b, " s_out_d += mix(%slight_ground[%d].rgb, %slight_color[%d].rgb, 0.5 * g_n.y + 0.5) * g_diffuse * (g_ao / PI);", u, k, u, k)
		case .Directional:
			fmt.sbprintf(&b, " direct(%slight_color[%d].rgb * %s, %slight_vector[%d].xyz);", u, k, shadow, u, k)
		case .Point:
			fmt.sbprintf(&b, " point_direct(%slight_color[%d].rgb, %slight_vector[%d].xyz, %slight_falloff[%d], %s);", u, k, u, k, u, k, shadow)
		case .Spot:
			fmt.sbprintf(&b, " spot_direct(%slight_color[%d], %slight_ground[%d], %slight_vector[%d].xyz, %slight_falloff[%d], %s);", u, k, u, k, u, k, u, k, shadow)
		}
	}
	strings.write_string(&b, "\n")
	write_structs(&b)
	if .Curves in key.flags {
		strings.write_string(&b, curves.GLSL)
	}
	return strings.to_string(b)
}

// ---- the blocks -------------------------------------------------------------------------

// Whether an alpha-masked material with no opacity/color map is discarded
// completely by its scalar opacity alone (and thus draws no depth).
alpha_masked_out :: #force_inline proc "contextless" (m: ^Shading_Material) -> bool {
	return m.shader == 0 && .Alpha_Mask in m.flags && m.flags & {.Color_Map, .Alpha_Map} == {} && m.opacity < m.alpha_cutoff
}

// The vertex stage's block for a draw: `mvp` and `model`, its active morph
// targets (`weights`), and where a skinned draw's joints are in the frame's
// joint table (`skin`: now and at the shutter's opening).
draw_block :: proc "contextless" (out: ^Draw_Block, view_proj: Mat4, geo: Geometry, weights: []f32, skin: [2]u32, rows: Instance_Range, object_frame := false) {
	out^ = {}
	out.view_proj = view_proj
	morphs: [MAX_MORPH_TARGETS]Active_Morph
	n := active_morphs(geo, weights, &morphs)
	for i in 0 ..< n {
		out.morph_bases[i >> 2][i & 3] = morphs[i].base
		out.morph_weights[i >> 2][i & 3] = morphs[i].weight
	}
	out.morph_info = {u32(n), 0, 0, 0}
	out.skin = {skin[0], skin[1], 0, 0}
	out.instance = {rows.first, u32(object_frame), 0, 0}
}

// The vertex stage's block's part at the shutter's opening (the frame's
// depth pass with motion blur): the camera's view-projection then and the
// draw's morph weights then (its joints then: Draw_Block.skin.y; its
// instances then: their rows' opened models).
draw_block_opened :: proc "contextless" (out: ^Draw_Block, view_proj: Mat4, geo: Geometry, weights: []f32) {
	out.opened_view_proj = view_proj
	morphs: [MAX_MORPH_TARGETS]Active_Morph
	n := active_morphs(geo, weights, &morphs)
	out.opened_morph_bases, out.opened_morph_weights = {}, {}
	for i in 0 ..< n {
		out.opened_morph_bases[i >> 2][i & 3] = morphs[i].base
		out.opened_morph_weights[i >> 2][i & 3] = morphs[i].weight
	}
	out.opened_morph_info = {u32(n), 0, 0, 0}
}

// The frame's joint table: every skinned draw's joints in one array (the
// vertex stage's Skin_Joints), now and, with `opened`, at the shutter's
// opening (as now when it has none); each draw's first index of each in
// `bases` (0 for a draw without joints).
joint_table :: proc(scene: ^Scene, opened: bool, table: ^[dynamic]Mat4, bases: ^[dynamic][2]u32) {
	n := len(scene.draws)
	clear(table)
	table_grow_non_zero(bases, n)
	for i in 0 ..< n {
		joints := scene_draw_joints(scene, i)
		if len(joints) == 0 {
			bases[i] = {}
			continue
		}
		bases[i] = u32(len(table))
		append(table, ..joints)
		if opened {
			if then := scene_draw_opened_joints(scene, i); then != nil {
				bases[i][1] = u32(len(table))
				append(table, ..then)
			}
		}
	}
}

// The material's part (`table`: an exact shape's or particles' geometry's
// table).
material_block :: proc "contextless" (m: ^Shading_Material, table: u32 = 0) -> (out: Material_Block) {
	out = {
		color         = {m.base.r, m.base.g, m.base.b, m.opacity},
		emissive      = {m.emissive.r, m.emissive.g, m.emissive.b, 0},
		surface       = {m.metalness, m.roughness, m.ao_intensity, m.alpha_cutoff},
		layers        = {m.layers.f0, m.layers.clearcoat, m.layers.clearcoat_roughness, m.layers.sheen_roughness},
		sheen         = {m.layers.sheen.r, m.layers.sheen.g, m.layers.sheen.b, m.env_intensity},
		normal_scales = {m.normal_scale.x, m.normal_scale.y, m.layers.coat_normal_scale.x, m.layers.coat_normal_scale.y},
		transmission  = {m.layers.transmission, m.layers.thickness, m.layers.ior, 0},
		attenuation   = {m.layers.attenuation.r, m.layers.attenuation.g, m.layers.attenuation.b, 0},
		particle      = {m.softness, 0, 0, 0},
		table         = {table, 0, 0, 0},
	}
	for s, i in Texture_Slot {
		t := m.uv_transforms[s]
		out.uv_transforms[i * 2] = {t.linear[0, 0], t.linear[0, 1], t.offset.x, 0}
		out.uv_transforms[i * 2 + 1] = {t.linear[1, 0], t.linear[1, 1], t.offset.y, 0}
	}
	if .Triplanar in m.flags {
		out.triplanar = {m.projection_scale, m.projection_sharpness, 0, 0}
	}
	return
}

// Each slot's texture (0: none), for Material_Block.maps: its map, a
// layer's the texture it is in (layer_textures, by layer_slots).
material_map_ids :: proc "contextless" (m: ^Shading_Material) -> (ids: [Texture_Slot]Texture_Id) {
	ids[.Color], ids[.Normal], ids[.Roughness], ids[.Emissive] = m.color_map, m.normal_map, m.roughness_map, m.emissive_map
	ids[.Metalness], ids[.Ao], ids[.Alpha] = m.metalness_map, m.ao_map, m.alpha_map
	for lm in Layer_Map {
		t := (m.layer_slots >> (4 * u32(lm))) & 15
		if t == 1 || t == 2 {
			ids[Texture_Slot(u8(Texture_Slot.Clearcoat) + u8(lm))] = m.layer_textures[t - 1]
		}
	}
	return
}

// The pass's part, as both renderers make it: through `camera` at `eye`
// (the mirror's pass: its image), `view`, `proj`, and `view_proj`, `width x height`.
frame_block :: proc "contextless" (out: ^Frame_Block, camera: Camera, eye: Vec3, view_proj: Mat4, width, height: int, lights: []Shading_Light, shadows: []Shadow, env: Shading_Environment, fog: Fog, view: Mat4 = 1, proj: Mat4 = 1) {
	out^ = {}
	near := camera.near if camera.near > 0 else 0.1
	far := camera.far if camera.far > near else near * 1e4
	out.eye = {eye.x, eye.y, eye.z, 0}
	out.view_proj = view_proj
	out.view = view
	out.proj = proj
	out.frame = {f32(width), f32(height), 0, 0}
	out.camera = {near, far, 1 if camera.orthographic else 0, 0}
	for sh, i in shadows {
		out.shadow_matrix[i] = sh.view_proj
		out.shadow_params[i] = {f32(sh.size), sh.bias, sh.normal_bias, 0}
		out.shadow_from[i] = sh.from
	}
	if env.radiance != 0 {
		out.env = {env.intensity, env.max_lod, 0, 0}
	}
	if fog.kind == .Linear {
		fog_near, fog_far, _ := fog_terms(fog)
		fc := linear(fog.color)
		out.fog = {fog_near, fog_far, 0, 1}
		out.fog_color = {fc.r, fc.g, fc.b, 0}
	} else if fog.kind == .Exp2 {
		_, _, density := fog_terms(fog)
		fc := linear(fog.color)
		out.fog = {0, 0, density, 2}
		out.fog_color = {fc.r, fc.g, fc.b, 0}
	}
	for l, i in lights {
		out.light_color[i] = {l.color.r, l.color.g, l.color.b, l.cos_outer}
		out.light_ground[i] = {l.ground.r, l.ground.g, l.ground.b, l.cos_inner}
		out.light_vector[i] = {l.vector.x, l.vector.y, l.vector.z, 0}
		out.light_falloff[i] = {l.distance, l.decay, 0, 0}
	}
}

// Per-shadow pass Frame_Block so custom `position()` receives the light's camera.
frame_block_shadow :: proc "contextless" (out: ^Frame_Block, sh: Shadow) {
	out^ = {}
	out.eye = {sh.eye.x, sh.eye.y, sh.eye.z, 0}
	out.view_proj = sh.view_proj
	out.view = sh.view
	out.proj = sh.proj
	out.frame = {f32(sh.size), f32(sh.size), 0, 0}
	out.camera = {0, 0, 1 if sh.orthographic else 0, 0}
	out.map_sampler = SAMPLER_MAP
	out.env_sampler = SAMPLER_ENV
	out.nearest_sampler = SAMPLER_NEAREST
	out.frame_sampler = SAMPLER_FRAME
}

// ---- fullscreen passes ----------------------------------------------------------------

// o3d's fullscreen passes: shaders/fullscreen.vert and a fragment stage
// each, its uniforms from its block's fields (u_<field>).
Pass :: enum u8 {
	Background, // the frame's background (background.frag)
	Velocity_Far, // the frame's depth pass where nothing is drawn (velocity_far.frag)
	Depth_Image, // the frame's depth as distance (depth_image.frag)
	// post.frag's: the output, bloom's chain, the depth of field's phases
	// and the motion blur's.
	Output,
	Bloom_Bright,
	Bloom_Down,
	Bloom_Blur,
	Focus_Rows,
	Focus_Tiles,
	Focus_Near,
	Focus_Half,
	Focus_Gather,
	Motion_Rows,
	Motion_Tiles,
	Motion_Around,
	Motion_Gather,
}

POST_PASSES :: bit_set[Pass]{.Output, .Bloom_Bright, .Bloom_Down, .Bloom_Blur, .Focus_Rows, .Focus_Tiles, .Focus_Near, .Focus_Half, .Focus_Gather, .Motion_Rows, .Motion_Tiles, .Motion_Around, .Motion_Gather}

// What a pass's sampler reads, by its name.
Pass_Map :: enum u8 {
	None,
	Light,
	Bloom,
	Depth,
	Tiles,
	Half,
	Half_Keys,
	Velocity,
	Nearness,
	Motion,
	Background,
}

// The post passes' uniforms: the tone mapping and exposure; the focus, blur and its most (pixels), the tiles a blur
// reaches; the camera's near, far, orthographic; the frame's size, its
// tiles across and down; the motion blur's longest half streak, nearness's
// scale and tiles' size, the motion tiles across and down (motion_size.zw);
// bloom's threshold, sigma and gain, its Gaussian's axis and the size
// of the level drawn (post.frag says more).
Post_Block :: struct {
	tone:        [4]f32,
	lens:        [4]f32,
	camera:      [4]f32,
	frame:       [4]f32,
	motion:      [4]f32,
	motion_size: [4]f32,
	bloom:       [4]f32,
	bloom_size:  [4]f32,
	// The push-block form's: what each name reads (MAP_<NAME>), bloom
	// linearly (`linear_sampler`: SAMPLER_FRAME), the rest by texel.
	maps:        [Pass_Map]Gpu_Texture,
	linear_sampler: Gpu_Sampler,
}

// A pass's block's struct.
@(private)
pass_block :: proc "contextless" (pass: Pass) -> typeid {
	return typeid_of(Post_Block) if pass in POST_PASSES else PASS_BLOCKS[pass]
}

@(private = "file", rodata)
PASS_BLOCKS := #partial [Pass]typeid {
	.Background   = Background_Block,
	.Velocity_Far = Far_Block,
	.Depth_Image  = Depth_Image_Block,
}

Background_Block :: struct {
	inv_view_proj: Mat4,
	frame:         [4]f32, // the target's width and height
	background:    [4]f32, // intensity, level, 1 when the map is linear (HDR)
	// The push-block form's: its map, repeating around and clamped at its
	// poles (SAMPLER_ENV).
	background_map:     Gpu_Texture,
	background_sampler: Gpu_Sampler,
}

Far_Block :: struct {
	// From a pixel's clip position on the far plane now to where it was at
	// the shutter's opening.
	opened_far: Mat4,
	frame:      [4]f32, // the target's width and height
}

Depth_Image_Block :: struct {
	params: [4]f32, // the camera's near and far, the far for empty pixels, 1 when orthographic
	frame:  [4]f32, // the target's width and height
	// The push-block form's: the frame's depth, nearest (SAMPLER_NEAREST).
	depth_map:     Gpu_Texture,
	depth_sampler: Gpu_Sampler,
}

// A fullscreen pass's program (nil pipeline: it failed, `errors`).
Pass_Program :: struct {
	pipeline: ^oksl.Pipeline,
	errors:   string,
}

// What the passes share with Odin, defined in their prelude: the depth of
// field's tile size, the far plane's nearness, Tone_Mapping's values.
@(private = "file")
write_pass_constants :: proc(b: ^strings.Builder) {
	fmt.sbprintf(b, "#define FOCUS_TILE %d\n#define MOTION_FAR %f\n", FOCUS_TILE, f32(MOTION_FAR))
	for m in Tone_Mapping {
		fmt.sbprintf(b, "#define TONE_%s %d\n", strings.to_upper(reflect.enum_string(m), context.temp_allocator), int(m))
	}
}

// The pass's program, compiled the first time it is asked for (nil: it
// does not compile; stderr says why, once).
pass_get :: proc(p: ^Programs, pass: Pass) -> ^Pass_Program {
	x := &p.passes[pass]
	if x.pipeline == nil && x.errors == "" {
		runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
		b := strings.builder_make(context.temp_allocator)
		strings.write_string(&b, O3D_COMMON)
		write_pass_constants(&b)
		if pass in POST_PASSES {
			fmt.sbprintf(&b, "#define PASS_%s 1\n", strings.to_upper(reflect.enum_string(pass), context.temp_allocator))
		}
		x.pipeline, x.errors = pass_compile(pass, strings.to_string(b), p.formats)
		if x.pipeline == nil {
			fmt.eprintfln("o3d: the %v pass failed:\n%s", pass, x.errors)
			return nil
		}
	}
	return x if x.pipeline != nil else nil
}
