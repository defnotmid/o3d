package o3d

// o3d's own shading in oplat gpu/'s push-block form (oksl's Layout.Oplat):
// shaders/push/, which the software renderer runs on the CPU and oplatgpu
// compiles to SPIR-V and MSL for Vulkan 1.3 and Metal 3. A draw's push block
// holds only the GPU addresses of what it reads (Push): its geometry's vertices
// from its first one, the frame's tables, and its blocks (Draw_Block,
// Material_Block, Frame_Block, plus Params / Custom_Textures for custom shaders).
// The blocks hold the textures' and samplers' handles, read at constant indices.
//
// The shaders' struct declarations are written from the Odin structs
// (`write_structs`), so the layouts have one source; each one compiled is
// checked against oksl's layout of it (`push_check`).

import "base:runtime"
import "core:fmt"
import "core:reflect"
import "core:strings"

import "deps:oksl"

// A texture's, an array texture's and a sampler's handle in the renderer's
// tables: the push-block shaders' texture2D, texture2DArray and sampler.
// oplat gpu/'s handles, or indices into the software renderer's table
// (Software.texture_table) and oksl's OPLAT_SAMPLERS.
Gpu_Texture :: distinct u32
Gpu_Texture_Array :: distinct u32
Gpu_Sampler :: distinct u32

// oplat gpu/'s fixed samplers (oksl.OPLAT_SAMPLERS): filter | wrap u << 1 |
// wrap v << 2, with Linear 0, Nearest 1, Clamp 0, Repeat 1.
SAMPLER_MAP :: Gpu_Sampler(6) // linear, repeating: material maps
SAMPLER_ENV :: Gpu_Sampler(2) // linear, repeating around, clamped at the poles
SAMPLER_NEAREST :: Gpu_Sampler(1) // nearest, clamped: shadow maps, the frame's depth
SAMPLER_FRAME :: Gpu_Sampler(0) // linear, clamped: the frame behind glass, the reflection

// A draw's push block (shaders/push's O3d_Push): where what it reads is, 0
// where it reads none. `verts` and `skin` are its geometry's from its
// first vertex (gl_VertexID counts from there).
Push :: struct {
	verts:           u64, // Vertex
	skin:            u64, // Skin_Vertex
	deltas:          u64, // Morph_Delta: Geometries.morph_deltas
	joints:          u64, // Mat4: the frame's joint table
	rows:            u64, // Instance_Row: the frame's
	draw:            u64, // Draw_Block
	material:        u64, // Material_Block
	frame:           u64, // Frame_Block
	sprites:         u64, // Sprite_Row: particles' rows
	words:           u64, // u32: exact shapes' curves (Geometries.curve_words)
	params:          u64, // Params (custom current)
	params_opened:   u64, // Params (custom shutter-open)
	custom_textures: u64, // Custom_Textures (custom fragment handles)
}
#assert(size_of(Push) == 104)

@(private = "file")
PUSH_GLSL :: `push O3d_Push {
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
	readonly uint* params;
	readonly uint* params_opened;
	readonly uint* custom_textures;
};
`

// The structs the push-block shaders read, in declaration order.
@(private, rodata)
PUSH_STRUCTS := [?]typeid{Vertex, Skin_Vertex, Morph_Delta, Instance_Row, Sprite_Row, Draw_Block, Material_Block, Frame_Block}

@(private)
VERTEX_PUSH_GLSL :: #load("shaders/push/o3d.vert", string)
@(private)
FRAGMENT_PUSH_GLSL :: #load("shaders/push/o3d.frag", string)
@(private)
DEPTH_PUSH_GLSL :: #load("shaders/push/o3d_depth.frag", string)

// The variants' structs' declarations and push block, ahead of a stage.
@(private)
write_structs :: proc(b: ^strings.Builder) {
	write_struct_decls(b, PUSH_STRUCTS[:])
	strings.write_string(b, PUSH_GLSL)
}

@(private)
write_push_struct_decls :: proc(b: ^strings.Builder) {
	write_struct_decls(b, PUSH_STRUCTS[:])
}

@(private = "file")
write_struct_fields :: proc(b: ^strings.Builder, t: typeid) {
	for f in reflect.struct_fields_zipped(t) {
		name, count := push_glsl_type(f.type)
		if count > 0 {
			fmt.sbprintf(b, "\t%s %s[%d];\n", name, f.name, count)
		} else {
			fmt.sbprintf(b, "\t%s %s;\n", name, f.name)
		}
	}
}

@(private = "file")
write_struct_decls :: proc(b: ^strings.Builder, types: []typeid) {
	for t in types {
		fmt.sbprintf(b, "struct %v {{\n", t)
		write_struct_fields(b, t)
		strings.write_string(b, "};\n")
	}
}

// A field's GLSL type (and array length) in the push-block form, whose
// layouts are Odin's: 4-byte scalars and their vectors of 2 to 4, Mat4,
// the handles, a [4]u8 as a uint and a [4]u16 as a uvec2 (unpacked where
// they are read), and arrays of those.
@(private = "file")
push_glsl_type :: proc(field: ^runtime.Type_Info) -> (name: string, count: int) {
	switch field.id {
	case Gpu_Texture:
		return "texture2D", 0
	case Gpu_Texture_Array:
		return "texture2DArray", 0
	case Gpu_Sampler:
		return "sampler", 0
	}
	ti := runtime.type_info_base(field)
	#partial switch v in ti.variant {
	case runtime.Type_Info_Float:
		assert(ti.size == 4)
		return "float", 0
	case runtime.Type_Info_Integer:
		assert(ti.size == 4)
		return "int" if v.signed else "uint", 0
	case runtime.Type_Info_Matrix:
		assert(v.row_count == 4 && v.column_count == 4 && v.elem.size == 4)
		return "mat4", 0
	case runtime.Type_Info_Enumerated_Array:
		inner, n := push_glsl_type(v.elem)
		assert(n == 0, "arrays of arrays of vectors only")
		return inner, v.count
	case runtime.Type_Info_Array:
		elem := runtime.type_info_base(v.elem)
		handles := v.elem.id == Gpu_Texture || v.elem.id == Gpu_Texture_Array || v.elem.id == Gpu_Sampler
		#partial switch e in elem.variant {
		case runtime.Type_Info_Float:
			assert(elem.size == 4 && v.count >= 2 && v.count <= 4)
			return vector_name("vec", v.count), 0
		case runtime.Type_Info_Integer:
			switch {
			case handles:
			// An array of them, below.
			case elem.size == 1 && v.count == 4:
				return "uint", 0
			case elem.size == 2 && v.count == 4:
				return "uvec2", 0
			case:
				assert(elem.size == 4 && v.count >= 2 && v.count <= 4)
				return vector_name("ivec" if e.signed else "uvec", v.count), 0
			}
		}
		inner, n := push_glsl_type(v.elem)
		assert(n == 0, "arrays of arrays of vectors only")
		return inner, v.count
	}
	panic("a type the push-block form does not declare")
}

@(private = "file")
vector_name :: proc(kind: string, n: int) -> string {
	return fmt.tprintf("%s%d", kind, n)
}

@(private = "file")
oksl_push_kind :: proc(field: ^runtime.Type_Info) -> oksl.Push_Field_Kind {
	switch field.id {
	case Gpu_Texture, Gpu_Texture_Array:
		return .Texture
	case Gpu_Sampler:
		return .Sampler
	case u64:
		return .Pointer
	}
	return .Value
}

@(private)
oksl_type_size :: proc(t: oksl.Type, structs: []oksl.Buffer_Struct_Info) -> int {
	count := int(t.array) if t.array > 0 else 1
	elem: int
	if oksl.is_handle(t) {
		elem = 4
	} else if t.cols > 1 {
		elem = 4 * int(t.rows) * int(t.cols)
	} else if t.base == .Struct {
		if int(t.strukt) < 0 || int(t.strukt) >= len(structs) {
			return -1
		}
		elem = structs[t.strukt].size
	} else {
		elem = 4 * int(t.rows)
	}
	return elem * count
}

// Whether oksl laid out the push block (`push`'s) and every struct
// (`types`) as Odin does: each field's offset, size, and push kind, and
// each struct's size. What differs, in `bad`.
push_check :: proc(m: ^oksl.Module, push: typeid, types: []typeid, bad: ^strings.Builder) {
	if m.push.size != type_info_of(push).size {
		fmt.sbprintf(bad, "a push block of %d bytes, %d in %v\n", m.push.size, type_info_of(push).size, push)
	}
	for f in m.push.fields {
		offset, fsize, kind, found := -1, -1, oksl.Push_Field_Kind.Value, false
		for g in reflect.struct_fields_zipped(push) {
			if g.name == f.name {
				offset, fsize, kind, found = int(g.offset), g.type.size, oksl_push_kind(g.type), true
			}
		}
		if !found || offset != f.offset || fsize != f.size || kind != f.kind {
			fmt.sbprintf(bad, "push %s: offset %d (%d B, %v) in the shader, offset %d (%d B, %v) in %v\n", f.name, f.offset, f.size, f.kind, offset, fsize, kind, push)
		}
	}
	for s in m.structs {
		for t in types {
			if fmt.tprint(t) != s.name {
				continue
			}
			if s.size != type_info_of(t).size {
				fmt.sbprintf(bad, "%s: %d bytes in the shader, %d in Odin\n", s.name, s.size, type_info_of(t).size)
			}
			fields := reflect.struct_fields_zipped(t)
			if len(s.fields) != len(fields) {
				fmt.sbprintf(bad, "%s: %d fields in the shader, %d in Odin\n", s.name, len(s.fields), len(fields))
			}
			for f, i in s.fields {
				fsize := oksl_type_size(f.type, m.structs)
				if i >= len(fields) || fields[i].name != f.name || int(fields[i].offset) != f.offset || fields[i].type.size != fsize {
					fmt.sbprintf(bad, "%s.%s: offset %d (%d B) in the shader\n", s.name, f.name, f.offset, fsize)
				}
			}
		}
	}
}

// A built-in variant in the push-block form.
@(private)
program_compile_push :: proc(key: Program_Key, formats: Shader_Formats) -> (x: Program) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	x.key = key
	vp, fp := vertex_prelude(key), fragment_prelude(key)
	fragment := DEPTH_PUSH_GLSL if key.entry == .Shadow || key.entry == .Velocity else FRAGMENT_PUSH_GLSL
	p, errors, ok := oksl.compile_pipeline({vertex = VERTEX_PUSH_GLSL, fragment = fragment, vertex_prelude = vp, fragment_prelude = fp}, shader_options(formats, {layout = .Oplat}))
	if !ok {
		x.errors = strings.clone(oksl.format_errors(errors, context.temp_allocator))
		oksl.destroy_pipeline(p)
		return
	}
	bad := strings.builder_make(context.temp_allocator)
	push_check(p.vertex, Push, PUSH_STRUCTS[:], &bad)
	push_check(p.fragment, Push, PUSH_STRUCTS[:], &bad)
	if strings.builder_len(bad) > 0 {
		x.errors = strings.clone(strings.to_string(bad))
		oksl.destroy_pipeline(p)
		return
	}
	x.corners = corner_floats(p)
	x.pipeline = p
	return
}

// A fullscreen pass's push block (shaders/push's O3d_Pass): its block's
// address (Background_Block, Far_Block or Post_Block; Depth_Image passes
// Depth_Image_Block inline).
Pass_Push :: struct {
	block: u64,
}

@(private = "file", rodata)
PASS_PUSH_SOURCES := #partial [Pass]string {
	.Background   = #load("shaders/push/background.frag", string),
	.Velocity_Far = #load("shaders/push/velocity_far.frag", string),
	.Depth_Image  = #load("shaders/push/depth_image.frag", string),
}

@(private = "file")
POST_PUSH_GLSL :: #load("shaders/push/post.frag", string)
@(private = "file")
FULLSCREEN_PUSH_GLSL :: #load("shaders/push/fullscreen.vert", string)

// A pass in the push-block form (Programs.push): its block's struct and
// push block, and Post_Block's maps' indices (MAP_<NAME>).
@(private)
pass_compile_push :: proc(pass: Pass, constants: string, formats: Shader_Formats) -> (pl: ^oksl.Pipeline, errors: string) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	source, block := PASS_PUSH_SOURCES[pass], pass_block(pass)
	if pass in POST_PASSES {
		source = POST_PUSH_GLSL
	}
	decls := strings.builder_make(context.temp_allocator)
	inline_push := pass == .Depth_Image
	push_type: typeid = typeid_of(Depth_Image_Block) if inline_push else typeid_of(Pass_Push)
	types: []typeid
	type_buf := [1]typeid{block}
	if inline_push {
		strings.write_string(&decls, "push O3d_Depth_Image {\n")
		write_struct_fields(&decls, block)
		strings.write_string(&decls, "};\n")
	} else {
		types = type_buf[:]
		write_struct_decls(&decls, types)
		fmt.sbprintf(&decls, "push O3d_Pass {{\n\treadonly %v* block;\n}};\n", block)
		for k in Pass_Map {
			fmt.sbprintf(&decls, "#define MAP_%s %d\n", strings.to_upper(reflect.enum_string(k), context.temp_allocator), int(k))
		}
	}
	vp := strings.concatenate({O3D_COMMON, strings.to_string(decls)}, context.temp_allocator)
	fp := strings.concatenate({constants, strings.to_string(decls)}, context.temp_allocator)
	p, errs, ok := oksl.compile_pipeline({vertex = FULLSCREEN_PUSH_GLSL, fragment = source, vertex_prelude = vp, fragment_prelude = fp}, shader_options(formats, {layout = .Oplat}))
	bad := strings.builder_make(context.temp_allocator)
	if ok {
		push_check(p.vertex, push_type, types, &bad)
		push_check(p.fragment, push_type, types, &bad)
	} else {
		strings.write_string(&bad, oksl.format_errors(errs, context.temp_allocator))
	}
	if strings.builder_len(bad) > 0 {
		oksl.destroy_pipeline(p)
		return nil, strings.clone(strings.to_string(bad))
	}
	return p, ""
}
