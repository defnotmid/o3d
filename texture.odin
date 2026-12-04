package o3d

import "base:runtime"
import "core:math/linalg"
import "core:mem"
import "core:os"
import image "deps:oicut/image"
import work "deps:oplat/work"

// Textures: RGBA8 images (sRGB-encoded colour) or HDR ones (linear,
// half floats) with their mipmap chains, made once and referred to by id.
// Every texture's texels across all mip levels live in one shared flat
// array (`Textures.texels`, or `hdr_texels`); a texture is its dimensions,
// level count and per-level offsets in it. The GPU mirrors the list, uploading new
// textures with their mip levels at the start of a frame. An external
// texture (`texture_add_external`) has no texels: its pixels are a GPU
// texture the host binds per frame (a video's frames).

// 0 is no texture.
Texture_Id :: distinct u32

MAX_MIPS :: 16

Texture :: struct {
	width, height:            u32,
	levels:                   u32,
	first_texel, texel_count: u32,
	mips:                     [MAX_MIPS]u32,
	env_radiance:             Texture_Id,
	env_irradiance:           Texture_Id,
	external:                 bool, // levels 0: bound per frame on the GPU
	// Texels in `Textures.hdr_texels`: linear, not sRGB-encoded (an
	// environment or background past 1).
	hdr:                      bool,
}

Textures :: struct {
	generation: Generation, // of these contents, for the GPU's mirror
	texels:     [dynamic][4]u8,
	hdr_texels: [dynamic][4]f16,
	list:       [dynamic]Texture,
}

textures_destroy :: proc(t: ^Textures) {
	delete(t.texels)
	delete(t.hdr_texels)
	delete(t.list)
	t^ = {}
}

texture_get :: proc "contextless" (t: ^Textures, id: Texture_Id) -> (Texture, bool) {
	if t == nil || id == 0 || int(id) > len(t.list) {
		return {}, false
	}
	return t.list[id - 1], true
}

// Adds an RGBA8 image (`width x height`, rows from the top) and builds its
// mipmap chain down to 1x1 in `t.texels`.
texture_add :: proc(t: ^Textures, pixels: []u8, width, height: int) -> Texture_Id {
	if width <= 0 || height <= 0 || len(pixels) < width * height * 4 {
		return 0
	}
	tex := texture_grow(&t.texels, width, height)
	mem.copy(raw_data(t.texels[tex.first_texel:]), raw_data(pixels), width * height * 4)
	return texture_finish(t, &tex)
}

// Adds an HDR image: linear RGBA floats (`width x height`, rows from the
// top), kept as half floats (past 65504 kept at 65504) with their mipmaps.
texture_add_hdr :: proc(t: ^Textures, pixels: []f32, width, height: int) -> Texture_Id {
	if width <= 0 || height <= 0 || len(pixels) < width * height * 4 {
		return 0
	}
	tex := texture_grow(&t.hdr_texels, width, height)
	tex.hdr = true
	halves(t.hdr_texels[tex.first_texel:][:width * height], pixels)
	return texture_finish(t, &tex)
}

@(private = "file")
halves :: proc "contextless" (dst: [][4]f16, src: []f32) #no_bounds_check {
	for &px, i in dst {
		for c in 0 ..< 4 {
			px[c] = to_half(clamp(src[i * 4 + c], -65504, 65504))
		}
	}
}

// Half floats to floats and back by their bits, exactly (to the nearest,
// ties to even; F. Giesen's): Odin's casts call a library routine on CPUs
// without F16C, which made reading half floats the software renderer's
// largest cost.
@(private)
from_half :: #force_inline proc "contextless" (h: f16) -> f32 {
	MAGIC :: f32(1.0 / 16384) // 2^-14: a subnormal's scale, renormalized
	SHIFTED_EXP :: u32(0x7c00) << 13
	u := u32(transmute(u16)h)
	o := (u & 0x7fff) << 13
	exp := o & SHIFTED_EXP
	o += (127 - 15) << 23
	if exp == SHIFTED_EXP {
		o += (128 - 16) << 23 // inf, NaN
	} else if exp == 0 {
		o += 1 << 23 // zero, subnormal
		o = transmute(u32)(transmute(f32)o - MAGIC)
	}
	return transmute(f32)(o | (u & 0x8000) << 16)
}

@(private)
to_half :: #force_inline proc "contextless" (f: f32) -> f16 {
	DENORM_MAGIC :: f32(0.5) // ((127 - 15) + (23 - 10) + 1) << 23
	u := transmute(u32)f
	sign := u & 0x80000000
	u ~= sign
	o: u32
	if u >= (127 + 16) << 23 {
		o = 0x7e00 if u > 255 << 23 else 0x7c00 // NaN, inf
	} else if u < 113 << 23 {
		o = transmute(u32)(transmute(f32)u + DENORM_MAGIC) - transmute(u32)DENORM_MAGIC // subnormal, zero
	} else {
		mant_odd := (u >> 13) & 1
		u = u - ((127 - 15) << 23) + 0xfff
		o = (u + mant_odd) >> 13
	}
	return transmute(f16)u16(o | sign >> 16)
}

@(private)
from_halves :: #force_inline proc "contextless" (h: [4]f16) -> [4]f32 {
	return {from_half(h[0]), from_half(h[1]), from_half(h[2]), from_half(h[3])}
}

@(private)
to_halves :: #force_inline proc "contextless" (c: [4]f32) -> [4]f16 {
	return {to_half(c[0]), to_half(c[1]), to_half(c[2]), to_half(c[3])}
}

// A texture's levels laid out at the end of `table` (texels or
// hdr_texels), grown once to hold them all; level 0 is for the caller.
@(private)
texture_grow :: proc(table: ^[dynamic]$T, width, height: int) -> Texture {
	tex := Texture {
		width       = u32(width),
		height      = u32(height),
		first_texel = u32(len(table)),
	}
	texture_levels(&tex)
	table_grow_non_zero(table, int(tex.first_texel + tex.texel_count))
	return tex
}

// A texture's levels from its size and first texel: how many, where each
// starts, and the texels of them all.
@(private)
texture_levels :: proc "contextless" (tex: ^Texture) {
	mw, mh := tex.width, tex.height
	total: u32
	for l in 0 ..< u32(MAX_MIPS) {
		tex.mips[l] = tex.first_texel + total
		total += mw * mh
		tex.levels = l + 1
		if mw == 1 && mh == 1 {
			break
		}
		mw, mh = max(mw >> 1, 1), max(mh >> 1, 1)
	}
	tex.texel_count = total
}

// Downsamples level 0 of a grown texture into its mip chain and lists it.
@(private)
texture_finish :: proc(t: ^Textures, tex: ^Texture) -> Texture_Id {
	sw, sh := int(tex.width), int(tex.height)
	for l in 1 ..< int(tex.levels) {
		dw, dh := max(sw >> 1, 1), max(sh >> 1, 1)
		if tex.hdr {
			downsample_mip_hdr(t.hdr_texels[tex.mips[l - 1]:][:sw * sh], sw, sh, t.hdr_texels[tex.mips[l]:][:dw * dh], dw, dh)
		} else {
			downsample_mip(t.texels[tex.mips[l - 1]:][:sw * sh], sw, sh, t.texels[tex.mips[l]:][:dw * dh], dw, dh)
		}
		sw, sh = dw, dh
	}
	generation_take(&t.generation)
	append(&t.list, tex^)
	return Texture_Id(len(t.list))
}

// Adds a texture whose pixels live on the GPU, outside `t`, changing every
// frame (a video): the GPU renderer samples what the host binds to the id
// (via the GPU backend's `texture_set_external`) without mipmaps unless that texture
// has them; the software renderer, with no texels, samples white (the
// material's own colour). `width x height` is what it expects, for the host.
texture_add_external :: proc(t: ^Textures, width, height: int) -> Texture_Id {
	generation_take(&t.generation)
	append(&t.list, Texture{width = u32(max(width, 0)), height = u32(max(height, 0)), first_texel = u32(len(t.texels)), external = true})
	return Texture_Id(len(t.list))
}

// Decodes an image in memory (PNG, JPEG, GIF, BMP, TGA, QOI or WebP, by
// oicut's image package; an animation's first frame; Radiance HDR as an HDR
// texture) into `t`. Single-thread code, as the loaders that call it: one
// thread calls it, a lane of several included. oicut's decoders are lane
// code, which every lane of a lane program would have to call, so it
// decodes as one lane of one (work.lane_alone).
texture_decode :: proc(t: ^Textures, data: []u8) -> (Texture_Id, bool) {
	work.lane_alone()
	// The decoders' scratch is temporary: `t` gets the texels alone.
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	info, err := image.info(data)
	if err != .None || info.width <= 0 || info.height <= 0 {
		return 0, false
	}
	if info.format == .HDR {
		n := info.width * info.height
		floats, aerr := scratch_slice(f32, n * 4)
		if aerr != nil {
			return 0, false
		}
		tex := texture_grow(&t.hdr_texels, info.width, info.height)
		tex.hdr = true
		if image.decode_float_into(data, floats) != .None {
			resize(&t.hdr_texels, int(tex.first_texel))
			return 0, false
		}
		halves(t.hdr_texels[tex.first_texel:][:n], floats)
		return texture_finish(t, &tex), true
	}
	// Straight into level 0 of the texel table.
	tex := texture_grow(&t.texels, info.width, info.height)
	if image.decode_into(data, mem.slice_to_bytes(t.texels[tex.first_texel:][:info.width * info.height]), context.temp_allocator) != .None {
		resize(&t.texels, int(tex.first_texel))
		return 0, false
	}
	return texture_finish(t, &tex), true
}

// The pixels an image in memory would decode to, without decoding it (0:
// not an image texture_decode reads).
@(private)
texture_pixels :: proc(data: []u8) -> int {
	info, err := image.info(data)
	if err != .None {
		return 0
	}
	return info.width * info.height
}

// The texels an image in memory takes of the tables with its mipmaps (of
// `texels`, or of `hdr_texels` for an HDR image; 0: not an image
// texture_decode reads), for a load that knows its images before it
// decodes any to grow the tables once (table_reserve).
@(private)
texture_room :: proc(data: []u8) -> (texels, hdr_texels: int) {
	info, err := image.info(data)
	if err != .None || info.width <= 0 || info.height <= 0 {
		return
	}
	tex := Texture{width = u32(info.width), height = u32(info.height)}
	texture_levels(&tex)
	if info.format == .HDR {
		return 0, int(tex.texel_count)
	}
	return int(tex.texel_count), 0
}

// Loads an image file from disk into `t`.
texture_load :: proc(t: ^Textures, path: string) -> (Texture_Id, bool) {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	data, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {
		return 0, false
	}
	return texture_decode(t, data)
}

// `n` values of temporary memory, not zeroed: for the caller to write.
@(private)
scratch_slice :: proc($T: typeid, n: int) -> ([]T, runtime.Allocator_Error) {
	bytes, err := mem.alloc_bytes_non_zeroed(n * size_of(T), align_of(T), context.temp_allocator)
	return ([^]T)(raw_data(bytes))[:n if err == nil else 0], err
}

// The images of one load. A model loader decodes each image where it
// finds it, into temporary memory, and adds them to the table together
// when it has them all (texture_stage_publish): the table then grows once,
// to what they and their mipmaps take, where a table grown image by image
// leaves a copy behind each time it moves (in an arena, for good). An
// image has its id from the start; nothing else may add to the table
// until the stage is published, and a load that fails publishes nothing.
@(private)
Texture_Stage :: struct {
	t:      ^Textures,
	images: [dynamic]Staged_Image, // context.temp_allocator's
}

// RGBA8 `pixels`, or an HDR image's `floats`: temporary memory.
@(private)
Staged_Image :: struct {
	width, height: int,
	pixels:        []u8,
	floats:        []f32,
}

// A stage for `t` (nil: no textures are read, and every id is 0).
@(private)
texture_stage :: proc(t: ^Textures) -> Texture_Stage {
	return {t = t, images = make([dynamic]Staged_Image, context.temp_allocator)}
}

// Decodes an image in memory (as texture_decode); 0: not one it reads.
@(private)
texture_stage_decode :: proc(s: ^Texture_Stage, data: []u8) -> Texture_Id {
	if s.t == nil {
		return 0
	}
	work.lane_alone()
	info, err := image.info(data)
	if err != .None || info.width <= 0 || info.height <= 0 {
		return 0
	}
	n := info.width * info.height
	im := Staged_Image{width = info.width, height = info.height}
	if info.format == .HDR {
		floats, aerr := scratch_slice(f32, n * 4)
		if aerr != nil || image.decode_float_into(data, floats) != .None {
			return 0
		}
		im.floats = floats
	} else {
		pixels, aerr := scratch_slice(u8, n * 4)
		if aerr != nil || image.decode_into(data, pixels, context.temp_allocator) != .None {
			return 0
		}
		im.pixels = pixels
	}
	append(&s.images, im)
	return Texture_Id(len(s.t.list) + len(s.images))
}

// Stages RGBA8 `pixels` (as texture_add), which must stay until the stage
// is published.
@(private)
texture_stage_pixels :: proc(s: ^Texture_Stage, pixels: []u8, width, height: int) -> Texture_Id {
	if s.t == nil || width <= 0 || height <= 0 || len(pixels) < width * height * 4 {
		return 0
	}
	append(&s.images, Staged_Image{width = width, height = height, pixels = pixels})
	return Texture_Id(len(s.t.list) + len(s.images))
}

// The staged image with `id` (false: not one of this stage's).
@(private)
texture_stage_get :: proc(s: ^Texture_Stage, id: Texture_Id) -> (im: Staged_Image, ok: bool) {
	if s.t == nil || int(id) <= len(s.t.list) || int(id) > len(s.t.list) + len(s.images) {
		return {}, false
	}
	return s.images[int(id) - len(s.t.list) - 1], true
}

// Adds the staged images to the table, each with the id it was given, and
// empties the stage.
@(private)
texture_stage_publish :: proc(s: ^Texture_Stage) {
	if s.t == nil || len(s.images) == 0 {
		return
	}
	texels, hdr_texels: int
	for im in s.images {
		tex := Texture{width = u32(im.width), height = u32(im.height)}
		texture_levels(&tex)
		if im.floats != nil {
			hdr_texels += int(tex.texel_count)
		} else {
			texels += int(tex.texel_count)
		}
	}
	table_reserve(&s.t.texels, texels)
	table_reserve(&s.t.hdr_texels, hdr_texels)
	table_reserve(&s.t.list, len(s.images))
	for im in s.images {
		if im.floats != nil {
			texture_add_hdr(s.t, im.floats, im.width, im.height)
		} else {
			texture_add(s.t, im.pixels, im.width, im.height)
		}
	}
	clear(&s.images)
}

// 2x2 box downsample for mipmap generation, clamping at odd edges.
@(private = "file")
downsample_mip :: proc "contextless" (src: [][4]u8, sw, sh: int, dst: [][4]u8, dw, dh: int) #no_bounds_check {
	for y in 0 ..< dh {
		row0 := min(y * 2, sh - 1) * sw
		row1 := min(y * 2 + 1, sh - 1) * sw
		dst_row := y * dw
		for x in 0 ..< dw {
			x0, x1 := min(x * 2, sw - 1), min(x * 2 + 1, sw - 1)
			a := linalg.array_cast(src[row0 + x0], u32)
			b := linalg.array_cast(src[row0 + x1], u32)
			c := linalg.array_cast(src[row1 + x0], u32)
			d := linalg.array_cast(src[row1 + x1], u32)
			dst[dst_row + x] = linalg.array_cast((a + b + c + d + 2) / 4, u8)
		}
	}
}

// 2x2 box downsample of an HDR level, in f32.
@(private = "file")
downsample_mip_hdr :: proc "contextless" (src: [][4]f16, sw, sh: int, dst: [][4]f16, dw, dh: int) #no_bounds_check {
	for y in 0 ..< dh {
		row0 := min(y * 2, sh - 1) * sw
		row1 := min(y * 2 + 1, sh - 1) * sw
		for x in 0 ..< dw {
			x0, x1 := min(x * 2, sw - 1), min(x * 2 + 1, sw - 1)
			sum := from_halves(src[row0 + x0]) + from_halves(src[row0 + x1]) + from_halves(src[row1 + x0]) + from_halves(src[row1 + x1])
			dst[y * dw + x] = to_halves(sum * 0.25)
		}
	}
}

BILINEAR_SCALE :: 256
TEXEL_NORM :: 1.0 / (f32(BILINEAR_SCALE * BILINEAR_SCALE) * 255.0)

// Bilinearly samples one level of an equirectangular map (v = 1 is row 0)
// with 8-bit fixed-point subtexel weights, as GPU filtering: u wrapping, v
// clamped at the poles. The environment's bake reads its source with it;
// the renderers' shading samples through oksl and the GPU.
@(private)
sample_mip :: proc "contextless" (mip: [][4]u8, w, h: int, uv: Vec2) -> Vec4 #no_bounds_check {
	tc := Vec2{linalg.fract(uv.x), clamp(1 - uv.y, 0, 1)}
	st := tc * Vec2{f32(w), f32(h)} - 0.5
	f0 := linalg.floor(st)
	p0 := linalg.array_cast(f0, int)
	wt := linalg.clamp(linalg.array_cast(linalg.round((st - f0) * f32(BILINEAR_SCALE)), i32), 0, BILINEAR_SCALE)
	inv_wt := BILINEAR_SCALE - wt
	w00 := inv_wt.x * inv_wt.y
	w10 := wt.x * inv_wt.y
	w01 := inv_wt.x * wt.y
	w11 := wt.x * wt.y

	ix0 := p0.x + w if p0.x < 0 else (p0.x - w if p0.x >= w else p0.x)
	ix1 := 0 if ix0 + 1 >= w else ix0 + 1
	iy0, iy1 := clamp(p0.y, 0, h - 1), clamp(p0.y + 1, 0, h - 1)

	row0, row1 := iy0 * w, iy1 * w
	c00 := linalg.array_cast(mip[row0 + ix0], i32)
	c10 := linalg.array_cast(mip[row0 + ix1], i32)
	c01 := linalg.array_cast(mip[row1 + ix0], i32)
	c11 := linalg.array_cast(mip[row1 + ix1], i32)
	return linalg.array_cast(w00 * c00 + w10 * c10 + w01 * c01 + w11 * c11, f32) * TEXEL_NORM
}

// `sample_mip` for an HDR level: the same 8-bit subtexel weights (as GPU
// filtering), linear values.
@(private)
sample_mip_hdr :: proc "contextless" (mip: [][4]f16, w, h: int, uv: Vec2) -> Vec4 #no_bounds_check {
	tc := Vec2{linalg.fract(uv.x), clamp(1 - uv.y, 0, 1)}
	st := tc * Vec2{f32(w), f32(h)} - 0.5
	f0 := linalg.floor(st)
	p0 := linalg.array_cast(f0, int)
	wt := linalg.array_cast(linalg.clamp(linalg.array_cast(linalg.round((st - f0) * f32(BILINEAR_SCALE)), i32), 0, BILINEAR_SCALE), f32) * (1.0 / BILINEAR_SCALE)
	ix0 := p0.x + w if p0.x < 0 else (p0.x - w if p0.x >= w else p0.x)
	ix1 := 0 if ix0 + 1 >= w else ix0 + 1
	iy0, iy1 := clamp(p0.y, 0, h - 1), clamp(p0.y + 1, 0, h - 1)
	row0, row1 := iy0 * w, iy1 * w
	top := linalg.lerp(from_halves(mip[row0 + ix0]), from_halves(mip[row0 + ix1]), wt.x)
	bottom := linalg.lerp(from_halves(mip[row1 + ix0]), from_halves(mip[row1 + ix1]), wt.x)
	return linalg.lerp(top, bottom, wt.y)
}

