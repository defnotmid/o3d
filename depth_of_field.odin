package o3d

import "core:math"

import "deps:oksl"
import work "deps:oplat/work"

// Depth of field on the software renderer (`focus_of`), post.frag's focus
// passes as the GPU runs them: once the frame's pass has resolved its light
// into `Software.frame` (and blurred it along its motion), the largest blur
// per tile and near it from the frame's depth, a half-size copy, then the
// gather, written as the frame's pixels.

// The tables: the tiles' rows' largest blur, the tiles', the largest near
// each, the half-size copy's light and keys.
@(private)
Focus_Tables :: struct {
	rows, tiles, near: [dynamic][4]f32,
	half, half_keys:   [dynamic][4]f32,
}

@(private)
focus_tables_destroy :: proc(t: ^Focus_Tables) {
	delete(t.rows)
	delete(t.tiles)
	delete(t.near)
	delete(t.half)
	delete(t.half_keys)
}

// Focus tile and half-resolution dimensions for a `width x height` frame.
focus_sizes :: proc "contextless" (width, height: int) -> (tiles_w, tiles_h, half_w, half_h: int) {
	return (width + FOCUS_TILE - 1) / FOCUS_TILE, (height + FOCUS_TILE - 1) / FOCUS_TILE, (width + 1) / 2, (height + 1) / 2
}

// A frame's depth-of-field chain sizes and shared Post_Block.
Focus_Chain :: struct {
	tiles_w, tiles_h: int,
	half_w, half_h:   int,
	block:            Post_Block,
}

// Computes the depth-of-field pass dimensions and Post_Block for `width x height`.
focus_chain :: proc "contextless" (width, height: int, f: Focus, camera: Camera, tone_mapping: Tone_Mapping, tone_exposure, bloom_gain: f32) -> Focus_Chain {
	tiles_w, tiles_h, half_w, half_h := focus_sizes(width, height)
	near := camera.near if camera.near > 0 else 0.1
	far := camera.far if camera.far > near else near * 1e4
	return {
		tiles_w = tiles_w,
		tiles_h = tiles_h,
		half_w  = half_w,
		half_h  = half_h,
		block = {
			tone           = {f32(tone_mapping), tone_exposure if tone_exposure > 0 else 1, 0, 0},
			lens           = {f.focus, f.blur, f.max_blur, math.ceil(f.max_blur / FOCUS_TILE)},
			camera         = {near, far, 1 if camera.orthographic else 0, 0},
			frame          = {f32(width), f32(height), f32(tiles_w), f32(tiles_h)},
			bloom          = {0, 0, bloom_gain, 0},
			linear_sampler = SAMPLER_FRAME,
		},
	}
}

// The frame's pixels from its light (`frame`: `s.frame`, or that blurred
// along its motion) and depth (`s.depth_map`), blurred by `f`, the bloom
// added, tone mapped and encoded: post.frag's focus passes, as the GPU's.
@(private)
depth_of_field :: proc(s: ^Software, frame: [][4]f32, f: Focus, camera: Camera, tone_mapping: Tone_Mapping, tone_exposure: f32, bloom: Bloom_Output, pool: ^work.Pool) {
	w, h := s.width, s.height
	n := w * h
	fc := focus_chain(w, h, f, camera, tone_mapping, tone_exposure, bloom.gain)
	tiles_w, tiles_h, half_w, half_h := fc.tiles_w, fc.tiles_h, fc.half_w, fc.half_h
	block := fc.block
	t := &s.focus
	table_grow_non_zero(&t.rows, tiles_w * h)
	table_grow_non_zero(&t.tiles, tiles_w * tiles_h)
	table_grow_non_zero(&t.near, tiles_w * tiles_h)
	table_grow_non_zero(&t.half, half_w * half_h)
	table_grow_non_zero(&t.half_keys, half_w * half_h)
	light := oksl.channel_image(frame[:n], w, h)
	depth := oksl.channel_image(s.depth_map[:n], w, h)
	p, sc := &s.programs, &s.post_workers
	rows := [1][][4]f32{t.rows[:]}
	post_run(p, sc, .Focus_Rows, &block, #partial {.Depth = depth}, rows[:], tiles_w, h, pool)
	tiles := [1][][4]f32{t.tiles[:]}
	post_run(p, sc, .Focus_Tiles, &block, #partial {.Tiles = oksl.channel_image(t.rows[:], tiles_w, h)}, tiles[:], tiles_w, tiles_h, pool)
	near_tiles := [1][][4]f32{t.near[:]}
	post_run(p, sc, .Focus_Near, &block, #partial {.Tiles = oksl.channel_image(t.tiles[:], tiles_w, tiles_h)}, near_tiles[:], tiles_w, tiles_h, pool)
	halves := [2][][4]f32{t.half[:], t.half_keys[:]}
	post_run(p, sc, .Focus_Half, &block, #partial {.Light = light, .Depth = depth}, halves[:], half_w, half_h, pool)
	maps := #partial Post_Images {
		.Light     = light,
		.Bloom     = oksl.channel_image(bloom.glow, bloom.width, bloom.height),
		.Depth     = depth,
		.Tiles     = oksl.channel_image(t.near[:], tiles_w, tiles_h),
		.Half      = oksl.channel_image(t.half[:], half_w, half_h),
		.Half_Keys = oksl.channel_image(t.half_keys[:], half_w, half_h),
	}
	post_run_pixels(p, sc, .Focus_Gather, &block, maps, s.pixels, w, h, pool)
}
