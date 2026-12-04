package o3d

import "core:math"

import "deps:oksl"
import work "deps:oplat/work"

// Motion blur over a frame's light, McGuire, Hennessy, Bukowski and Osman's
// reconstruction filter ("A Reconstruction Filter for Plausible Motion
// Blur", 2012): each pixel's velocity (its motion over the shutter's first
// half, in pixels) cut to `max_blur`, the longest per tile of `max_blur`
// pixels and the longest about each tile, then each pixel gathered across
// its tiles' longest, post.frag's MOTION_TAPS points from one end to the other, each
// weighted by whether it lies in front (its nearness) and whether its own
// motion or the pixel's reaches across them: a fast foreground smears over
// a still background and not the reverse. The same filter runs on the GPU
// (the same post.frag passes); o3d's own frames take it before their
// depth of field.

// The filter's parameters.
Motion_Blur :: struct {
	// The longest half streak, pixels: longer velocities are cut to it, and
	// the tiles are as wide.
	max_blur:    f32,
	// Nearnesses (larger is nearer) closer than this are one surface.
	depth_scale: f32,
}

// The filter's tables, the caller's, kept warm across frames: its tiles'
// rows' longest velocity, the tiles', the longest about each, and the
// programs and scratch it runs them with (post.odin).
Motion_Tables :: struct {
	rows, tiles, around: [dynamic][4]f32,
	programs:            Programs,
	post:                Post_Lanes,
}

motion_tables_destroy :: proc(t: ^Motion_Tables) {
	delete(t.rows)
	delete(t.tiles)
	delete(t.around)
	programs_destroy(&t.programs)
	post_lanes_destroy(&t.post)
	t^ = {}
}

// o3d's frames give -ln(distance) as nearness, so points within 2% of each
// other's distance are one surface.
MOTION_DEPTH_SCALE :: 0.02
// The nearness o3d's frames give where nothing is drawn.
MOTION_FAR :: -1e4

// The filter's parameters for an o3d frame `height` pixels high through
// camera `c`: its longest half streak (`Camera.max_blur`) in pixels, and
// o3d's nearness (-ln(distance)) compared at MOTION_DEPTH_SCALE.
motion_params :: proc "contextless" (c: Camera, height: int) -> Motion_Blur {
	return {max_blur = (c.max_blur if c.max_blur > 0 else MOTION_MAX_BLUR) * f32(height), depth_scale = MOTION_DEPTH_SCALE}
}

// A frame's motion-blur chain parameters and base Post_Block for `width x height`.
Motion_Chain :: struct {
	tile:           int,
	tiles_w, tiles_h: int,
	block:          Post_Block,
}

// Computes the motion tile dimensions and shared Post_Block for `width x height` and `params`.
motion_chain :: proc "contextless" (width, height: int, params: Motion_Blur) -> Motion_Chain {
	tile := max(int(math.ceil(params.max_blur)), 1)
	tiles_w, tiles_h := (width + tile - 1) / tile, (height + tile - 1) / tile
	return {
		tile    = tile,
		tiles_w = tiles_w,
		tiles_h = tiles_h,
		block = {
			frame          = {f32(width), f32(height), 0, 0},
			motion         = {max(params.max_blur, 0), params.depth_scale if params.depth_scale > 0 else MOTION_DEPTH_SCALE, f32(tile), 0},
			motion_size    = {0, 0, f32(tiles_w), f32(tiles_h)},
			linear_sampler = SAMPLER_FRAME,
		},
	}
}

// `color` (premultiplied light, rows from the top) blurred along `velocity`
// into `out` (not `color`), each `width x height`, `nearness` ordering what
// overlaps. post.frag's motion passes, as the GPU's `record_motion_blur`.
// Lane code, as software_render is: alone on a thread that is no lane; in
// lanes, called by every lane with the same arguments, the rows shared
// among them, and `out` is whole when it returns. A Motion_Tables blurs one
// image at a time, and lanes grow its per-lane scratch, so each lane's
// context.allocator must be safe to use from every lane and outlive the
// tables. Where the lanes' stop flag is set (oplat's work.stopped()), `out`
// is left partly written.
motion_blur :: proc(t: ^Motion_Tables, color: [][4]f32, velocity: [][2]f32, nearness: []f32, width, height: int, params: Motion_Blur, out: [][4]f32) {
	mc := motion_chain(width, height, params)
	block := mc.block
	tiles_w, tiles_h := mc.tiles_w, mc.tiles_h
	if lane, _ := work.lane_here(); lane == 0 {
		table_grow_non_zero(&t.rows, tiles_w * height)
		table_grow_non_zero(&t.tiles, tiles_w * tiles_h)
		table_grow_non_zero(&t.around, tiles_w * tiles_h)
		post_begin(&t.post, &t.programs, {.Motion_Rows, .Motion_Tiles, .Motion_Around, .Motion_Gather})
	}
	work.lane_sync()
	// Each pass reads the one before it, whole at the sync point between.
	n := width * height
	vel := oksl.channel_image(velocity[:n], width, height)
	rows := [1][][4]f32{t.rows[:]}
	post_run(&t.post, 0, &t.programs, .Motion_Rows, &block, #partial {.Velocity = vel}, rows[:], tiles_w, height)
	work.lane_sync()
	tiles := [1][][4]f32{t.tiles[:]}
	post_run(&t.post, 1, &t.programs, .Motion_Tiles, &block, #partial {.Motion = oksl.channel_image(t.rows[:], tiles_w, height)}, tiles[:], tiles_w, tiles_h)
	work.lane_sync()
	around := [1][][4]f32{t.around[:]}
	post_run(&t.post, 2, &t.programs, .Motion_Around, &block, #partial {.Motion = oksl.channel_image(t.tiles[:], tiles_w, tiles_h)}, around[:], tiles_w, tiles_h)
	work.lane_sync()
	gathered := [1][][4]f32{out[:n]}
	maps := #partial Post_Images {
		.Light    = oksl.channel_image(color[:n], width, height),
		.Velocity = vel,
		.Nearness = oksl.channel_image(nearness[:n], width, height),
		.Motion   = oksl.channel_image(t.around[:], tiles_w, tiles_h),
	}
	post_run(&t.post, 3, &t.programs, .Motion_Gather, &block, maps, gathered[:], width, height)
	work.lane_sync()
}
