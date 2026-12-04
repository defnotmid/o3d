package o3d

// The frame's passes after its light on the CPU: shaders/post.frag's
// programs (shading.odin's POST_PASSES), each run by oksl over its target
// in bands of rows across the caller's lanes, as the GPU draws them
// (`oplatgpu`'s post_draw): the output, bloom's chain, the depth of
// field's phases and the motion blur's.

import "core:mem"
import "core:slice"

import "deps:oksl"
import work "deps:oplat/work"

// What a post pass reads under a name (oksl.channel_image: 4, 2 or 1
// floats a texel, `width x height`): its texture table, Post_Block.maps
// each name's index in it; bloom read bilinearly, the rest by texel, as
// the GPU's samplers.
Post_Images :: [Pass_Map]oksl.Channel_Image

// Rows a band of a post pass runs (oksl's batches are 8 x 8).
@(private = "file")
POST_ROWS :: 8

// A thread's working memory for post passes: oksl's registers, and the
// light of the rows it packs into a frame's pixels (STAGE_ROWS at a time).
Post_Worker :: struct {
	vm:   oksl.Scratch,
	band: [dynamic][4]f32,
}

// What the lanes of a chain of post passes share: a Post_Worker per lane,
// and per pass of the chain the next band a lane takes (atomic).
Post_Lanes :: struct {
	workers: [dynamic]Post_Worker,
	next:    [dynamic]int,
}

post_lanes_destroy :: proc(pl: ^Post_Lanes) {
	for &w in pl.workers {
		oksl.scratch_destroy(&w.vm)
		delete(w.band)
	}
	delete(pl.workers)
	delete(pl.next)
}

// On lane 0, before the sync point a chain of post passes starts with:
// compiles the chain's `passes` (the lanes only read them), and sizes
// `pl` to the lanes and to the chain's passes, none of their bands taken.
@(private)
post_begin :: proc(pl: ^Post_Lanes, p: ^Programs, passes: []Pass) {
	for pass in passes {
		pass_get(p, pass)
	}
	if _, lanes := work.lane_here(); len(pl.workers) < lanes {
		resize(&pl.workers, lanes)
	}
	resize(&pl.next, len(passes))
	slice.zero(pl.next[:])
}

@(private = "file")
Post_Job :: struct {
	x:             ^Pass_Program,
	block:         Post_Block,
	push:          Pass_Push,
	spans:         [1]oksl.Gpu_Span,
	maps:          Post_Images,
	targets:       [][][4]f32,
	pixels:        []u8,
	width, height: int,
}

// Builds the shared Post_Block for the `.Output` tone-mapping pass.
post_output_block :: proc "contextless" (width, height: int, tone_mapping: Tone_Mapping, tone_exposure, bloom_gain: f32) -> Post_Block {
	return {
		tone           = {f32(tone_mapping), tone_exposure if tone_exposure > 0 else 1, 0, 0},
		frame          = {f32(width), f32(height), 0, 0},
		bloom          = {0, 0, bloom_gain, 0},
		linear_sampler = SAMPLER_FRAME,
	}
}

// Post pass `pass`, the `k`th of its chain (post_begin), over `width x
// height` into `targets` (one per output location, `width x height` texels
// each), reading `maps` (one not given reads 0), its block from `block`.
// Lane code with no sync point: every lane calls it with the same
// arguments, after the sync point its chain's post_begin or the pass it
// reads is followed by, and takes bands until none is left; the targets
// are whole at the lanes' next sync point. Stopped lanes (oplat's
// work.stopped()) leave `targets` partly written.
@(private)
post_run :: proc(pl: ^Post_Lanes, k: int, p: ^Programs, pass: Pass, block: ^Post_Block, maps: Post_Images, targets: [][][4]f32, width, height: int) {
	post_bands(pl, k, p, pass, block, maps, {targets = targets, width = width, height = height})
}

// Post pass `pass`'s light (sRGB-encoded, premultiplied) into `pixels`
// (RGBA8, `width x height`), as post_run reads; the light stays in its
// lane's Post_Worker, STAGE_ROWS at a time, until it is packed.
@(private)
post_run_pixels :: proc(pl: ^Post_Lanes, k: int, p: ^Programs, pass: Pass, block: ^Post_Block, maps: Post_Images, pixels: []u8, width, height: int) {
	post_bands(pl, k, p, pass, block, maps, {pixels = pixels[:width * height * 4], width = width, height = height})
}

@(private = "file")
post_bands :: proc(pl: ^Post_Lanes, k: int, p: ^Programs, pass: Pass, block: ^Post_Block, maps: Post_Images, job: Post_Job) {
	j := job
	x := pass_get(p, pass)
	if x == nil || j.width <= 0 || j.height <= 0 {
		return
	}
	j.x, j.block, j.maps = x, block^, maps
	for m in Pass_Map {
		j.block.maps[m] = Gpu_Texture(m)
	}
	j.block.linear_sampler = SAMPLER_FRAME
	j.spans[0], j.push = pass_span(&j.block)
	lane, _ := work.lane_here()
	w := &pl.workers[lane]
	program, push := &j.x.pipeline.fragment.program, mem.ptr_to_bytes(&j.push)
	opts := oksl.Run_Options{spans = j.spans[:], textures = ([^]oksl.Channel_Image)(&j.maps)[:len(Pass_Map)], samplers = oksl.OPLAT_SAMPLERS[:]}
	bands := (j.height + POST_ROWS - 1) / POST_ROWS
	for {
		band := lane_take(&pl.next[k], bands) or_break
		y := band * POST_ROWS
		h := min(POST_ROWS, j.height - y)
		if j.pixels == nil {
			opts.y, opts.w, opts.h, opts.region_targets = y, j.width, h, false
			oksl.run_targets(program, push, j.width, j.height, j.targets, &w.vm, opts)
			continue
		}
		table_grow_non_zero(&w.band, j.width * STAGE_ROWS)
		for r0 := y; r0 < y + h; r0 += STAGE_ROWS {
			n := j.width * min(STAGE_ROWS, y + h - r0)
			light := [1][][4]f32{w.band[:n]}
			opts.y, opts.w, opts.h, opts.region_targets = r0, j.width, n / j.width, true
			oksl.run_targets(program, push, j.width, j.height, light[:], &w.vm, opts)
			post_pixels(w.band[:n], j.pixels[r0 * j.width * 4:][:n * 4])
		}
	}
}

// Pixels (RGBA8, premultiplied) from a post pass's light (sRGB-encoded,
// premultiplied), as the GPU's UNORM target rounds it.
@(private = "file")
post_pixels :: proc(light: [][4]f32, pixels: []u8) {
	for c, i in light {
		for k in 0 ..< 4 {
			pixels[i * 4 + k] = u8(clamp(c[k], 0, 1) * 255 + 0.5)
		}
	}
}
