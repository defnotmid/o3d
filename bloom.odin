package o3d


import "deps:oksl"
import work "deps:oplat/work"

// Bloom over a frame's light, before its tone mapping, as ovg's `.Bloom` filter
// over a 2D layer: the same numbers give the same glow. Each pixel's light above
// the threshold (per channel, so it works past white, and nothing pops as light
// crosses it), halved level by level, then a Gaussian of `radius` pixels on the
// level where that is a few texels, which the frame's light gets a share of
// where it is tone mapped, so no pass at the frame's size is added. The same
// chain runs on the GPU (the same post.frag passes), after the frame's
// motion blur.

// A scene's bloom; a strength or radius of 0 is none.
Bloom :: struct {
	// Light above this glows, in the scene's linear light.
	threshold: f32,
	// How much of the light above it is added, spread out.
	strength:  f32,
	// The Gaussian's sigma, pixels.
	radius:    f32,
}

BLOOM_MAX_LEVELS :: 8
// The level is the first where the Gaussian's sigma is under this many texels.
BLOOM_LEVEL_SIGMA :: 4
// The most sigma a level takes when a small frame has no smaller one.
BLOOM_MOST_SIGMA :: 32

// A frame's chain: its levels (the first at half the frame's size), the
// Gaussian's sigma on the last in its texels, the threshold, the share the
// frame gets.
Bloom_Chain :: struct {
	levels:    int,
	sigma:     f32,
	threshold: f32,
	gain:      f32,
}

// The chain for a `width x height` frame.
bloom_of :: proc "contextless" (b: Bloom, width, height: int) -> (c: Bloom_Chain, ok: bool) {
	if !(b.strength > 0) || !(b.radius > 0) {
		return
	}
	c.levels = 1
	c.sigma = b.radius / 2
	for c.levels < BLOOM_MAX_LEVELS && c.sigma >= BLOOM_LEVEL_SIGMA && (2 << uint(c.levels)) < min(width, height) {
		c.levels += 1
		c.sigma /= 2
	}
	c.sigma = min(c.sigma, BLOOM_MOST_SIGMA)
	c.threshold = max(b.threshold, 0)
	c.gain = b.strength
	return c, true
}

// Level `k`'s size for a `width x height` frame.
bloom_level_size :: #force_inline proc "contextless" (width, height, k: int) -> (w, h: int) {
	shift := uint(k + 1)
	round := (1 << shift) - 1
	return max((width + round) >> shift, 1), max((height + round) >> shift, 1)
}

// The chain's levels, and the Gaussian's first axis on the last, the caller's,
// kept warm across frames.
Bloom_Tables :: struct {
	levels: [BLOOM_MAX_LEVELS][dynamic][4]f32,
	across: [dynamic][4]f32,
}

bloom_tables_destroy :: proc(t: ^Bloom_Tables) {
	for &l in t.levels {
		delete(l)
	}
	delete(t.across)
	t^ = {}
}

// What the frame's light gets: the chain's last level, blurred (its glow)
// and the share of it added.
Bloom_Output :: struct {
	glow:          [][4]f32,
	width, height: int,
	gain:          f32,
}

// One pass in a frame's bloom chain. `src` and `dst` index the chain's level
// table (`-2` reads the input light, `-1` reads/writes the scratch `across` target).
Bloom_Step :: struct {
	pass:          Pass,
	width, height: int,
	src, dst:      int,
	block:         Post_Block,
}

// Builds the sequence of bloom passes and their Post_Blocks for a `width x height` frame.
bloom_steps :: proc "contextless" (c: Bloom_Chain, width, height: int, out: ^[BLOOM_MAX_LEVELS + 2]Bloom_Step) -> int {
	block := Post_Block {
		frame          = {f32(width), f32(height), 0, 0},
		bloom          = {c.threshold, c.sigma, 0, 0},
		linear_sampler = SAMPLER_FRAME,
	}
	w, h := bloom_level_size(width, height, 0)
	out[0] = {pass = .Bloom_Bright, width = w, height = h, src = -2, dst = 0, block = block}
	n := 1
	for k in 1 ..< c.levels {
		w, h = bloom_level_size(width, height, k)
		block.bloom_size = {0, 0, f32(w), f32(h)}
		out[n] = {pass = .Bloom_Down, width = w, height = h, src = k - 1, dst = k, block = block}
		n += 1
	}
	last := c.levels - 1
	block.bloom_size = {1, 0, f32(w), f32(h)}
	out[n] = {pass = .Bloom_Blur, width = w, height = h, src = last, dst = -1, block = block}
	n += 1
	block.bloom_size = {0, 1, f32(w), f32(h)}
	out[n] = {pass = .Bloom_Blur, width = w, height = h, src = -1, dst = last, block = block}
	n += 1
	return n
}

// The chain over `frame` (`width x height` light): post.frag's bloom passes,
// as the GPU's `record_bloom`. Lane code: every lane calls it with the same
// arguments, and its glow is whole when it returns. Stopped lanes (oplat's
// work.stopped()) leave its levels partly written.
@(private)
bloom_run :: proc(pl: ^Post_Lanes, t: ^Bloom_Tables, c: Bloom_Chain, frame: [][4]f32, width, height: int, programs: ^Programs) -> Bloom_Output {
	steps: [BLOOM_MAX_LEVELS + 2]Bloom_Step
	n := bloom_steps(c, width, height, &steps)
	if lane, _ := work.lane_here(); lane == 0 {
		passes: [BLOOM_MAX_LEVELS + 2]Pass
		for &s, k in steps[:n] {
			table_grow_non_zero(&t.across if s.dst == -1 else &t.levels[s.dst], s.width * s.height)
			passes[k] = s.pass
		}
		post_begin(pl, programs, passes[:n])
	}
	work.lane_sync()
	last_w, last_h := 0, 0
	for &s, k in steps[:n] {
		dst_buf := t.across[:] if s.dst == -1 else t.levels[s.dst][:]
		out := [1][][4]f32{dst_buf[:s.width * s.height]}
		maps: Post_Images
		if s.pass == .Bloom_Bright {
			maps[.Light] = oksl.channel_image(frame[:width * height], width, height)
		} else {
			prev_w, prev_h := s.width, s.height
			if s.pass == .Bloom_Down {
				prev_w, prev_h = bloom_level_size(width, height, s.src)
			}
			src_buf := t.across[:] if s.src == -1 else t.levels[s.src][:]
			maps[.Bloom] = oksl.channel_image(src_buf[:prev_w * prev_h], prev_w, prev_h)
		}
		post_run(pl, k, programs, s.pass, &s.block, maps, out[:], s.width, s.height)
		// The next step reads this one's level.
		work.lane_sync()
		last_w, last_h = s.width, s.height
	}
	return {t.levels[c.levels - 1][:last_w * last_h], last_w, last_h, c.gain}
}
