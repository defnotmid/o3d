package o3d_sdlgpu

import "core:fmt"
import "core:slice"

import sdl "vendor:sdl3"

import o3d ".."
import parity "../parity"

PARITY_MIN_PSNR :: parity.PARITY_MIN_PSNR
Parity_Assets :: parity.Parity_Assets
Parity_Case :: parity.Parity_Case
parity_assets_destroy :: parity.parity_assets_destroy
test_scene :: parity.test_scene

// Draws a case on both renderers: the PSNR between their frames, and the
// frames (premultiplied RGBA8, the caller deletes them); `err` when the
// case could not be built or drawn. When `gpu_light` / `cpu_light` are non-nil,
// reads back the resolved pre-output linear light as `[4]f32`.
parity_check :: proc(g: ^GPU, c: Parity_Case, gpu_light: ^[][4]f32 = nil, cpu_light: ^[][4]f32 = nil) -> (psnr: f64, gpu_px, cpu_px: []u8, err: string) {
	a := Parity_Assets{shaders = {formats = shader_formats(g)}}
	defer parity_assets_destroy(&a)
	if e := c.build(&a); e != "" {
		return 0, nil, nil, fmt.tprintf("%s: %s", c.name, e)
	}
	w, h := u32(c.width), u32(c.height)
	out := target(g, w, h)
	defer sdl.ReleaseGPUTexture(g.device, out)
	if e := render(g, &a.scene, &a.geos, &a.shaders, out, w, h, textures = &a.textures); e != nil {
		return 0, nil, nil, fmt.tprintf("%s: GPU render: %v", c.name, e)
	}
	if gpu_light != nil {
		l, lerr := read_light(g, w, h)
		if lerr != nil {
			return 0, nil, nil, fmt.tprintf("%s: read_light: %v", c.name, lerr)
		}
		gpu_light^ = l
	}
	gpu_px, _ = read(g, out, w, h)
	sw: o3d.Software
	defer o3d.software_destroy(&sw)
	cpu_px = parity.clone_pixels(o3d.software_render(&sw, &a.scene, &a.geos, &a.shaders, c.width, c.height, nil, &a.textures))
	if cpu_light != nil {
		cpu_light^ = slice.clone(sw.frame[:c.width * c.height])
	}
	psnr = parity.psnr(cpu_px, gpu_px)
	return
}

// The frame's depth as distance (`record_depth_into`, recorded after the
// render in its command buffer) against `o3d.depth_image` of the software
// renderer's, over the depth check's cases and the labels: drawn where the
// software renderer drew and within 1e-3 of its distance (relatively), and
// the given far where nothing was; at most 1 in 2000 texels may differ (as
// in `depth_check`).
depth_image_check :: proc(g: ^GPU) -> (err: string) {
	NAMES :: [?]string{"shadow", "alpha_map", "curves", "labels"}
	FAR :: 1000
	for name in NAMES {
		c, _ := parity.find_case(name)
		a := Parity_Assets{shaders = {formats = shader_formats(g)}}
		defer parity_assets_destroy(&a)
		if e := c.build(&a); e != "" {
			return fmt.tprintf("depth image: %s: %s", name, e)
		}
		a.scene.depth = true
		w, h := u32(c.width), u32(c.height)
		out := target(g, w, h)
		defer sdl.ReleaseGPUTexture(g.device, out)
		img := depth_image_target(g, w, h)
		defer sdl.ReleaseGPUTexture(g.device, img)
		cmd := sdl.AcquireGPUCommandBuffer(g.device)
		if e := render(g, &a.scene, &a.geos, &a.shaders, out, w, h, cmd, &a.textures); e != nil {
			_ = sdl.CancelGPUCommandBuffer(cmd)
			return fmt.tprintf("depth image: %s: render: %v", name, e)
		}
		if e := record_depth_into(g, &g.job, img, FAR, cmd); e != nil {
			_ = sdl.CancelGPUCommandBuffer(cmd)
			return fmt.tprintf("depth image: %s: %v", name, e)
		}
		fence := sdl.SubmitGPUCommandBufferAndAcquireFence(cmd)
		if fence == nil {
			return "depth image: submit failed"
		}
		_ = sdl.WaitForGPUFences(g.device, true, &fence, 1)
		sdl.ReleaseGPUFence(g.device, fence)
		got, rerr := read_depth_image(g, img, w, h)
		defer delete(got)
		if rerr != nil || len(got) != int(w * h * 4) {
			return fmt.tprintf("depth image: %s: no GPU image", name)
		}
		sw: o3d.Software
		defer o3d.software_destroy(&sw)
		o3d.software_render(&sw, &a.scene, &a.geos, &a.shaders, int(w), int(h), nil, &a.textures)
		want := make([]f16, w * h * 4, context.temp_allocator)
		o3d.software_depth_image(&sw, FAR, want)
		if cerr := parity.check_depth_image_buffers(name, w, h, want, got); cerr != "" {
			return cerr
		}
	}
	a := Parity_Assets{shaders = {formats = shader_formats(g)}}
	defer parity_assets_destroy(&a)
	parity.test_scene(&a.scene, &a.geos)
	img := depth_image_target(g, 16, 16)
	defer sdl.ReleaseGPUTexture(g.device, img)
	out := target(g, 16, 16)
	defer sdl.ReleaseGPUTexture(g.device, out)
	if render(g, &a.scene, &a.geos, &a.shaders, out, 16, 16) != nil {
		return "depth image: render without depth"
	}
	if e := record_depth_into(g, &g.job, img, FAR, nil); e != .Not_Prepared {
		return fmt.tprintf("depth image: without Scene.depth (%v)", e)
	}
	return ""
}

// ---- external textures ------------------------------------------------------------------

// External textures (`o3d.texture_add_external`): a frame drawn with the
// host's GPU texture bound to one is the same bytes as with its pixels
// uploaded as an image (magnified, so neither samples past its base level);
// with nothing bound, or bound for another table, the same as with no map.
// Not a software parity case (the software renderer has no such pixels);
// gpu_test.odin and tools/gpu_check run it. `err` says what differed.
external_check :: proc(g: ^GPU) -> (err: string) {
	TW, TH :: parity.EXTERNAL_TEX_W, parity.EXTERNAL_TEX_H
	px: [TW * TH * 4]u8
	parity.make_external_pixels(&px)
	a := Parity_Assets{shaders = {formats = shader_formats(g)}}
	defer parity_assets_destroy(&a)
	parity.build_external_scene(&a)

	images, externals, other: o3d.Textures
	defer o3d.textures_destroy(&images)
	defer o3d.textures_destroy(&externals)
	defer o3d.textures_destroy(&other)
	image_id := o3d.texture_add(&images, px[:], TW, TH)
	external_id := o3d.texture_add_external(&externals, TW, TH)
	o3d.texture_add_external(&other, TW, TH)

	frame :: proc(g: ^GPU, a: ^Parity_Assets, textures: ^o3d.Textures, id: o3d.Texture_Id) -> []u8 {
		W, H :: 160, 120
		a.scene.draws.material[0].color_map = id
		out := target(g, W, H)
		defer sdl.ReleaseGPUTexture(g.device, out)
		if render(g, &a.scene, &a.geos, nil, out, W, H, textures = textures) != nil {
			return nil
		}
		frame, _ := read(g, out, W, H)
		return frame
	}
	plain := frame(g, &a, nil, 0)
	defer delete(plain)
	image := frame(g, &a, &images, image_id)
	defer delete(image)
	unbound := frame(g, &a, &externals, external_id)
	defer delete(unbound)

	tex := sdl.CreateGPUTexture(g.device, {type = .D2, format = COLOR_FORMAT, usage = {.SAMPLER}, width = TW, height = TH, layer_count_or_depth = 1, num_levels = 1, sample_count = ._1})
	if tex == nil {
		return "external: no GPU texture"
	}
	defer sdl.ReleaseGPUTexture(g.device, tex)
	transfer := sdl.CreateGPUTransferBuffer(g.device, {usage = .UPLOAD, size = len(px)})
	mapped := sdl.MapGPUTransferBuffer(g.device, transfer, false)
	copy(([^]u8)(mapped)[:len(px)], px[:])
	sdl.UnmapGPUTransferBuffer(g.device, transfer)
	cmd := sdl.AcquireGPUCommandBuffer(g.device)
	pass := sdl.BeginGPUCopyPass(cmd)
	sdl.UploadToGPUTexture(pass, {transfer_buffer = transfer, pixels_per_row = TW, rows_per_layer = TH}, {texture = tex, w = TW, h = TH, d = 1}, false)
	sdl.EndGPUCopyPass(pass)
	_ = sdl.SubmitGPUCommandBuffer(cmd)
	sdl.ReleaseGPUTransferBuffer(g.device, transfer)

	texture_set_external(g, &other, external_id, tex)
	stale := frame(g, &a, &externals, external_id)
	defer delete(stale)
	texture_set_external(g, &externals, external_id, tex)
	bound := frame(g, &a, &externals, external_id)
	defer delete(bound)
	// The same values as half floats.
	halves := make([][4]f16, TW * TH)
	defer delete(halves)
	parity.make_external_halves(px[:], halves)
	half_tex := sdl.CreateGPUTexture(g.device, {type = .D2, format = .R16G16B16A16_FLOAT, usage = {.SAMPLER}, width = TW, height = TH, layer_count_or_depth = 1, num_levels = 1, sample_count = ._1})
	if half_tex == nil {
		return "external: no RGBA16F GPU texture"
	}
	defer sdl.ReleaseGPUTexture(g.device, half_tex)
	half_bytes := slice.to_bytes(halves)
	transfer = sdl.CreateGPUTransferBuffer(g.device, {usage = .UPLOAD, size = u32(len(half_bytes))})
	mapped = sdl.MapGPUTransferBuffer(g.device, transfer, false)
	copy(([^]u8)(mapped)[:len(half_bytes)], half_bytes)
	sdl.UnmapGPUTransferBuffer(g.device, transfer)
	cmd = sdl.AcquireGPUCommandBuffer(g.device)
	pass = sdl.BeginGPUCopyPass(cmd)
	sdl.UploadToGPUTexture(pass, {transfer_buffer = transfer, pixels_per_row = TW, rows_per_layer = TH}, {texture = half_tex, w = TW, h = TH, d = 1}, false)
	sdl.EndGPUCopyPass(pass)
	_ = sdl.SubmitGPUCommandBuffer(cmd)
	sdl.ReleaseGPUTransferBuffer(g.device, transfer)
	texture_set_external(g, &externals, external_id, half_tex)
	bound_halves := frame(g, &a, &externals, external_id)
	defer delete(bound_halves)
	texture_set_external(g, &externals, external_id, nil)
	return parity.check_external_frames(plain, image, bound, bound_halves, unbound, stale)
}

// ---- prepared jobs ----------------------------------------------------------------------

// Jobs (`prepare`, then `record`) as a host recording at points of its own
// command stream uses them: several cases' scenes on shared tables, each a
// job at its case's size, all prepared, then recorded in reverse into one
// command buffer. Each frame is the same bytes as `render` draws alone;
// recording makes nothing (the GPU's and the jobs' resources are the same
// before and after); a job records once per prepare, and not after another
// job's prepare started the mirrors over for other tables. `err` says what
// differed.
jobs_check :: proc(g: ^GPU) -> (err: string) {
	NAMES :: [?]string{"shadow", "manim", "custom", "textures"}
	N :: len(NAMES)
	cases: [N]Parity_Case
	scenes: [N]o3d.Scene
	a := Parity_Assets{shaders = {formats = shader_formats(g)}}
	defer parity_assets_destroy(&a)
	defer for &scene in scenes {
		o3d.scene_destroy(&scene)
	}
	for name, i in NAMES {
		cases[i], _ = parity.find_case(name)
		if e := cases[i].build(&a); e != "" {
			return fmt.tprintf("jobs: %s: %s", name, e)
		}
		scenes[i], a.scene = a.scene, {}
	}

	outs: [N]^sdl.GPUTexture
	wants: [N][]u8
	defer for i in 0 ..< N {
		if outs[i] != nil {
			sdl.ReleaseGPUTexture(g.device, outs[i])
		}
		delete(wants[i])
	}
	for c, i in cases {
		w, h := u32(c.width), u32(c.height)
		outs[i] = target(g, w, h)
		if e := render(g, &scenes[i], &a.geos, &a.shaders, outs[i], w, h, textures = &a.textures); e != nil {
			return fmt.tprintf("jobs: %s: render: %v", c.name, e)
		}
		wants[i], _ = read(g, outs[i], w, h)
	}

	jobs: [N]Job
	defer for &job in jobs {
		job_destroy(g, &job)
	}
	for c, i in cases {
		if e := prepare(g, &jobs[i], &scenes[i], &a.geos, &a.shaders, u32(c.width), u32(c.height), &a.textures); e != nil {
			return fmt.tprintf("jobs: %s: prepare: %v", c.name, e)
		}
	}
	Made :: struct {
		color, depth, resolved: ^sdl.GPUTexture,
		buffers:                [4]^sdl.GPUBuffer,
		textures, custom:       int,
		job_buffers:            [N][3]^sdl.GPUBuffer,
		shadows:                [N][o3d.MAX_SHADOWS][2]^sdl.GPUTexture,
	}
	made :: proc(g: ^GPU, jobs: ^[N]Job) -> (m: Made) {
		m.color, m.depth, m.resolved = g.color, g.depth, g.resolved
		m.buffers = {g.vertices.buffer, g.skin_vertices.buffer, g.morph_deltas.buffer, g.indices.buffer}
		m.textures, m.custom = len(g.textures), len(g.custom)
		for &job, i in jobs {
			m.job_buffers[i] = {job.dynamic_vertices.buffer, job.dynamic_indices.buffer, job.custom_skinned.buffer}
			for si in 0 ..< o3d.MAX_SHADOWS {
				m.shadows[i][si] = {job.shadow_maps[si], job.shadow_depths[si]}
			}
		}
		return
	}
	before := made(g, &jobs)
	cmd := sdl.AcquireGPUCommandBuffer(g.device)
	if cmd == nil {
		return "jobs: no command buffer"
	}
	for i := N - 1; i >= 0; i -= 1 {
		if e := record(g, &jobs[i], outs[i], cmd); e != nil {
			_ = sdl.CancelGPUCommandBuffer(cmd)
			return fmt.tprintf("jobs: %s: record: %v", cases[i].name, e)
		}
	}
	fence := sdl.SubmitGPUCommandBufferAndAcquireFence(cmd)
	if fence == nil {
		return "jobs: submit failed"
	}
	_ = sdl.WaitForGPUFences(g.device, true, &fence, 1)
	sdl.ReleaseGPUFence(g.device, fence)
	if made(g, &jobs) != before {
		return "jobs: recording made or replaced a GPU resource"
	}
	for c, i in cases {
		got, _ := read(g, outs[i], u32(c.width), u32(c.height))
		defer delete(got)
		if n := parity.bytes_differ(got, wants[i]); n != 0 {
			return fmt.tprintf("jobs: %s: %d bytes differ from render's frame", c.name, n)
		}
	}

	if e := record(g, &jobs[0], outs[0], nil); e != .Not_Prepared {
		return fmt.tprintf("jobs: recorded twice for one prepare (%v)", e)
	}
	other: Parity_Assets
	defer parity_assets_destroy(&other)
	test_scene(&other.scene, &other.geos)
	if e := prepare(g, &jobs[0], &scenes[0], &a.geos, &a.shaders, u32(cases[0].width), u32(cases[0].height), &a.textures); e != nil {
		return fmt.tprintf("jobs: prepare again: %v", e)
	}
	if e := prepare(g, &jobs[1], &other.scene, &other.geos, nil, 160, 120); e != nil {
		return fmt.tprintf("jobs: prepare on other tables: %v", e)
	}
	if e := record(g, &jobs[0], outs[0], nil); e != .Not_Prepared {
		return fmt.tprintf("jobs: recorded after another prepare started the mirrors over (%v)", e)
	}
	return ""
}

// The frame's depth (Scene.depth) on both renderers, over cases with
// ShaderMaterials, an alpha-masked cutout, skins, morphs, exact shapes and
// alpha maps: the GPU's map against the software renderer's, texel by
// texel. Pixel centres on triangle edges may fall on either side of the
// edge on different rasterizers: at most 1 in 2000 texels may differ (on
// Vulkan 0 to 2 of some 30000 do; elsewhere within 3e-6).
depth_check :: proc(g: ^GPU) -> (err: string) {
	NAMES :: [?]string{"shadow", "skinned", "morph", "curves", "alpha_map"}
	for name in NAMES {
		c, _ := parity.find_case(name)
		a := Parity_Assets{shaders = {formats = shader_formats(g)}}
		defer parity_assets_destroy(&a)
		if e := c.build(&a); e != "" {
			return fmt.tprintf("depth: %s: %s", name, e)
		}
		a.scene.depth = true
		w, h := u32(c.width), u32(c.height)
		out := target(g, w, h)
		defer sdl.ReleaseGPUTexture(g.device, out)
		if e := render(g, &a.scene, &a.geos, &a.shaders, out, w, h, textures = &a.textures); e != nil {
			return fmt.tprintf("depth: %s: render: %v", name, e)
		}
		gpu_depth, rerr := read_depth(g, depth(g), w, h)
		defer delete(gpu_depth)
		if rerr != nil || len(gpu_depth) != int(w * h) {
			return fmt.tprintf("depth: %s: no GPU depth", name)
		}
		sw: o3d.Software
		defer o3d.software_destroy(&sw)
		o3d.software_render(&sw, &a.scene, &a.geos, &a.shaders, int(w), int(h), nil, &a.textures)
		cpu_depth := o3d.software_depth(&sw)
		if cerr := parity.check_depth_buffers(name, cpu_depth, gpu_depth); cerr != "" {
			return cerr
		}
	}
	return ""
}

