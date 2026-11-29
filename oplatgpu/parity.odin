package o3d_oplatgpu

import "core:fmt"
import "core:mem"
import "core:slice"

import "deps:oplat/gpu"

import o3d ".."
import parity "../parity"

PARITY_MIN_PSNR :: parity.PARITY_MIN_PSNR
Parity_Assets :: parity.Parity_Assets
Parity_Case :: parity.Parity_Case
parity_assets_destroy :: parity.parity_assets_destroy
test_scene :: parity.test_scene

// Draws a built-in case on both renderers: PSNR between their frames and
// premultiplied RGBA8 pixels (caller deletes). Returns `skipped = true` without
// drawing if the case builds any ShaderMaterial. When `gpu_light` / `cpu_light`
// are non-nil, reads back the resolved pre-output linear light as `[4]f32`.
parity_check :: proc(g: ^GPU, c: Parity_Case, gpu_light: ^[][4]f32 = nil, cpu_light: ^[][4]f32 = nil) -> (psnr: f64, gpu_px, cpu_px: []u8, skipped: bool, err: string) {
	a := Parity_Assets{shaders = {formats = shader_formats(g)}}
	defer parity_assets_destroy(&a)
	if e := c.build(&a); e != "" {
		return 0, nil, nil, false, fmt.tprintf("%s: %s", c.name, e)
	}
	if parity.has_custom_shader(&a) {
		return 0, nil, nil, true, ""
	}
	w, h := u32(c.width), u32(c.height)
	out := target(g, w, h)
	defer if out != 0 do gpu.texture_destroy(g.device, out)
	if e := render(g, &a.scene, &a.geos, &a.shaders, out, w, h, textures = &a.textures); e != nil {
		return 0, nil, nil, false, fmt.tprintf("%s: GPU render: %v", c.name, e)
	}
	if gpu_light != nil {
		l, lerr := read_light(g, w, h)
		if lerr != nil {
			return 0, nil, nil, false, fmt.tprintf("%s: read_light: %v", c.name, lerr)
		}
		gpu_light^ = l
	}
	rerr: o3d.Error
	gpu_px, rerr = read(g, out, w, h)
	if rerr != nil {
		return 0, nil, nil, false, fmt.tprintf("%s: read: %v", c.name, rerr)
	}
	sw: o3d.Software
	defer o3d.software_destroy(&sw)
	cpu_px = parity.clone_pixels(o3d.software_render(&sw, &a.scene, &a.geos, &a.shaders, c.width, c.height, nil, &a.textures))
	if cpu_light != nil {
		cpu_light^ = slice.clone(sw.frame[:c.width * c.height])
	}
	psnr = parity.psnr(cpu_px, gpu_px)
	return
}

// The frame's depth as distance (`record_depth_into`, recorded after the render
// in its recorder) against `o3d.software_depth_image`.
depth_image_check :: proc(g: ^GPU) -> (err: string) {
	NAMES :: [?]string{"shadow_only", "alpha_map", "curves", "labels"}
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
		defer if out != 0 do gpu.texture_destroy(g.device, out)
		img := depth_image_target(g, w, h)
		defer if img != 0 do gpu.texture_destroy(g.device, img)
		rec: gpu.Recorder
		if gpu.recorder_init(g.device, &rec) != .None {
			return "depth image: no recorder"
		}
		defer {
			gpu.recorder_destroy(&rec)
			recorders_resolve(g)
		}
		gpu.begin(&rec)
		if e := render(g, &a.scene, &a.geos, &a.shaders, out, w, h, &rec, &a.textures); e != nil {
			pt := gpu.submit(&rec)
			gpu.wait(g.device, pt)
			return fmt.tprintf("depth image: %s: render: %v", name, e)
		}
		if e := record_depth_into(g, &g.job, img, FAR, &rec); e != nil {
			pt := gpu.submit(&rec)
			gpu.wait(g.device, pt)
			return fmt.tprintf("depth image: %s: %v", name, e)
		}
		pt := gpu.submit(&rec)
		gpu.wait(g.device, pt)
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
	defer if img != 0 do gpu.texture_destroy(g.device, img)
	out := target(g, 16, 16)
	defer if out != 0 do gpu.texture_destroy(g.device, out)
	if render(g, &a.scene, &a.geos, &a.shaders, out, 16, 16) != nil {
		return "depth image: render without depth"
	}
	rec: gpu.Recorder
	if gpu.recorder_init(g.device, &rec) == .None {
		defer {
			gpu.recorder_destroy(&rec)
			recorders_resolve(g)
		}
		gpu.begin(&rec)
		err_depth := record_depth_into(g, &g.job, img, FAR, &rec)
		pt := gpu.submit(&rec)
		gpu.wait(g.device, pt)
		if err_depth != .Not_Prepared {
			return fmt.tprintf("depth image: without Scene.depth (%v)", err_depth)
		}
	}
	return ""
}

// External textures (`o3d.texture_add_external`): RGBA8_Unorm and RGBA16_Float
// host textures draw identically to uploaded images; unbound or stale-table
// bindings draw as no map (white).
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
		W, H :: parity.EXTERNAL_FRAME_W, parity.EXTERNAL_FRAME_H
		a.scene.draws.material[0].color_map = id
		out := target(g, W, H)
		defer if out != 0 do gpu.texture_destroy(g.device, out)
		if render(g, &a.scene, &a.geos, nil, out, W, H, textures = textures) != nil {
			return nil
		}
		res, _ := read(g, out, W, H)
		return res
	}
	plain := frame(g, &a, nil, 0)
	defer delete(plain)
	image := frame(g, &a, &images, image_id)
	defer delete(image)
	unbound := frame(g, &a, &externals, external_id)
	defer delete(unbound)

	upload_bytes := TW * TH * size_of([4]f16)
	slab, serr := gpu.slab_create(g.device, .Cpu_Write, upload_bytes)
	if serr != .None {
		return "external: no upload slab"
	}
	defer gpu.slab_destroy(g.device, slab)

	rec: gpu.Recorder
	if gpu.recorder_init(g.device, &rec) != .None {
		return "external: no recorder"
	}
	defer gpu.recorder_destroy(&rec)

	tex, terr := gpu.texture_create(g.device, {width = TW, height = TH, format = COLOR_FORMAT, usage = {.Sampled}})
	if terr != .None {
		return "external: no GPU texture"
	}
	defer gpu.texture_destroy(g.device, tex)

	cpu := gpu.slab_cpu(g.device, slab)
	mem.copy(raw_data(cpu), &px[0], len(px))
	gpu.begin(&rec)
	gpu.copy_buffer_to_texture(&rec, gpu.slab_gpu(g.device, slab), tex, {width = TW, height = TH})
	gpu.barrier(&rec, {.Copy}, {.Fragment})
	gpu.wait(g.device, gpu.submit(&rec))

	texture_set_external(g, &other, external_id, tex)
	stale := frame(g, &a, &externals, external_id)
	defer delete(stale)
	texture_set_external(g, &externals, external_id, tex)
	bound := frame(g, &a, &externals, external_id)
	defer delete(bound)

	halves := make([][4]f16, TW * TH)
	defer delete(halves)
	parity.make_external_halves(px[:], halves)
	half_tex, herr := gpu.texture_create(g.device, {width = TW, height = TH, format = LIGHT_FORMAT, usage = {.Sampled}})
	if herr != .None {
		return "external: no RGBA16F GPU texture"
	}
	defer gpu.texture_destroy(g.device, half_tex)

	half_bytes := slice.to_bytes(halves)
	mem.copy(raw_data(cpu), raw_data(half_bytes), len(half_bytes))
	gpu.begin(&rec)
	gpu.copy_buffer_to_texture(&rec, gpu.slab_gpu(g.device, slab), half_tex, {width = TW, height = TH})
	gpu.barrier(&rec, {.Copy}, {.Fragment})
	gpu.wait(g.device, gpu.submit(&rec))

	texture_set_external(g, &externals, external_id, half_tex)
	bound_halves := frame(g, &a, &externals, external_id)
	defer delete(bound_halves)
	texture_set_external(g, &externals, external_id, 0)
	return parity.check_external_frames(plain, image, bound, bound_halves, unbound, stale)
}

// Multi-job `prepare` / `record`: prepares 4 jobs on shared tables, records
// them in reverse into one Recorder with no caller barriers, verifies record()
// allocates zero GPU resources, and verifies `.Not_Prepared` guards.
jobs_check :: proc(g: ^GPU) -> (err: string) {
	NAMES :: [?]string{"shadow_only", "manim", "physical", "textures"}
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

	outs: [N]gpu.Texture
	wants: [N][]u8
	defer for i in 0 ..< N {
		if outs[i] != 0 {
			gpu.texture_destroy(g.device, outs[i])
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
		color, resolved, depth_tex, output: gpu.Texture,
		slabs:                              [Pool]gpu.Slab,
		textures:                           int,
		job_slabs:                          [N]gpu.Slab,
		shadows:                            [N][o3d.MAX_SHADOWS][2]gpu.Texture,
	}
	made :: proc(g: ^GPU, jobs: ^[N]Job) -> (m: Made) {
		m.color, m.resolved, m.depth_tex, m.output = g.color, g.resolved, g.depth_tex, g.output
		for p in Pool {
			m.slabs[p] = g.pools[p].slab
		}
		m.textures = len(g.textures)
		for &job, i in jobs {
			m.job_slabs[i] = job.slabs[job.active_slab].slab
			for si in 0 ..< o3d.MAX_SHADOWS {
				m.shadows[i][si] = {job.shadow_maps[si], job.shadow_depths[si]}
			}
		}
		return
	}
	before := made(g, &jobs)
	rec: gpu.Recorder
	if gpu.recorder_init(g.device, &rec) != .None {
		return "jobs: no recorder"
	}
	defer {
		gpu.recorder_destroy(&rec)
		recorders_resolve(g)
	}
	gpu.begin(&rec)
	for i := N - 1; i >= 0; i -= 1 {
		if e := record(g, &jobs[i], outs[i], &rec); e != nil {
			pt := gpu.submit(&rec)
			gpu.wait(g.device, pt)
			return fmt.tprintf("jobs: %s: record: %v", cases[i].name, e)
		}
	}
	pt := gpu.submit(&rec)
	gpu.wait(g.device, pt)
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

	if e := record(g, &jobs[0], outs[0], &rec); e != .Not_Prepared {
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
	if e := record(g, &jobs[0], outs[0], &rec); e != .Not_Prepared {
		return fmt.tprintf("jobs: recorded after another prepare started the mirrors over (%v)", e)
	}
	return ""
}

// The frame's depth (`Scene.depth`) compared texel-by-texel against software.
depth_check :: proc(g: ^GPU) -> (err: string) {
	NAMES :: [?]string{"shadow_only", "skinned", "morph", "curves", "alpha_map"}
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
		defer if out != 0 do gpu.texture_destroy(g.device, out)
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
