package o3d_oplatgpu

import "base:intrinsics"
import "core:math"
import "core:mem"
import "core:slice"
import "core:sync"
import "core:testing"

import "deps:oplat/gpu"

import o3d ".."
import parity "../parity"

@(private = "file")
test_device_mutex: sync.Mutex

@(private = "file")
flush :: proc(g: ^GPU) {
	if g.device != nil {
		recorders_resolve(g)
		if cur := gpu.submitted(g.device); cur != 0 {
			gpu.wait(g.device, cur)
		}
		sweep_retired(g)
	}
}

@(private = "file")
open_device :: proc(t: ^testing.T, dev: ^gpu.Device, max_textures: int = 0) -> bool {
	sync.mutex_lock(&test_device_mutex)
	if gpu.device_init(dev, {debug = true, max_textures = max_textures}) == .None {
		return true
	}
	sync.mutex_unlock(&test_device_mutex)
	testing.fail_now(t, "no GPU device")
}

@(private = "file")
close_device :: proc(dev: ^gpu.Device) {
	gpu.device_destroy(dev)
	sync.mutex_unlock(&test_device_mutex)
}

// Opens a validated GPU device for unit testing, failing the test without one.
@(private = "file")
test_gpu :: proc(t: ^testing.T, g: ^GPU) -> bool {
	sync.mutex_lock(&test_device_mutex)
	if init(g, nil, debug = true) == nil {
		return true
	}
	sync.mutex_unlock(&test_device_mutex)
	testing.fail_now(t, "no GPU device")
}

@(private = "file")
end_gpu :: proc(t: ^testing.T, g: ^GPU) {
	if g.device != nil {
		testing.expect_value(t, g.device.validation_errors, 0)
	}
	destroy(g)
	sync.mutex_unlock(&test_device_mutex)
}

@(private = "file")
read_rgba16f :: proc(g: ^GPU, tex: gpu.Texture, width, height: u32, allocator := context.allocator) -> (values: []f16, err: o3d.Error) {
	recorders_resolve(g)
	if tex == 0 {
		return nil, .Not_Prepared
	}
	bytes := download(g, tex, width, height, size_of([4]f16), allocator) or_return
	return slice.reinterpret([]f16, bytes), nil
}

@(private = "file")
expect_parity :: proc(t: ^testing.T, name: string) {
	c, ok := parity.find_case(name)
	if !ok {
		testing.fail_now(t, "no such parity case")
	}
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)
	psnr, gpu_px, cpu_px, err := parity_check(&g, c)
	defer delete(gpu_px)
	defer delete(cpu_px)
	testing.expectf(t, err == "", "%s", err)
	testing.expectf(t, err != "" || psnr > PARITY_MIN_PSNR, "%s: PSNR %.1f dB", name, psnr)
}

// Exercises scenes whose custom materials are extra objects unrelated to the
// built-in mirror reflection, depth-of-field, or motion+bloom post pipeline under test.
@(private = "file")
expect_builtin_subset :: proc(t: ^testing.T, name: string) {
	c, ok := parity.find_case(name)
	if !ok {
		testing.fail_now(t, "no such parity case")
	}
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)
	a := Parity_Assets{shaders = {formats = shader_formats(&g)}}
	defer parity_assets_destroy(&a)
	if berr := c.build(&a); berr != "" {
		testing.fail_now(t, berr)
	}
	for i := len(a.scene.draws) - 1; i >= 0; i -= 1 {
		if a.scene.draws.material[i].shader != 0 {
			ordered_remove(&a.scene.draws, i)
		}
	}
	w, h := u32(c.width), u32(c.height)
	out := target(&g, w, h)
	defer if out != 0 do gpu.texture_destroy(g.device, out)
	err := render(&g, &a.scene, &a.geos, &a.shaders, out, w, h, textures = &a.textures)
	testing.expectf(t, err == nil, "%s: render: %v", name, err)
	gpu_px, rerr := read(&g, out, w, h)
	defer delete(gpu_px)
	testing.expectf(t, rerr == nil, "%s: read: %v", name, rerr)
	sw: o3d.Software
	defer o3d.software_destroy(&sw)
	cpu_px := parity.clone_pixels(o3d.software_render(&sw, &a.scene, &a.geos, &a.shaders, c.width, c.height, &a.textures))
	defer delete(cpu_px)
	psnr := parity.psnr(cpu_px, gpu_px)
	testing.expectf(t, psnr > PARITY_MIN_PSNR, "%s (builtin subset): PSNR %.1f dB", name, psnr)
}

@(test)
test_reflector_builtin_matches_software :: proc(t: ^testing.T) {expect_builtin_subset(t, "reflector")}

@(test)
test_depth_of_field_builtin_matches_software :: proc(t: ^testing.T) {expect_builtin_subset(t, "depth_of_field")}

@(test)
test_lens_view_builtin_matches_software :: proc(t: ^testing.T) {expect_builtin_subset(t, "lens_view")}

@(test)
test_motion_builtin_matches_software :: proc(t: ^testing.T) {expect_builtin_subset(t, "motion")}

@(test)
test_motion_focus_builtin_matches_software :: proc(t: ^testing.T) {expect_builtin_subset(t, "motion_focus")}

@(test)
test_bloom_motion_focus_builtin_matches_software :: proc(t: ^testing.T) {expect_builtin_subset(t, "bloom_motion_focus")}

@(test)
test_shadow_builtin_matches_software :: proc(t: ^testing.T) {expect_builtin_subset(t, "shadow")}

@(test)
test_gpu_matches_software :: proc(t: ^testing.T) {expect_parity(t, "standard")}

@(test)
test_two_sided_matches_software :: proc(t: ^testing.T) {expect_parity(t, "two_sided")}

@(test)
test_alpha_map_matches_software :: proc(t: ^testing.T) {expect_parity(t, "alpha_map")}

@(test)
test_shadow_only_matches_software :: proc(t: ^testing.T) {expect_parity(t, "shadow_only")}

@(test)
test_bloom_matches_software :: proc(t: ^testing.T) {expect_parity(t, "bloom")}

@(test)
test_bloom_clear_matches_software :: proc(t: ^testing.T) {expect_parity(t, "bloom_clear")}

@(test)
test_textures_match_software :: proc(t: ^testing.T) {expect_parity(t, "textures")}

@(test)
test_environment_matches_software :: proc(t: ^testing.T) {expect_parity(t, "environment")}

@(test)
test_hdr_environment_matches_software :: proc(t: ^testing.T) {expect_parity(t, "hdr_environment")}

@(test)
test_gltf_matches_software :: proc(t: ^testing.T) {expect_parity(t, "gltf")}

@(test)
test_skinned_matches_software :: proc(t: ^testing.T) {expect_parity(t, "skinned")}

@(test)
test_morph_matches_software :: proc(t: ^testing.T) {expect_parity(t, "morph")}

@(test)
test_manim_matches_software :: proc(t: ^testing.T) {expect_parity(t, "manim")}

@(test)
test_extrude_matches_software :: proc(t: ^testing.T) {expect_parity(t, "extrude")}

@(test)
test_curves_match_software :: proc(t: ^testing.T) {expect_parity(t, "curves")}

@(test)
test_curve_shadow_matches_software :: proc(t: ^testing.T) {expect_parity(t, "curve_shadow")}

@(test)
test_text_matches_software :: proc(t: ^testing.T) {expect_parity(t, "text")}

@(test)
test_labels_match_software :: proc(t: ^testing.T) {expect_parity(t, "labels")}

@(test)
test_particles_match_software :: proc(t: ^testing.T) {expect_parity(t, "particles")}

@(test)
test_smear_match_software :: proc(t: ^testing.T) {expect_parity(t, "smear")}

@(test)
test_flare_match_software :: proc(t: ^testing.T) {expect_parity(t, "flare")}

@(test)
test_vertex_colors_match_software :: proc(t: ^testing.T) {expect_parity(t, "vertex_colors")}

@(test)
test_far_layers_match_software :: proc(t: ^testing.T) {expect_parity(t, "far_layers")}

@(test)
test_triplanar_match_software :: proc(t: ^testing.T) {expect_parity(t, "triplanar")}

@(test)
test_physical_match_software :: proc(t: ^testing.T) {expect_parity(t, "physical")}

@(test)
test_transmission_match_software :: proc(t: ^testing.T) {expect_parity(t, "transmission")}

@(test)
test_layer_maps_match_software :: proc(t: ^testing.T) {expect_parity(t, "layer_maps")}

@(test)
test_transmission_mips_match_software :: proc(t: ^testing.T) {expect_parity(t, "transmission_mips")}

@(test)
test_background_color_match_software :: proc(t: ^testing.T) {expect_builtin_subset(t, "background_color")}

@(test)
test_sky_match_software :: proc(t: ^testing.T) {expect_parity(t, "sky")}

@(test)
test_motion_skinned_match_software :: proc(t: ^testing.T) {expect_parity(t, "motion_skinned")}

@(test)
test_depth :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)
	err := depth_check(&g)
	testing.expectf(t, err == "", "%s", err)
}

@(test)
test_depth_image :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)
	err := depth_image_check(&g)
	testing.expectf(t, err == "", "%s", err)
}

@(test)
test_external_texture :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)
	err := external_check(&g)
	testing.expectf(t, err == "", "%s", err)
}

@(test)
test_jobs_prepared_then_recorded :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)
	err := jobs_check(&g)
	testing.expectf(t, err == "", "%s", err)
}

// Reuses a single GPU across every built-in parity case in sequence.
@(test)
test_gpu_reused_across_tables :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)
	for c in parity.PARITY_CASES {
		psnr, gpu_px, cpu_px, err := parity_check(&g, c)
		delete(gpu_px)
		delete(cpu_px)
		testing.expectf(t, err == "" && psnr > PARITY_MIN_PSNR, "%s after the others: %s PSNR %.1f dB", c.name, err, psnr)
	}
}

// Reuses grow-only MSAA/depth targets when shrinking frame sizes.
@(test)
test_targets_grow_only :: proc(t: ^testing.T) {
	dev: gpu.Device
	if !open_device(t, &dev) {
		return
	}
	defer close_device(&dev)

	fresh, reused: GPU
	testing.expect_value(t, init(&fresh, &dev), o3d.Error.None)
	defer destroy(&fresh)
	testing.expect_value(t, init(&reused, &dev), o3d.Error.None)
	defer destroy(&reused)
	defer testing.expect_value(t, dev.validation_errors, 0)
	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)
	frame :: proc(g: ^GPU, a: ^Parity_Assets, w, h: u32) -> []u8 {
		out := target(g, w, h)
		defer if out != 0 do gpu.texture_destroy(g.device, out)
		render(g, &a.scene, &a.geos, nil, out, w, h)
		px, _ := read(g, out, w, h)
		return px
	}
	want := frame(&fresh, &a, 160, 120)
	defer delete(want)
	delete(frame(&reused, &a, 320, 240))
	targets := reused.color
	got := frame(&reused, &a, 160, 120)
	defer delete(got)
	delete(frame(&reused, &a, 200, 100))
	testing.expect(t, reused.color == targets && reused.capacity == {320, 240}, "smaller frames reuse the targets")
	differ := 0
	for i in 0 ..< len(want) {
		differ += 1 if got[i] != want[i] else 0
	}
	testing.expectf(t, differ == 0, "%d bytes differ from a fresh GPU's frame", differ)
}

// Two renders and two depth_image passes recorded into one recorder before
// submit must keep independent per-frame data intact.
@(test)
test_two_renders_one_recorder :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	geos: o3d.Geometries
	defer o3d.geometries_destroy(&geos)
	scene_a, scene_b: o3d.Scene
	defer o3d.scene_destroy(&scene_a)
	defer o3d.scene_destroy(&scene_b)

	scene_a.camera = {position = {0, 0, 3}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 20}
	scene_a.background_color = {0.05, 0.05, 0.2, 1}
	scene_a.depth = true
	append(&scene_a.lights, o3d.Light{kind = .Directional, color = {1, 1, 1}, intensity = 2.0, position = {1, 2, 3}})
	append(&scene_a.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.4})
	ma := o3d.MATERIAL_DEFAULT
	ma.color = {0.9, 0.1, 0.1}
	append(&scene_a.draws, o3d.Draw{o3d.box(&geos, 1, 1, 1), o3d.compose({-0.2, 0, 0}, {0.3, 0.4, 0}), ma})

	scene_b.camera = {position = {0, 0, 3.5}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 20}
	scene_b.background_color = {0.2, 0.05, 0.05, 1}
	scene_b.depth = true
	append(&scene_b.lights, o3d.Light{kind = .Directional, color = {1, 1, 1}, intensity = 2.0, position = {-1, 2, 3}})
	append(&scene_b.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.4})
	mb := o3d.MATERIAL_DEFAULT
	mb.color = {0.1, 0.9, 0.2}
	append(&scene_b.draws, o3d.Draw{o3d.sphere(&geos, 0.65, 24, 16), o3d.compose({0.2, 0, 0}), mb})

	W, H :: 160, 120
	out_a := target(&g, W, H)
	out_b := target(&g, W, H)
	img_a := depth_image_target(&g, W, H)
	img_b := depth_image_target(&g, W, H)
	defer {
		flush(&g)
		for tx in ([]gpu.Texture{out_a, out_b, img_a, img_b}) {
			if tx != 0 do gpu.texture_destroy(g.device, tx)
		}
	}

	testing.expect(t, render(&g, &scene_a, &geos, nil, out_a, W, H) == nil)
	ref_a, _ := read(&g, out_a, W, H)
	defer delete(ref_a)
	testing.expect(t, render(&g, &scene_b, &geos, nil, out_b, W, H) == nil)
	ref_b, _ := read(&g, out_b, W, H)
	defer delete(ref_b)

	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)

	gpu.begin(&rec)
	testing.expect(t, render(&g, &scene_a, &geos, nil, out_a, W, H, &rec) == nil)
	testing.expect(t, record_depth_into(&g, &g.job, img_a, 500, &rec) == nil)
	testing.expect(t, render(&g, &scene_b, &geos, nil, out_b, W, H, &rec) == nil)
	testing.expect(t, record_depth_into(&g, &g.job, img_b, 1000, &rec) == nil)
	pt := gpu.submit(&rec)
	gpu.wait(g.device, pt)

	got_a, _ := read(&g, out_a, W, H)
	defer delete(got_a)
	got_b, _ := read(&g, out_b, W, H)
	defer delete(got_b)
	testing.expectf(t, parity.bytes_differ(got_a, ref_a) == 0, "render A in shared recorder differed by %d bytes", parity.bytes_differ(got_a, ref_a))
	testing.expectf(t, parity.bytes_differ(got_b, ref_b) == 0, "render B in shared recorder differed by %d bytes", parity.bytes_differ(got_b, ref_b))

	di_a, _ := read_depth_image(&g, img_a, W, H)
	defer delete(di_a)
	di_b, _ := read_depth_image(&g, img_b, W, H)
	defer delete(di_b)
	testing.expect(t, abs(f32(di_a[0]) - 500) <= 1 && di_a[3] == 0, "first depth_image lost its far=500")
	testing.expect(t, abs(f32(di_b[0]) - 1000) <= 1 && di_b[3] == 0, "second depth_image lost its far=1000")
}

// Frames in flight submitted on two recorders without waiting between frame k
// and frame k+1 must not overwrite the in-flight frame's slab.
@(test)
test_frames_in_flight :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a := Parity_Assets{shaders = {formats = shader_formats(&g)}}
	defer parity_assets_destroy(&a)
	c0, _ := parity.find_case("transmission_mips")
	c1, _ := parity.find_case("curves")
	testing.expect(t, c0.build(&a) == "")
	scene0 := a.scene
	a.scene = {}
	defer o3d.scene_destroy(&scene0)
	testing.expect(t, c1.build(&a) == "")
	scene1 := a.scene
	a.scene = {}
	defer o3d.scene_destroy(&scene1)

	scenes := [2]^o3d.Scene{&scene0, &scene1}
	W, H :: u32(640), u32(480)
	refs: [2][]u8
	outs: [2]gpu.Texture
	for k in 0 ..< 2 {
		outs[k] = target(&g, W, H)
		testing.expect(t, render(&g, scenes[k], &a.geos, &a.shaders, outs[k], W, H, textures = &a.textures) == nil)
		refs[k], _ = read(&g, outs[k], W, H)
	}
	defer delete(refs[0])
	defer delete(refs[1])
	defer {
		flush(&g)
		for tx in outs {
			if tx != 0 do gpu.texture_destroy(g.device, tx)
		}
	}

	recs: [2]gpu.Recorder
	for k in 0 ..< 2 {
		testing.expect_value(t, gpu.recorder_init(g.device, &recs[k]), gpu.Error.None)
	}
	defer for &r in recs {
		gpu.recorder_destroy(&r)
	}

	// Prepare/record frame 0 into recs[0] and keep it open while preparing/recording frame 1 into recs[1].
	// Both slabs must remain distinct and independent before either is submitted.
	pts: [2]gpu.Timeline
	gpu.begin(&recs[0])
	testing.expect(t, render(&g, scenes[0], &a.geos, &a.shaders, outs[0], W, H, &recs[0], &a.textures) == nil)
	slab0 := g.job.slabs[g.job.active_slab].slab
	gpu.begin(&recs[1])
	testing.expect(t, render(&g, scenes[1], &a.geos, &a.shaders, outs[1], W, H, &recs[1], &a.textures) == nil)
	slab1 := g.job.slabs[g.job.active_slab].slab
	testing.expect(t, slab0 != slab1, "second frame reused first open recorder's slab")
	pts[0] = gpu.submit(&recs[0])
	pts[1] = gpu.submit(&recs[1])

	for iter in 0 ..< 4 {
		slot := iter & 1
		gpu.wait(g.device, pts[slot])
		gpu.begin(&recs[slot])
		testing.expect(t, render(&g, scenes[slot], &a.geos, &a.shaders, outs[slot], W, H, &recs[slot], &a.textures) == nil)
		pts[slot] = gpu.submit(&recs[slot])
	}
	gpu.wait(g.device, pts[0])
	gpu.wait(g.device, pts[1])

	for k in 0 ..< 2 {
		got, _ := read(&g, outs[k], W, H)
		defer delete(got)
		testing.expectf(t, parity.bytes_differ(got, refs[k]) == 0, "in-flight frame %d differed by %d bytes", k, parity.bytes_differ(got, refs[k]))
	}
}

// Growing shared geometry slabs and render targets between prepares must keep
// earlier prepared and already-recorded jobs valid.
@(test)
test_jobs_grow_between_prepares :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	geos: o3d.Geometries
	defer o3d.geometries_destroy(&geos)
	sa, sb: o3d.Scene
	defer o3d.scene_destroy(&sa)
	defer o3d.scene_destroy(&sb)

	sa.camera = {position = {0, 0, 3}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 20}
	append(&sa.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 1})
	ma := o3d.MATERIAL_DEFAULT
	ma.color = {0.9, 0.2, 0.2}
	append(&sa.draws, o3d.Draw{o3d.box(&geos, 1, 1, 1), o3d.compose({}), ma})

	WA, HA :: u32(160), u32(120)
	WB, HB :: u32(320), u32(240)
	out_a := target(&g, WA, HA)
	out_b := target(&g, WB, HB)
	defer {
		flush(&g)
		if out_a != 0 do gpu.texture_destroy(g.device, out_a)
		if out_b != 0 do gpu.texture_destroy(g.device, out_b)
	}

	testing.expect(t, render(&g, &sa, &geos, nil, out_a, WA, HA) == nil)
	ref_a, _ := read(&g, out_a, WA, HA)
	defer delete(ref_a)

	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)

	ja, jb: Job
	defer job_destroy(&g, &ja)
	defer job_destroy(&g, &jb)

	// Case 1: prepare A, grow shared slabs and targets in prepare B, then record A -> still succeeds.
	testing.expect(t, prepare(&g, &ja, &sa, &geos, nil, WA, HA) == nil)
	for i in 0 ..< 16 {
		_ = o3d.sphere(&geos, 0.4 + f32(i) * 0.01, 32, 16)
	}
	sb.camera = {position = {0, 0, 3}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 20}
	append(&sb.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 1})
	mb := o3d.MATERIAL_DEFAULT
	mb.color = {0.2, 0.8, 0.3}
	append(&sb.draws, o3d.Draw{o3d.sphere(&geos, 0.7, 32, 16), o3d.compose({}), mb})
	testing.expect(t, prepare(&g, &jb, &sb, &geos, nil, WB, HB) == nil)
	gpu.begin(&rec)
	testing.expect_value(t, record(&g, &ja, out_a, &rec), o3d.Error.None)
	gpu.wait(g.device, gpu.submit(&rec))
	got_grown_a, _ := read(&g, out_a, WA, HA)
	defer delete(got_grown_a)
	testing.expectf(t, parity.bytes_differ(got_grown_a, ref_a) == 0, "prepared A after shared growth differed (%d bytes)", parity.bytes_differ(got_grown_a, ref_a))

	// Case 2: prepare A at WA x HA, record A into unsubmitted rec, THEN grow shared
	// slabs AND render targets (to WB*2 x HB*2) in prepare B, record B into rec, submit.
	out_b2 := target(&g, WB * 2, HB * 2)
	defer {
		flush(&g)
		if out_b2 != 0 do gpu.texture_destroy(g.device, out_b2)
	}
	testing.expect(t, prepare(&g, &ja, &sa, &geos, nil, WA, HA) == nil)
	gpu.begin(&rec)
	testing.expect(t, record(&g, &ja, out_a, &rec) == nil)
	for _ in 0 ..< 1000 {
		_ = o3d.sphere(&geos, 0.4, 32, 16)
	}
	testing.expect(t, prepare(&g, &jb, &sb, &geos, nil, WB * 2, HB * 2) == nil)
	testing.expect(t, record(&g, &jb, out_b2, &rec) == nil)
	pt := gpu.submit(&rec)
	gpu.wait(g.device, pt)

	got_a, _ := read(&g, out_a, WA, HA)
	defer delete(got_a)
	got_b2, _ := read(&g, out_b2, WB * 2, HB * 2)
	defer delete(got_b2)

	testing.expect(t, render(&g, &sb, &geos, nil, out_b2, WB * 2, HB * 2) == nil)
	ref_b2, _ := read(&g, out_b2, WB * 2, HB * 2)
	defer delete(ref_b2)
	testing.expectf(t, parity.bytes_differ(got_a, ref_a) == 0, "unsubmitted A differed after slab/target growth (%d bytes)", parity.bytes_differ(got_a, ref_a))
	testing.expectf(t, parity.bytes_differ(got_b2, ref_b2) == 0, "grown B differed (%d bytes)", parity.bytes_differ(got_b2, ref_b2))
}

// Recording two jobs back-to-back into one recorder with no caller barrier
// must synchronize shared internal targets between frames.
@(test)
test_records_back_to_back_no_barrier :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a := Parity_Assets{shaders = {formats = shader_formats(&g)}}
	defer parity_assets_destroy(&a)
	c, _ := parity.find_case("curves")
	testing.expect(t, c.build(&a) == "")

	sb: o3d.Scene
	defer o3d.scene_destroy(&sb)
	sb.camera = {position = {0, 0, 3}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 20}
	sb.background_color = {0.15, 0.3, 0.1, 1}
	append(&sb.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 1})
	mb := o3d.MATERIAL_DEFAULT
	mb.color = {0.2, 0.3, 0.9}
	append(&sb.draws, o3d.Draw{o3d.box(&a.geos, 1, 1, 1), o3d.compose({}, {0.2, 0.5, 0}), mb})

	W, H :: u32(1024), u32(768)
	out_a := target(&g, W, H)
	out_b := target(&g, W, H)
	defer {
		flush(&g)
		if out_a != 0 do gpu.texture_destroy(g.device, out_a)
		if out_b != 0 do gpu.texture_destroy(g.device, out_b)
	}

	testing.expect(t, render(&g, &a.scene, &a.geos, &a.shaders, out_a, W, H, textures = &a.textures) == nil)
	ref_a, _ := read(&g, out_a, W, H)
	defer delete(ref_a)
	testing.expect(t, render(&g, &sb, &a.geos, nil, out_b, W, H, textures = &a.textures) == nil)
	ref_b, _ := read(&g, out_b, W, H)
	defer delete(ref_b)

	ja, jb: Job
	defer job_destroy(&g, &ja)
	defer job_destroy(&g, &jb)

	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)

	for _ in 0 ..< 4 {
		testing.expect(t, prepare(&g, &ja, &a.scene, &a.geos, &a.shaders, W, H, &a.textures) == nil)
		testing.expect(t, prepare(&g, &jb, &sb, &a.geos, nil, W, H, &a.textures) == nil)

		gpu.begin(&rec)
		testing.expect(t, record(&g, &ja, out_a, &rec) == nil)
		testing.expect(t, record(&g, &jb, out_b, &rec) == nil)
		pt := gpu.submit(&rec)
		gpu.wait(g.device, pt)

		got_a, _ := read(&g, out_a, W, H)
		defer delete(got_a)
		got_b, _ := read(&g, out_b, W, H)
		defer delete(got_b)
		testing.expectf(t, parity.bytes_differ(got_a, ref_a) == 0, "back-to-back A differed (%d bytes)", parity.bytes_differ(got_a, ref_a))
		testing.expectf(t, parity.bytes_differ(got_b, ref_b) == 0, "back-to-back B differed (%d bytes)", parity.bytes_differ(got_b, ref_b))
	}
}

// Changing `camera.max_blur` at fixed dimensions must rebuild motion tables.
@(test)
test_motion_tile_resize :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a := Parity_Assets{shaders = {formats = shader_formats(&g)}}
	defer parity_assets_destroy(&a)
	c, _ := parity.find_case("motion_skinned")
	testing.expect(t, c.build(&a) == "")
	w, h := u32(c.width), u32(c.height)
	out := target(&g, w, h)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}

	a.scene.camera.max_blur = 0.04
	testing.expect(t, render(&g, &a.scene, &a.geos, &a.shaders, out, w, h, textures = &a.textures) == nil)
	first_tile := g.job.motion_maps.size.z

	a.scene.camera.max_blur = 0.12
	testing.expect(t, render(&g, &a.scene, &a.geos, &a.shaders, out, w, h, textures = &a.textures) == nil)
	second_tile := g.job.motion_maps.size.z
	testing.expect(t, first_tile != second_tile, "changing max_blur rebuilds motion tables")

	got, _ := read(&g, out, w, h)
	defer delete(got)
	sw: o3d.Software
	defer o3d.software_destroy(&sw)
	want := o3d.software_render(&sw, &a.scene, &a.geos, &a.shaders, c.width, c.height, &a.textures)
	testing.expectf(t, parity.psnr(want, got) > PARITY_MIN_PSNR, "resized motion tile PSNR %.1f dB", parity.psnr(want, got))
}

// Binding an external texture after `prepare()` and before `record()` must take effect.
@(test)
test_external_bound_after_prepare :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	TW, TH :: parity.EXTERNAL_TEX_W, parity.EXTERNAL_TEX_H
	px: [TW * TH * 4]u8
	parity.make_external_pixels(&px)
	a: Parity_Assets
	defer parity_assets_destroy(&a)
	parity.build_external_scene(&a)

	images, externals: o3d.Textures
	defer o3d.textures_destroy(&images)
	defer o3d.textures_destroy(&externals)
	img_id := o3d.texture_add(&images, px[:], TW, TH)
	ext_id := o3d.texture_add_external(&externals, TW, TH)

	W, H :: parity.EXTERNAL_FRAME_W, parity.EXTERNAL_FRAME_H
	out := target(&g, W, H)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}

	a.scene.draws.material[0].color_map = img_id
	testing.expect(t, render(&g, &a.scene, &a.geos, nil, out, W, H, textures = &images) == nil)
	want, _ := read(&g, out, W, H)
	defer delete(want)

	tex, terr := gpu.texture_create(g.device, {width = TW, height = TH, format = COLOR_FORMAT, usage = {.Sampled}})
	testing.expect_value(t, terr, gpu.Error.None)
	defer gpu.texture_destroy(g.device, tex)
	slab, serr := gpu.slab_create(g.device, .Cpu_Write, len(px))
	testing.expect_value(t, serr, gpu.Error.None)
	defer gpu.slab_destroy(g.device, slab)
	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)

	cpu := gpu.slab_cpu(g.device, slab)
	mem.copy(raw_data(cpu), &px[0], len(px))
	gpu.begin(&rec)
	gpu.texture_init(&rec, tex)
	gpu.copy_buffer_to_texture(&rec, gpu.slab_gpu(g.device, slab), tex, {width = TW, height = TH})
	gpu.barrier(&rec, {.Copy}, {.Fragment})
	gpu.wait(g.device, gpu.submit(&rec))

	job: Job
	defer job_destroy(&g, &job)
	a.scene.draws.material[0].color_map = ext_id
	testing.expect(t, prepare(&g, &job, &a.scene, &a.geos, nil, W, H, &externals) == nil)
	texture_set_external(&g, &externals, ext_id, tex)

	gpu.begin(&rec)
	testing.expect(t, record(&g, &job, out, &rec) == nil)
	pt := gpu.submit(&rec)
	gpu.wait(g.device, pt)
	got, _ := read(&g, out, W, H)
	defer delete(got)
	testing.expectf(t, parity.bytes_differ(got, want) == 0, "external bound after prepare differed by %d bytes", parity.bytes_differ(got, want))
}

// An unbound external texture used as background must read white, matching software.
@(test)
test_external_unbound_bg_env :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)
	ext_id := o3d.texture_add_external(&a.textures, 16, 16)
	a.scene.background = ext_id
	a.scene.background_intensity = 1

	W, H :: u32(160), u32(120)
	out := target(&g, W, H)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}
	testing.expect(t, render(&g, &a.scene, &a.geos, nil, out, W, H, textures = &a.textures) == nil)
	got, _ := read(&g, out, W, H)
	defer delete(got)

	sw: o3d.Software
	defer o3d.software_destroy(&sw)
	want := o3d.software_render(&sw, &a.scene, &a.geos, nil, int(W), int(H), &a.textures)
	testing.expectf(t, parity.psnr(want, got) > PARITY_MIN_PSNR, "unbound external background PSNR %.1f dB", parity.psnr(want, got))
}

// `record` copies only `width x height` into `out`, leaving pixels outside untouched.
@(test)
test_output_preserves_outside_pixels :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)

	TW, TH :: u32(320), u32(240)
	W, H :: u32(160), u32(120)
	out := target(&g, TW, TH)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}

	nbytes := int(TW * TH * 4)
	slab, serr := gpu.slab_create(g.device, .Cpu_Write, nbytes)
	testing.expect_value(t, serr, gpu.Error.None)
	defer gpu.slab_destroy(g.device, slab)
	cpu := gpu.slab_cpu(g.device, slab)
	for i := 0; i < nbytes; i += 4 {
		cpu[i], cpu[i + 1], cpu[i + 2], cpu[i + 3] = 255, 0, 255, 255
	}

	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)
	gpu.begin(&rec)
	gpu.copy_buffer_to_texture(&rec, gpu.slab_gpu(g.device, slab), out, {width = TW, height = TH})
	gpu.barrier(&rec, {.Copy}, {.Color_Output, .Copy})
	gpu.wait(g.device, gpu.submit(&rec))

	testing.expect(t, render(&g, &a.scene, &a.geos, nil, out, W, H) == nil)
	full, _ := read(&g, out, TW, TH)
	defer delete(full)
	outside_idx := (int(H + 10) * int(TW) + int(W + 10)) * 4
	testing.expect(t, full[outside_idx] == 255 && full[outside_idx + 1] == 0 && full[outside_idx + 2] == 255 && full[outside_idx + 3] == 255, "pixels outside width x height in out were overwritten")
}

@(private = "file")
live_counts :: proc(d: ^gpu.Device) -> (slabs, textures: int) {
	for live in d.slab_slots.live {
		if live {
			slabs += 1
		}
	}
	for live in d.texture_slots.live {
		if live {
			textures += 1
		}
	}
	return
}

// Reproducing Metal's resource exhaustion on Vulkan: 100 consecutive renders
// replacing Geometries/Textures/targets on one GPU must reclaim retired slabs
// and textures rather than leaking until MAX_SLABS / Out_Of_Memory.
@(test)
test_no_leak_after_100_renders :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	out := target(&g, 200, 150)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}

	base_slabs, base_textures := 0, 0
	for i in 0 ..< 60 {
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)
		test_scene(&scene, &geos)
		_ = o3d.sphere(&geos, 0.5, 24, 16)
		err := render(&g, &scene, &geos, nil, out, 160, 120)
		testing.expectf(t, err == nil, "phase 1 render %d: %v", i, err)
		if err != nil {
			return
		}
		if i == 0 {
			base_slabs, base_textures = live_counts(g.device)
		}
	}

	for i in 0 ..< 20 {
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		textures: o3d.Textures
		defer o3d.textures_destroy(&textures)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)
		test_scene(&scene, &geos)
		px := [16]u8{255, 128, 64, 255, 64, 255, 128, 255, 128, 64, 255, 255, 255, 255, 255, 255}
		scene.draws.material[0].color_map = o3d.texture_add(&textures, px[:], 2, 2)
		w := u32(160 if i % 2 == 0 else 200)
		h := u32(120 if i % 2 == 0 else 150)
		err := render(&g, &scene, &geos, nil, out, w, h, textures = &textures)
		testing.expectf(t, err == nil, "phase 2 render %d: %v", i, err)
		if err != nil {
			return
		}
	}

	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)
	job: Job
	defer job_destroy(&g, &job)

	for i in 0 ..< 20 {
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)
		test_scene(&scene, &geos)
		_ = o3d.sphere(&geos, 0.6, 20, 12)
		w := u32(160 if i % 2 == 0 else 200)
		h := u32(120 if i % 2 == 0 else 150)
		perr := prepare(&g, &job, &scene, &geos, nil, w, h)
		testing.expectf(t, perr == nil, "phase 3 prepare %d: %v", i, perr)
		if perr != nil {
			return
		}
		gpu.begin(&rec)
		rerr := record(&g, &job, out, &rec)
		testing.expectf(t, rerr == nil, "phase 3 record %d: %v", i, rerr)
		pt := gpu.submit(&rec)
		gpu.wait(g.device, pt)
	}

	flush(&g)
	slabs, textures := live_counts(g.device)
	testing.expectf(t, slabs <= base_slabs + 2, "live slabs leaked: %d (baseline %d)", slabs, base_slabs)
	testing.expectf(t, textures <= base_textures + 2, "live textures leaked: %d (baseline %d)", textures, base_textures)
	testing.expectf(t, len(g.use.recs) == 0, "use.recs not drained: %d", len(g.use.recs))
	testing.expectf(t, len(g.retired) == 0, "retired not drained: %d", len(g.retired))
	for s in g.recorders {
		testing.expect(t, s.rec == nil, "recorder slot still open after flush")
	}
}

// Each upload has a staging slab of its own, retired when it is submitted
// and freed once its copies are done: none is kept between uploads, and
// two uploads back to back (the second begun once the first is done, as
// upload_begin waits) each stage their own bytes.
@(test)
test_upload_slab_per_upload :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	geos: o3d.Geometries
	defer o3d.geometries_destroy(&geos)
	scene: o3d.Scene
	defer o3d.scene_destroy(&scene)
	test_scene(&scene, &geos)

	dims := [2][2]int{{512, 512}, {1024, 1024}}
	tables: [2]o3d.Textures
	ids: [2]o3d.Texture_Id
	defer for &tbl in tables {
		o3d.textures_destroy(&tbl)
	}
	for d, step in dims {
		px := make([]u8, d.x * d.y * 4)
		for i := 0; i < len(px); i += 4 {
			px[i], px[i + 1], px[i + 2], px[i + 3] = u8(i), u8(step * 60), 128, 255
		}
		ids[step] = o3d.texture_add(&tables[step], px, d.x, d.y)
		delete(px)
	}

	job: Job
	defer job_destroy(&g, &job)
	scene.draws.material[0].color_map = ids[0]
	testing.expect_value(t, prepare(&g, &job, &scene, &geos, nil, 160, 120, &tables[0]), o3d.Error.None)
	pt0 := g.upload_rec.point
	testing.expect(t, pt0 != 0, "expected an upload point after the first texture upload")
	testing.expect(t, g.upload_slab == 0, "the first upload's staging slab is retired at its submit")

	scene.draws.material[0].color_map = ids[1]
	testing.expect_value(t, prepare(&g, &job, &scene, &geos, nil, 160, 120, &tables[1]), o3d.Error.None)
	testing.expect(t, g.upload_slab == 0, "the second upload's staging slab is retired at its submit")
	testing.expect(t, gpu.done(g.device, pt0), "the previous upload must be done before the recorder begins again")

	out := target(&g, 160, 120)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}
	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)
	gpu.begin(&rec)
	testing.expect_value(t, record(&g, &job, out, &rec), o3d.Error.None)
	pt := gpu.submit(&rec)
	gpu.wait(g.device, pt)
}

// `record_depth_into` passes its parameters inline in the push block: recorded
// many times into the job's own recorder before that is submitted, it makes no
// slab or texture, and doesn't wait (a wait on the unsubmitted recorder would
// never return).
@(test)
test_record_depth_into_no_alloc_or_wait :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)
	a.scene.depth = true

	W, H :: u32(16), u32(16)
	out := target(&g, W, H)
	img1 := depth_image_target(&g, W, H)
	img2 := depth_image_target(&g, W, H)
	defer {
		flush(&g)
		for tx in ([]gpu.Texture{out, img1, img2}) {
			if tx != 0 do gpu.texture_destroy(g.device, tx)
		}
	}
	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)

	gpu.begin(&rec)
	testing.expect_value(t, render(&g, &a.scene, &a.geos, nil, out, W, H, &rec), o3d.Error.None)
	slabs_before, texs_before := live_counts(g.device)
	for i in 0 ..< 50 {
		testing.expect_value(t, record_depth_into(&g, &g.job, img1, f32(100 + i), &rec), o3d.Error.None)
		testing.expect_value(t, record_depth_into(&g, &g.job, img2, f32(400 + i), &rec), o3d.Error.None)
	}
	slabs_after, texs_after := live_counts(g.device)
	testing.expect_value(t, slabs_after, slabs_before)
	testing.expect_value(t, texs_after, texs_before)
	gpu.wait(g.device, gpu.submit(&rec))

	di1, rerr1 := read_depth_image(&g, img1, W, H)
	defer delete(di1)
	testing.expect_value(t, rerr1, o3d.Error.None)
	di2, rerr2 := read_depth_image(&g, img2, W, H)
	defer delete(di2)
	testing.expect_value(t, rerr2, o3d.Error.None)
	testing.expectf(t, len(di1) == int(W * H * 4) && abs(f32(di1[0]) - 149) <= 1 && di1[3] == 0,
		"img1's last depth image far: got %v, a=%v", f32(di1[0]), f32(di1[3]))
	testing.expectf(t, len(di2) == int(W * H * 4) && abs(f32(di2[0]) - 449) <= 1 && di2[3] == 0,
		"img2's last depth image far: got %v, a=%v", f32(di2[0]), f32(di2[3]))
}

// `record_depth_into` followed by `prepare` at a new size before `submit`
// must keep the old `depth_map` alive until the external recorder completes.
@(test)
test_record_depth_into_then_resize_before_submit :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)
	a.scene.depth = true

	W1, H1 :: u32(64), u32(64)
	W2, H2 :: u32(128), u32(128)
	out := target(&g, W1, H1)
	img := depth_image_target(&g, W1, H1)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
		if img != 0 do gpu.texture_destroy(g.device, img)
	}

	testing.expect_value(t, render(&g, &a.scene, &a.geos, nil, out, W1, H1), o3d.Error.None)
	old_depth := g.job.depth_map
	testing.expect(t, old_depth != 0, "expected job.depth_map")

	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)

	FAR :: f32(500)
	gpu.begin(&rec)
	testing.expect_value(t, record_depth_into(&g, &g.job, img, FAR, &rec), o3d.Error.None)

	// Resizing the job before submitting `rec` must retire `old_depth`, not destroy it.
	testing.expect_value(t, prepare(&g, &g.job, &a.scene, &a.geos, nil, W2, H2), o3d.Error.None)
	slot := int(u32(old_depth) & 0xFFFF)
	gen := u16(u32(old_depth) >> 16)
	testing.expect(t, g.device.texture_slots.live[slot] && g.device.texture_slots.gen[slot] == gen,
		"old depth_map was destroyed while still referenced by unsubmitted recorder")

	pt := gpu.submit(&rec)
	gpu.wait(g.device, pt)

	got, rerr := read_depth_image(&g, img, W1, H1)
	defer delete(got)
	testing.expect_value(t, rerr, o3d.Error.None)
	sw: o3d.Software
	defer o3d.software_destroy(&sw)
	o3d.software_render(&sw, &a.scene, &a.geos, nil, int(W1), int(H1))
	want := make([]f16, W1 * H1 * 4, context.temp_allocator)
	o3d.software_depth_image(&sw, FAR, want)
	testing.expectf(t, parity.check_depth_image_buffers("resize_after_record_depth_into", W1, H1, want, got) == "",
		"%s", parity.check_depth_image_buffers("resize_after_record_depth_into", W1, H1, want, got))

	recorders_resolve(&g)
	sweep_retired(&g)
	testing.expect(t, !g.device.texture_slots.live[slot] || g.device.texture_slots.gen[slot] != gen,
		"old depth_map leaked after recorder completed")
}

// Two external recorders may be open concurrently, have shared pool slabs
// retired while both are open, and be submitted in either order without freeing or
// overwriting the other recorder's resources prematurely.
@(test)
test_two_external_recorders_either_order :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	geos: o3d.Geometries
	defer o3d.geometries_destroy(&geos)
	sa, sb: o3d.Scene
	defer o3d.scene_destroy(&sa)
	defer o3d.scene_destroy(&sb)

	sa.camera = {position = {0, 0, 3}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 20}
	sa.background_color = {0.05, 0.05, 0.2, 1}
	append(&sa.lights, o3d.Light{kind = .Directional, color = {1, 1, 1}, intensity = 2.0, position = {1, 2, 3}})
	append(&sa.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.4})
	ma := o3d.MATERIAL_DEFAULT
	ma.color = {0.9, 0.1, 0.1}
	append(&sa.draws, o3d.Draw{o3d.box(&geos, 1, 1, 1), o3d.compose({-0.2, 0, 0}, {0.3, 0.4, 0}), ma})

	sb.camera = {position = {0, 0, 3.5}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 20}
	sb.background_color = {0.2, 0.05, 0.05, 1}
	append(&sb.lights, o3d.Light{kind = .Directional, color = {1, 1, 1}, intensity = 2.0, position = {-1, 2, 3}})
	append(&sb.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.4})
	mb := o3d.MATERIAL_DEFAULT
	mb.color = {0.1, 0.9, 0.2}
	append(&sb.draws, o3d.Draw{o3d.sphere(&geos, 0.65, 24, 16), o3d.compose({0.2, 0, 0}), mb})

	W, H :: u32(160), u32(120)
	out_a := target(&g, W, H)
	out_b := target(&g, W, H)
	defer {
		flush(&g)
		if out_a != 0 do gpu.texture_destroy(g.device, out_a)
		if out_b != 0 do gpu.texture_destroy(g.device, out_b)
	}

	testing.expect_value(t, render(&g, &sa, &geos, nil, out_a, W, H), o3d.Error.None)
	ref_a, _ := read(&g, out_a, W, H)
	defer delete(ref_a)
	testing.expect_value(t, render(&g, &sb, &geos, nil, out_b, W, H), o3d.Error.None)
	ref_b, _ := read(&g, out_b, W, H)
	defer delete(ref_b)

	rec_a, rec_b: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec_a), gpu.Error.None)
	testing.expect_value(t, gpu.recorder_init(g.device, &rec_b), gpu.Error.None)
	defer gpu.recorder_destroy(&rec_a)
	defer gpu.recorder_destroy(&rec_b)

	ja, jb, jc: Job
	defer job_destroy(&g, &ja)
	defer job_destroy(&g, &jb)
	defer job_destroy(&g, &jc)

	for iter in 0 ..< 2 {
		submit_b_first := iter == 0
		testing.expect_value(t, prepare(&g, &ja, &sa, &geos, nil, W, H), o3d.Error.None)
		testing.expect_value(t, prepare(&g, &jb, &sb, &geos, nil, W, H), o3d.Error.None)

		gpu.begin(&rec_a)
		testing.expect_value(t, record(&g, &ja, out_a, &rec_a), o3d.Error.None)
		gpu.begin(&rec_b)
		testing.expect_value(t, record(&g, &jb, out_b, &rec_b), o3d.Error.None)

		// Retire the shared vertex pool slab while BOTH rec_a and rec_b are open.
		old_vslab := g.pools[.Vertices].slab
		old_vslot := int(u32(old_vslab) & 0xFFFF)
		old_vgen := u16(u32(old_vslab) >> 16)
		n := 0
		for g.pools[.Vertices].capacity / u32(size_of(o3d.Vertex)) >= u32(len(geos.vertices)) {
			n += 1
			_ = o3d.sphere(&geos, 0.2 + f32(n) * 0.01, 32, 16)
		}
		testing.expect_value(t, prepare(&g, &jc, &sa, &geos, nil, W, H), o3d.Error.None)

		// Submit one recorder, wait for it, and sweep — the other recorder is still open!
		if submit_b_first {
			pt_b := gpu.submit(&rec_b)
			gpu.wait(g.device, pt_b)
		} else {
			pt_a := gpu.submit(&rec_a)
			gpu.wait(g.device, pt_a)
		}
		recorders_resolve(&g)
		sweep_retired(&g)

		// While the remaining recorder is still open, the retired pool slab must still be live,
		// and preparing its job again must rotate rather than overwriting the open recorder's slab.
		pool_alive := g.device.slab_slots.live[old_vslot] && g.device.slab_slots.gen[old_vslot] == old_vgen
		testing.expectf(t, pool_alive,
			"iter %d: retired shared pool slab was freed while second recorder still open", iter)
		if !pool_alive {
			// Do not submit a command buffer whose referenced slab was already freed (would GPU fault).
			return
		}
		if submit_b_first {
			testing.expect_value(t, prepare(&g, &ja, &sb, &geos, nil, W, H), o3d.Error.None)
			pt_a := gpu.submit(&rec_a)
			gpu.wait(g.device, pt_a)
		} else {
			testing.expect_value(t, prepare(&g, &jb, &sa, &geos, nil, W, H), o3d.Error.None)
			pt_b := gpu.submit(&rec_b)
			gpu.wait(g.device, pt_b)
		}

		got_a, _ := read(&g, out_a, W, H)
		defer delete(got_a)
		got_b, _ := read(&g, out_b, W, H)
		defer delete(got_b)
		testing.expectf(t, parity.bytes_differ(got_a, ref_a) == 0,
			"iter %d: frame A differed (%d bytes)", iter, parity.bytes_differ(got_a, ref_a))
		testing.expectf(t, parity.bytes_differ(got_b, ref_b) == 0,
			"iter %d: frame B differed (%d bytes)", iter, parity.bytes_differ(got_b, ref_b))

		recorders_resolve(&g)
		sweep_retired(&g)
		testing.expect(t, !g.device.slab_slots.live[old_vslot] || g.device.slab_slots.gen[old_vslot] != old_vgen,
			"retired shared pool slab leaked after both recorders finished")
	}
}

@(private = "file")
fill_textures_leaving :: proc(d: ^gpu.Device, leave: int, fillers: ^[dynamic]gpu.Texture) {
	for d.texture_slots.top > leave {
		t, err := gpu.texture_create(d, {width = 1, height = 1, format = COLOR_FORMAT, usage = {.Sampled}})
		if err != .None {
			break
		}
		append(fillers, t)
	}
}

@(private = "file")
free_textures :: proc(d: ^gpu.Device, fillers: ^[dynamic]gpu.Texture) {
	for t in fillers {
		gpu.texture_destroy(d, t)
	}
	clear(fillers)
}

@(private = "file")
is_tex_live :: proc(d: ^gpu.Device, tx: gpu.Texture) -> bool {
	if tx == 0 {
		return false
	}
	slot := int(u32(tx) & 0xFFFF)
	gen := u16(u32(tx) >> 16)
	return d.texture_slots.live[slot] && d.texture_slots.gen[slot] == gen
}

@(private = "file")
is_slab_live :: proc(d: ^gpu.Device, s: gpu.Slab) -> bool {
	if s == 0 {
		return false
	}
	slot := int(u32(s) & 0xFFFF)
	gen := u16(u32(s) >> 16)
	return d.slab_slots.live[slot] && d.slab_slots.gen[slot] == gen
}

// Forced mid-allocation failures in every `ensure_*` helper must return `false`,
// leak zero texture slots, create `blurred` only when motion blur is active,
// and recover on the next call.
@(test)
test_forced_alloc_failures :: proc(t: ^testing.T) {
	dev: gpu.Device
	if !open_device(t, &dev, max_textures = 64) {
		return
	}
	defer close_device(&dev)

	g: GPU
	testing.expect_value(t, init(&g, &dev), o3d.Error.None)
	defer {
		testing.expect_value(t, dev.validation_errors, 0)
		destroy(&g)
	}
	flush(&g)

	job: Job
	defer job_destroy(&g, &job)
	fillers: [dynamic]gpu.Texture
	defer delete(fillers)

	count_textures :: proc(d: ^gpu.Device) -> int {
		_, texs := live_counts(d)
		return texs
	}

	// 1. ensure_targets (creates 4 textures: fail after 2)
	base := count_textures(&dev)
	fill_textures_leaving(&dev, 2, &fillers)
	testing.expect(t, !ensure_targets(&g, 64, 64), "ensure_targets should fail when slots exhausted")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)
	testing.expect(t, ensure_targets(&g, 64, 64), "ensure_targets should recover")

	// 2. ensure_runs (creates 2 textures: fail after 1)
	base = count_textures(&dev)
	fill_textures_leaving(&dev, 1, &fillers)
	testing.expect(t, !ensure_runs(&g), "ensure_runs should fail")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)
	testing.expect(t, ensure_runs(&g), "ensure_runs should recover")

	// 3. ensure_shadow (creates 2 textures: fail after 1)
	base = count_textures(&dev)
	fill_textures_leaving(&dev, 1, &fillers)
	testing.expect(t, !ensure_shadow(&g, &job, 0, 64), "ensure_shadow should fail")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)
	testing.expect(t, ensure_shadow(&g, &job, 0, 64), "ensure_shadow should recover")

	// 4. ensure_depth (creates 2 textures: fail after 1)
	base = count_textures(&dev)
	fill_textures_leaving(&dev, 1, &fillers)
	testing.expect(t, !ensure_depth(&g, &job, 64, 64), "ensure_depth should fail")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)
	testing.expect(t, ensure_depth(&g, &job, 64, 64), "ensure_depth should recover")

	// 5. ensure_motion: velocity_map + nearness_map (no blurred unless motion == true),
	//    then blurred + motion_tables on failure/recovery.
	cam := o3d.Camera{position = {0, 0, 3}, fov = 45, near = 0.1, far = 10, max_blur = 0.05}
	base = count_textures(&dev)
	fill_textures_leaving(&dev, 1, &fillers)
	testing.expect(t, !ensure_motion(&g, &job, 64, 64, false, cam), "ensure_motion(false) should fail mid-maps")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)

	testing.expect(t, ensure_motion(&g, &job, 64, 64, false, cam), "ensure_motion(false) should succeed")
	testing.expect(t, job.blurred == 0, "ensure_motion(false) must not create blurred texture")
	testing.expect_value(t, count_textures(&dev), base + 2)

	fill_textures_leaving(&dev, 0, &fillers)
	testing.expect(t, !ensure_motion(&g, &job, 64, 64, true, cam), "ensure_motion blurred fail")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base + 2)

	fill_textures_leaving(&dev, 2, &fillers)
	testing.expect(t, !ensure_motion(&g, &job, 64, 64, true, cam), "ensure_motion motion_tables fail")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base + 3)
	testing.expect(t, ensure_motion(&g, &job, 64, 64, true, cam), "ensure_motion(true) should recover")

	// 6. ensure_snapshot (1 texture + mip views: fail mid-views)
	base = count_textures(&dev)
	fill_textures_leaving(&dev, 2, &fillers)
	testing.expect(t, !ensure_snapshot(&g, &job, 64, 64), "ensure_snapshot should fail mid-views")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)
	testing.expect(t, ensure_snapshot(&g, &job, 64, 64), "ensure_snapshot should recover")

	// 7. ensure_reflection (1 texture + mip views: fail mid-views)
	base = count_textures(&dev)
	fill_textures_leaving(&dev, 2, &fillers)
	testing.expect(t, !ensure_reflection(&g, &job, 64, 64, 4), "ensure_reflection should fail mid-views")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)
	testing.expect(t, ensure_reflection(&g, &job, 64, 64, 4), "ensure_reflection should recover")

	// 8. ensure_bloom (4 level textures + 1 across texture: fail mid-levels and on across)
	base = count_textures(&dev)
	fill_textures_leaving(&dev, 2, &fillers)
	testing.expect(t, !ensure_bloom(&g, &job, 64, 64, 4), "ensure_bloom should fail mid-levels")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)

	fill_textures_leaving(&dev, 4, &fillers)
	testing.expect(t, !ensure_bloom(&g, &job, 64, 64, 4), "ensure_bloom should fail on bloom_across")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)
	testing.expect(t, ensure_bloom(&g, &job, 64, 64, 4), "ensure_bloom should recover")

	// 9. ensure_focus (5 textures: fail after 2)
	base = count_textures(&dev)
	fill_textures_leaving(&dev, 2, &fillers)
	testing.expect(t, !ensure_focus(&g, &job, 64, 64), "ensure_focus should fail mid-tables")
	free_textures(&dev, &fillers)
	testing.expect_value(t, count_textures(&dev), base)
	testing.expect(t, ensure_focus(&g, &job, 64, 64), "ensure_focus should recover")
}

// Recording into an external recorder, then recording/submitting internally with the
// same Job, and then resizing must keep resources needed by the external recorder alive.
@(test)
test_external_then_internal_record_then_resize :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)
	a.scene.depth = true

	sb: o3d.Scene
	defer o3d.scene_destroy(&sb)
	sb.camera = {position = {0, 0, 3.5}, target = {0, 0, 0}, fov = 45, near = 0.1, far = 20}
	sb.background_color = {0.1, 0.25, 0.05, 1}
	append(&sb.lights, o3d.Light{kind = .Directional, color = {1, 1, 1}, intensity = 2.0, position = {-1, 2, 3}})
	append(&sb.lights, o3d.Light{kind = .Ambient, color = {1, 1, 1}, intensity = 0.4})
	mb := o3d.MATERIAL_DEFAULT
	mb.color = {0.1, 0.85, 0.3}
	append(&sb.draws, o3d.Draw{o3d.sphere(&a.geos, 0.6, 20, 12), o3d.compose({0, 0, 0}), mb})

	W1, H1 :: u32(160), u32(120)
	W2, H2 :: u32(256), u32(192)
	out1 := target(&g, W1, H1)
	out2 := target(&g, W1, H1)
	defer {
		flush(&g)
		if out1 != 0 do gpu.texture_destroy(g.device, out1)
		if out2 != 0 do gpu.texture_destroy(g.device, out2)
	}

	testing.expect_value(t, render(&g, &a.scene, &a.geos, nil, out1, W1, H1), o3d.Error.None)
	ref1, _ := read(&g, out1, W1, H1)
	defer delete(ref1)
	testing.expect_value(t, render(&g, &sb, &a.geos, nil, out2, W1, H1), o3d.Error.None)
	ref2, _ := read(&g, out2, W1, H1)
	defer delete(ref2)

	ext_rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &ext_rec), gpu.Error.None)
	defer gpu.recorder_destroy(&ext_rec)

	// External prepare + record on g.job (unsubmitted).
	testing.expect_value(t, prepare(&g, &g.job, &a.scene, &a.geos, nil, W1, H1), o3d.Error.None)
	old_depth := g.job.depth_map
	testing.expect(t, old_depth != 0, "expected g.job.depth_map")
	old_slot := int(u32(old_depth) & 0xFFFF)
	old_gen := u16(u32(old_depth) >> 16)

	gpu.begin(&ext_rec)
	testing.expect_value(t, record(&g, &g.job, out1, &ext_rec), o3d.Error.None)

	// Internal render of the same Job (`g.job`) while `ext_rec` is still unsubmitted.
	testing.expect_value(t, render(&g, &sb, &a.geos, nil, out2, W1, H1), o3d.Error.None)

	// Resize `g.job`: must retire `old_depth` while `ext_rec` holds a use on `g.job`.
	testing.expect_value(t, prepare(&g, &g.job, &a.scene, &a.geos, nil, W2, H2), o3d.Error.None)
	testing.expect(t, g.device.texture_slots.live[old_slot] && g.device.texture_slots.gen[old_slot] == old_gen,
		"old depth_map destroyed while external recorder still held g.job")

	pt := gpu.submit(&ext_rec)
	gpu.wait(g.device, pt)

	got1, _ := read(&g, out1, W1, H1)
	defer delete(got1)
	got2, _ := read(&g, out2, W1, H1)
	defer delete(got2)
	testing.expectf(t, parity.bytes_differ(got1, ref1) == 0, "external frame differed (%d bytes)", parity.bytes_differ(got1, ref1))
	testing.expectf(t, parity.bytes_differ(got2, ref2) == 0, "internal frame differed (%d bytes)", parity.bytes_differ(got2, ref2))

	recorders_resolve(&g)
	sweep_retired(&g)
	testing.expect(t, !g.device.texture_slots.live[old_slot] || g.device.texture_slots.gen[old_slot] != old_gen,
		"old depth_map leaked after external recorder completed")
}

// Preparing a second, larger job that grows shared targets and pools must not
// invalidate an already-prepared smaller job's subsequent record().
@(test)
test_record_after_other_job_grows_targets :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a := Parity_Assets{shaders = {formats = shader_formats(&g)}}
	defer parity_assets_destroy(&a)
	c_bloom, _ := parity.find_case("bloom")
	testing.expect(t, c_bloom.build(&a) == "")
	scene_a := a.scene
	a.scene = {}
	defer o3d.scene_destroy(&scene_a)

	sb: o3d.Scene
	defer o3d.scene_destroy(&sb)
	test_scene(&sb, &a.geos)
	n := 0
	for n < 80 {
		n += 1
		_ = o3d.sphere(&a.geos, 0.25 + f32(n) * 0.01, 24, 16)
	}

	WA, HA :: u32(160), u32(120)
	WB, HB :: u32(320), u32(240)
	out_a := target(&g, WA, HA)
	out_b := target(&g, WB, HB)
	defer {
		flush(&g)
		if out_a != 0 do gpu.texture_destroy(g.device, out_a)
		if out_b != 0 do gpu.texture_destroy(g.device, out_b)
	}

	testing.expect_value(t, render(&g, &scene_a, &a.geos, &a.shaders, out_a, WA, HA, textures = &a.textures), o3d.Error.None)
	ref_a, _ := read(&g, out_a, WA, HA)
	defer delete(ref_a)

	ja, jb: Job
	defer job_destroy(&g, &ja)
	defer job_destroy(&g, &jb)

	testing.expect_value(t, prepare(&g, &ja, &scene_a, &a.geos, &a.shaders, WA, HA, &a.textures), o3d.Error.None)
	testing.expect_value(t, prepare(&g, &jb, &sb, &a.geos, &a.shaders, WB, HB, &a.textures), o3d.Error.None)

	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)

	gpu.begin(&rec)
	err_a := record(&g, &ja, out_a, &rec)
	testing.expectf(t, err_a == nil, "record(ja) after jb grew targets/pools returned %v", err_a)
	err_b := record(&g, &jb, out_b, &rec)
	testing.expectf(t, err_b == nil, "record(jb) returned %v", err_b)
	pt := gpu.submit(&rec)
	gpu.wait(g.device, pt)
	if err_a != nil {
		return
	}

	got_a, _ := read(&g, out_a, WA, HA)
	defer delete(got_a)
	testing.expectf(t, parity.bytes_differ(got_a, ref_a) == 0,
		"ja after target/pool growth differed by %d bytes", parity.bytes_differ(got_a, ref_a))

	// A reflective job must return .Not_Prepared if shared runs_target is missing.
	ja.prepared = true
	ja.reflect = true
	saved_rt := g.runs_target
	g.runs_target = 0
	gpu.begin(&rec)
	testing.expect_value(t, record(&g, &ja, out_a, &rec), o3d.Error.Not_Prepared)
	g.runs_target = saved_rt
}

// Recording into an external recorder whose submit is dropped (destroyed,
// kept open idle, or re-begun) must not grow the job's slabs without bound. An
// idle recorder still pins what was retired while it is open (the GPU's shared
// use covers the pools and targets), so the bound only rules out a leak per
// frame.
@(test)
test_dropped_recorder_no_leak :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	out := target(&g, 160, 120)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}

	rec_drop, rec_idle, rec_reuse: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec_drop), gpu.Error.None)
	testing.expect_value(t, gpu.recorder_init(g.device, &rec_idle), gpu.Error.None)
	testing.expect_value(t, gpu.recorder_init(g.device, &rec_reuse), gpu.Error.None)
	idle_alive := true
	defer if idle_alive do gpu.recorder_destroy(&rec_idle)
	defer gpu.recorder_destroy(&rec_reuse)

	// (a) Record into rec_drop and destroy it without submitting.
	{
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)
		test_scene(&scene, &geos)
		gpu.begin(&rec_drop)
		testing.expect_value(t, render(&g, &scene, &geos, nil, out, 160, 120, &rec_drop), o3d.Error.None)
		gpu.recorder_destroy(&rec_drop)
	}

	// (b) Record into rec_idle and keep it alive (never submitted) across 70 geometry-replacing renders.
	idle_geos: o3d.Geometries
	defer o3d.geometries_destroy(&idle_geos)
	idle_scene: o3d.Scene
	defer o3d.scene_destroy(&idle_scene)
	test_scene(&idle_scene, &idle_geos)
	gpu.begin(&rec_idle)
	testing.expect_value(t, render(&g, &idle_scene, &idle_geos, nil, out, 160, 120, &rec_idle), o3d.Error.None)

	for i in 0 ..< 70 {
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)
		test_scene(&scene, &geos)
		_ = o3d.sphere(&geos, 0.3 + f32(i % 8) * 0.05, 16, 12)
		err := render(&g, &scene, &geos, nil, out, 160, 120)
		testing.expectf(t, err == nil, "render %d with dropped/idle recorder: %v", i, err)
		if err != nil {
			return
		}
	}
	slabs, _ := live_counts(g.device)
	testing.expectf(t, slabs < gpu.MAX_SLABS / 2, "too many live slabs with dropped/idle recorder: %d", slabs)

	gpu.recorder_destroy(&rec_idle)
	idle_alive = false
	recorders_resolve(&g)
	sweep_retired(&g)
	testing.expect_value(t, len(g.retired), 0)
	testing.expect_value(t, len(g.use.recs), 0)

	// (c) Record into rec_reuse, drop the begin, begin again, submit and wait.
	{
		geos: o3d.Geometries
		defer o3d.geometries_destroy(&geos)
		scene: o3d.Scene
		defer o3d.scene_destroy(&scene)
		test_scene(&scene, &geos)
		gpu.begin(&rec_reuse)
		testing.expect_value(t, render(&g, &scene, &geos, nil, out, 160, 120, &rec_reuse), o3d.Error.None)
		gpu.begin(&rec_reuse)
		testing.expect_value(t, render(&g, &scene, &geos, nil, out, 160, 120, &rec_reuse), o3d.Error.None)
		pt := gpu.submit(&rec_reuse)
		gpu.wait(g.device, pt)
	}
	recorders_resolve(&g)
	sweep_retired(&g)
	testing.expect_value(t, len(g.retired), 0)
	testing.expect_value(t, len(g.use.recs), 0)
	for s in g.recorders {
		testing.expect(t, s.rec == nil, "recorder slot still open after dropped recorder test")
	}
}

// Preparing and submitting 4 in-flight frames of one Job while both the
// shared vertex pool and the Job's slab capacity grow must succeed and match refs.
@(test)
test_more_than_two_frames_and_growth_in_flight :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)

	sb: o3d.Scene
	defer o3d.scene_destroy(&sb)
	test_scene(&sb, &a.geos)
	// Add enough extra spheres to grow g.vertices and enough draws to exceed the initial 64 KiB job slab.
	extra := o3d.sphere(&a.geos, 0.25, 48, 32)
	for _ in 0 ..< 48 {
		_ = o3d.sphere(&a.geos, 0.2, 32, 16)
	}
	for i in 0 ..< 250 {
		m := o3d.MATERIAL_DEFAULT
		m.color = {0.2, 0.5, f32(i % 10) * 0.08}
		append(&sb.draws, o3d.Draw{extra, o3d.compose({f32(i % 5) * 0.1, 0, -2}), m})
	}

	W, H :: u32(160), u32(120)
	N :: 4
	outs: [N]gpu.Texture
	recs: [N]gpu.Recorder
	pts: [N]gpu.Timeline
	refs: [N][]u8
	for i in 0 ..< N {
		outs[i] = target(&g, W, H)
		testing.expect_value(t, gpu.recorder_init(g.device, &recs[i]), gpu.Error.None)
	}
	defer {
		flush(&g)
		for i in 0 ..< N {
			delete(refs[i])
			if outs[i] != 0 do gpu.texture_destroy(g.device, outs[i])
			gpu.recorder_destroy(&recs[i])
		}
	}

	for i in 0 ..< N {
		sc := &sb if i == N - 1 else &a.scene
		testing.expect_value(t, render(&g, sc, &a.geos, nil, outs[i], W, H), o3d.Error.None)
		refs[i], _ = read(&g, outs[i], W, H)
	}

	// Re-create a smaller geos table so step N-1 triggers static pool growth too.
	geos_run: o3d.Geometries
	defer o3d.geometries_destroy(&geos_run)
	s_small, s_big: o3d.Scene
	defer o3d.scene_destroy(&s_small)
	defer o3d.scene_destroy(&s_big)
	test_scene(&s_small, &geos_run)

	job: Job
	defer job_destroy(&g, &job)
	for i in 0 ..< N {
		sc := &s_small
		if i == N - 1 {
			test_scene(&s_big, &geos_run)
			g_big := o3d.sphere(&geos_run, 0.25, 48, 32)
			for _ in 0 ..< 48 {
				_ = o3d.sphere(&geos_run, 0.2, 32, 16)
			}
			for j in 0 ..< 250 {
				m := o3d.MATERIAL_DEFAULT
				m.color = {0.2, 0.5, f32(j % 10) * 0.08}
				append(&s_big.draws, o3d.Draw{g_big, o3d.compose({f32(j % 5) * 0.1, 0, -2}), m})
			}
			sc = &s_big
		}
		testing.expect_value(t, prepare(&g, &job, sc, &geos_run, nil, W, H), o3d.Error.None)
		gpu.begin(&recs[i])
		testing.expect_value(t, record(&g, &job, outs[i], &recs[i]), o3d.Error.None)
	}
	testing.expectf(t, len(job.slabs) >= N, "expected at least %d job slabs for %d in-flight frames, got %d", N, N, len(job.slabs))
	testing.expectf(t, job.slabs[len(job.slabs) - 1].capacity > job.slabs[0].capacity,
		"expected last job slab capacity (%d) > initial (%d)", job.slabs[len(job.slabs) - 1].capacity, job.slabs[0].capacity)
	for i in 0 ..< N {
		pts[i] = gpu.submit(&recs[i])
	}
	for pt in pts {
		gpu.wait(g.device, pt)
	}
	for i in 0 ..< N {
		got, _ := read(&g, outs[i], W, H)
		defer delete(got)
		testing.expectf(t, parity.bytes_differ(got, refs[i]) == 0,
			"in-flight frame %d differed (%d bytes)", i, parity.bytes_differ(got, refs[i]))
	}
}

// Standalone `record_motion_blur` over host textures must match software `o3d.motion_blur`,
// rebuild tables when `max_blur` changes tile size, and free cleanly via `motion_tables_destroy`.
@(test)
test_record_motion_blur :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	W, H :: u32(32), u32(24)
	N :: int(W * H)
	color_tx, cerr := gpu.texture_create(g.device, {width = W, height = H, format = LIGHT_FORMAT, usage = {.Sampled}})
	vel_tx, verr := gpu.texture_create(g.device, {width = W, height = H, format = VELOCITY_FORMAT, usage = {.Sampled}})
	near_tx, nerr := gpu.texture_create(g.device, {width = W, height = H, format = NEARNESS_FORMAT, usage = {.Sampled}})
	out_tx, oerr := gpu.texture_create(g.device, {width = W, height = H, format = LIGHT_FORMAT, usage = {.Color_Target, .Sampled}})
	testing.expect_value(t, cerr, gpu.Error.None)
	testing.expect_value(t, verr, gpu.Error.None)
	testing.expect_value(t, nerr, gpu.Error.None)
	testing.expect_value(t, oerr, gpu.Error.None)

	stage_sz := N * (size_of([4]f16) + size_of([2]f16) + size_of(f16))
	stage_slab, serr := gpu.slab_create(g.device, .Cpu_Write, stage_sz)
	testing.expect_value(t, serr, gpu.Error.None)

	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	mt: Motion_Tables
	defer {
		flush(&g)
		motion_tables_destroy(&g, &mt)
		gpu.recorder_destroy(&rec)
		recorders_resolve(&g)
		sweep_retired(&g)
		if stage_slab != 0 do gpu.slab_destroy(g.device, stage_slab)
		for tx in ([]gpu.Texture{color_tx, vel_tx, near_tx, out_tx}) {
			if tx != 0 do gpu.texture_destroy(g.device, tx)
		}
	}

	color_f32 := make([][4]f32, N)
	vel_f32 := make([][2]f32, N)
	near_f32 := make([]f32, N)
	sw_out := make([][4]f32, N)
	defer {
		delete(color_f32)
		delete(vel_f32)
		delete(near_f32)
		delete(sw_out)
	}

	color_off := 0
	vel_off := N * size_of([4]f16)
	near_off := vel_off + N * size_of([2]f16)
	cpu := gpu.slab_cpu(g.device, stage_slab)

	for y in 0 ..< int(H) {
		for x in 0 ..< int(W) {
			idx := y * int(W) + x
			fg := x >= 10 && x <= 20 && y >= 6 && y <= 18
			c := [4]f32{1.0, 0.2, 0.1, 1.0} if fg else [4]f32{0.1, 0.3, 0.8, 1.0}
			v := [2]f32{5.0, 1.5} if fg else [2]f32{0, 0}
			nz := f32(-1.0) if fg else f32(-4.0)
			color_f32[idx] = c
			vel_f32[idx] = v
			near_f32[idx] = nz
			(^([4]f16))(&cpu[color_off + idx * size_of([4]f16)])^ = {f16(c[0]), f16(c[1]), f16(c[2]), f16(c[3])}
			(^([2]f16))(&cpu[vel_off + idx * size_of([2]f16)])^ = {f16(v[0]), f16(v[1])}
			(^f16)(&cpu[near_off + idx * size_of(f16)])^ = f16(nz)
		}
	}

	stage_gpu := gpu.slab_gpu(g.device, stage_slab)
	gpu.begin(&rec)
	for tx in ([]gpu.Texture{color_tx, vel_tx, near_tx, out_tx}) do gpu.texture_init(&rec, tx)
	gpu.copy_buffer_to_texture(&rec, stage_gpu + gpu.Gpu_Ptr(color_off), color_tx, {width = W, height = H})
	gpu.copy_buffer_to_texture(&rec, stage_gpu + gpu.Gpu_Ptr(vel_off), vel_tx, {width = W, height = H})
	gpu.copy_buffer_to_texture(&rec, stage_gpu + gpu.Gpu_Ptr(near_off), near_tx, {width = W, height = H})
	gpu.barrier(&rec, {.Copy}, {.Fragment})
	gpu.wait(g.device, gpu.submit(&rec))

	sw_mt: o3d.Motion_Tables
	defer o3d.motion_tables_destroy(&sw_mt)

	for params, step in ([]o3d.Motion_Blur{{max_blur = 4, depth_scale = 0.02}, {max_blur = 10, depth_scale = 0.02}}) {
		gpu.begin(&rec)
		testing.expect_value(t, record_motion_blur(&g, &mt, &rec, color_tx, vel_tx, near_tx, out_tx, W, H, params), o3d.Error.None)
		gpu.wait(g.device, gpu.submit(&rec))

		expected_tile := u32(params.max_blur)
		testing.expect_value(t, mt.maps.size, ([3]u32{W, H, expected_tile}))

		got, rerr := read_rgba16f(&g, out_tx, W, H)
		defer delete(got)
		testing.expect_value(t, rerr, o3d.Error.None)
		o3d.motion_blur(&sw_mt, color_f32, vel_f32, near_f32, int(W), int(H), params, sw_out)

		se := f64(0)
		for i in 0 ..< N {
			for c in 0 ..< 4 {
				d := f64(f32(got[i * 4 + c]) - sw_out[i][c])
				se += d * d
			}
		}
		psnr := 10 * math.log10(f64(N * 4) / max(se, 1e-12))
		testing.expectf(t, psnr > 40.0, "step %d record_motion_blur PSNR %.2f dB <= 40 dB", step, psnr)
	}

	// Rejects undersized textures and in-place aliasing (`color == out`).
	small_tx, serr2 := gpu.texture_create(g.device, {width = W - 1, height = H, format = LIGHT_FORMAT, usage = {.Sampled}})
	testing.expect_value(t, serr2, gpu.Error.None)
	defer if small_tx != 0 do gpu.texture_destroy(g.device, small_tx)
	gpu.begin(&rec)
	testing.expect_value(t, record_motion_blur(&g, &mt, &rec, color_tx, vel_tx, near_tx, color_tx, W, H, {max_blur = 4, depth_scale = 0.02}), o3d.Error.Not_Prepared)
	testing.expect_value(t, record_motion_blur(&g, &mt, &rec, small_tx, vel_tx, near_tx, out_tx, W, H, {max_blur = 4, depth_scale = 0.02}), o3d.Error.Not_Prepared)
}

// Destroying or re-initializing an open recorder must latch `gpu.submitted(device)`
// rather than reading as "never submitted".
@(test)
test_submit_then_destroy_latches_submitted :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)

	out := target(&g, 160, 120)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}

	rec1, rec2: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec1), gpu.Error.None)
	testing.expect_value(t, gpu.recorder_init(g.device, &rec2), gpu.Error.None)
	rec1_alive := true
	defer if rec1_alive do gpu.recorder_destroy(&rec1)
	defer gpu.recorder_destroy(&rec2)

	job: Job
	defer job_destroy(&g, &job)
	testing.expect_value(t, prepare(&g, &job, &a.scene, &a.geos, nil, 160, 120), o3d.Error.None)
	gpu.begin(&rec1)
	testing.expect_value(t, record(&g, &job, out, &rec1), o3d.Error.None)

	gpu.begin(&rec2)
	pt2 := gpu.submit(&rec2)
	gpu.wait(g.device, pt2)

	// Destroy rec1 (device -> nil) and check use latches >= pt2.
	gpu.recorder_destroy(&rec1)
	rec1_alive = false
	recorders_resolve(&g)
	use_resolve(&g, &job.use)
	testing.expectf(t, job.use.point >= pt2, "expected job.use.point >= %d after recorder_destroy, got %d", pt2, job.use.point)

	// Submit on a fresh recorder, wait, destroy, re-init, then prepare again:
	// the slot must close, latch >= pt3, and reuse the single slab.
	testing.expect_value(t, gpu.recorder_init(g.device, &rec1), gpu.Error.None)
	rec1_alive = true
	job2: Job
	defer job_destroy(&g, &job2)
	testing.expect_value(t, prepare(&g, &job2, &a.scene, &a.geos, nil, 160, 120), o3d.Error.None)
	gpu.begin(&rec1)
	testing.expect_value(t, record(&g, &job2, out, &rec1), o3d.Error.None)
	pt3 := gpu.submit(&rec1)
	gpu.wait(g.device, pt3)
	gpu.recorder_destroy(&rec1)
	testing.expect_value(t, gpu.recorder_init(g.device, &rec1), gpu.Error.None)
	testing.expect_value(t, prepare(&g, &job2, &a.scene, &a.geos, nil, 160, 120), o3d.Error.None)
	for s in g.recorders {
		testing.expect(t, s.rec == nil, "recorder slot stayed open after destroy + re-init")
	}
	testing.expectf(t, job2.use.point >= pt3, "expected job2.use.point >= %d after submit/destroy/re-init, got %d", pt3, job2.use.point)
	testing.expect_value(t, len(job2.slabs), 1)
}

// Once a recorder has been submitted (or destroyed) and one more o3d call has returned,
// o3d must no longer dereference the caller's Recorder pointer even when the Job stays idle.
@(test)
test_recorder_detached_after_one_o3d_call :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)

	out := target(&g, 160, 120)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}

	job: Job
	defer job_destroy(&g, &job)
	rec := new(gpu.Recorder)
	defer free(rec)
	testing.expect_value(t, gpu.recorder_init(g.device, rec), gpu.Error.None)

	testing.expect_value(t, prepare(&g, &job, &a.scene, &a.geos, nil, 160, 120), o3d.Error.None)
	gpu.begin(rec)
	testing.expect_value(t, record(&g, &job, out, rec), o3d.Error.None)
	pt := gpu.submit(rec)
	gpu.wait(g.device, pt)

	// One unrelated public o3d call observes the submitted recorder and detaches it.
	tmp := target(&g, 16, 16)
	if tmp != 0 do gpu.texture_destroy(g.device, tmp)

	// Destroy and poison the recorder's memory before `job` is used again.
	gpu.recorder_destroy(rec)
	mem.set(rec, 0xDD, size_of(gpu.Recorder))

	testing.expect_value(t, prepare(&g, &job, &a.scene, &a.geos, nil, 160, 120), o3d.Error.None)
	testing.expect_value(t, len(job.slabs), 1)
}

// Resizing `Motion_Tables` or calling `motion_tables_destroy` while external recorders
// still hold recorded passes must keep old map textures and slabs alive until completed.
@(test)
test_motion_tables_resize_and_destroy_while_recorder_open :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	W, H :: u32(32), u32(24)
	N :: int(W * H)
	color_tx, _ := gpu.texture_create(g.device, {width = W, height = H, format = LIGHT_FORMAT, usage = {.Sampled}})
	vel_tx, _ := gpu.texture_create(g.device, {width = W, height = H, format = VELOCITY_FORMAT, usage = {.Sampled}})
	near_tx, _ := gpu.texture_create(g.device, {width = W, height = H, format = NEARNESS_FORMAT, usage = {.Sampled}})
	out1, _ := gpu.texture_create(g.device, {width = W, height = H, format = LIGHT_FORMAT, usage = {.Color_Target, .Sampled}})
	out2, _ := gpu.texture_create(g.device, {width = W, height = H, format = LIGHT_FORMAT, usage = {.Color_Target, .Sampled}})

	stage_sz := N * (size_of([4]f16) + size_of([2]f16) + size_of(f16))
	stage_slab, _ := gpu.slab_create(g.device, .Cpu_Write, stage_sz)

	rec1, rec2: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec1), gpu.Error.None)
	testing.expect_value(t, gpu.recorder_init(g.device, &rec2), gpu.Error.None)
	mt: Motion_Tables
	defer {
		flush(&g)
		motion_tables_destroy(&g, &mt)
		gpu.recorder_destroy(&rec1)
		gpu.recorder_destroy(&rec2)
		if stage_slab != 0 do gpu.slab_destroy(g.device, stage_slab)
		for tx in ([]gpu.Texture{color_tx, vel_tx, near_tx, out1, out2}) {
			if tx != 0 do gpu.texture_destroy(g.device, tx)
		}
	}

	color_f32 := make([][4]f32, N)
	vel_f32 := make([][2]f32, N)
	near_f32 := make([]f32, N)
	sw_out := make([][4]f32, N)
	defer {
		delete(color_f32)
		delete(vel_f32)
		delete(near_f32)
		delete(sw_out)
	}

	color_off := 0
	vel_off := N * size_of([4]f16)
	near_off := vel_off + N * size_of([2]f16)
	cpu := gpu.slab_cpu(g.device, stage_slab)
	for y in 0 ..< int(H) {
		for x in 0 ..< int(W) {
			idx := y * int(W) + x
			fg := x >= 8 && x <= 18 && y >= 4 && y <= 16
			c := [4]f32{0.9, 0.3, 0.1, 1.0} if fg else [4]f32{0.1, 0.2, 0.7, 1.0}
			v := [2]f32{6.0, 1.0} if fg else [2]f32{0, 0}
			nz := f32(-1.0) if fg else f32(-4.0)
			color_f32[idx] = c
			vel_f32[idx] = v
			near_f32[idx] = nz
			(^([4]f16))(&cpu[color_off + idx * size_of([4]f16)])^ = {f16(c[0]), f16(c[1]), f16(c[2]), f16(c[3])}
			(^([2]f16))(&cpu[vel_off + idx * size_of([2]f16)])^ = {f16(v[0]), f16(v[1])}
			(^f16)(&cpu[near_off + idx * size_of(f16)])^ = f16(nz)
		}
	}

	stage_gpu := gpu.slab_gpu(g.device, stage_slab)
	gpu.begin(&rec1)
	for tx in ([]gpu.Texture{color_tx, vel_tx, near_tx, out1, out2}) do gpu.texture_init(&rec1, tx)
	gpu.copy_buffer_to_texture(&rec1, stage_gpu + gpu.Gpu_Ptr(color_off), color_tx, {width = W, height = H})
	gpu.copy_buffer_to_texture(&rec1, stage_gpu + gpu.Gpu_Ptr(vel_off), vel_tx, {width = W, height = H})
	gpu.copy_buffer_to_texture(&rec1, stage_gpu + gpu.Gpu_Ptr(near_off), near_tx, {width = W, height = H})
	gpu.barrier(&rec1, {.Copy}, {.Fragment})
	gpu.wait(g.device, gpu.submit(&rec1))

	// Record into rec1 (leave open), then resize mt into rec2 (also open).
	p1 := o3d.Motion_Blur{max_blur = 4, depth_scale = 0.02}
	p2 := o3d.Motion_Blur{max_blur = 10, depth_scale = 0.02}
	gpu.begin(&rec1)
	testing.expect_value(t, record_motion_blur(&g, &mt, &rec1, color_tx, vel_tx, near_tx, out1, W, H, p1), o3d.Error.None)
	old_rows := mt.maps.rows
	old_slab := mt.slabs[0].slab

	gpu.begin(&rec2)
	testing.expect_value(t, record_motion_blur(&g, &mt, &rec2, color_tx, vel_tx, near_tx, out2, W, H, p2), o3d.Error.None)
	testing.expect(t, is_tex_live(g.device, old_rows), "old motion rows texture freed while rec1 open")
	testing.expect(t, is_slab_live(g.device, old_slab), "old motion slab freed while rec1 open")

	// Destroy mt while rec2 is still open holding the resized maps and second slab.
	new_rows := mt.maps.rows
	new_slab := mt.slabs[1].slab
	motion_tables_destroy(&g, &mt)
	testing.expect(t, is_tex_live(g.device, new_rows), "resized motion rows texture freed while rec2 open")
	testing.expect(t, is_slab_live(g.device, new_slab), "second motion slab freed while rec2 open")

	pt1 := gpu.submit(&rec1)
	pt2 := gpu.submit(&rec2)
	gpu.wait(g.device, pt1)
	gpu.wait(g.device, pt2)

	sw_mt: o3d.Motion_Tables
	defer o3d.motion_tables_destroy(&sw_mt)
	Pair :: struct {
		tx: gpu.Texture,
		p:  o3d.Motion_Blur,
	}
	for pair, step in ([]Pair{{out1, p1}, {out2, p2}}) {
		got, rerr := read_rgba16f(&g, pair.tx, W, H)
		defer delete(got)
		testing.expect_value(t, rerr, o3d.Error.None)
		o3d.motion_blur(&sw_mt, color_f32, vel_f32, near_f32, int(W), int(H), pair.p, sw_out)
		se := f64(0)
		for i in 0 ..< N {
			for c in 0 ..< 4 {
				d := f64(f32(got[i * 4 + c]) - sw_out[i][c])
				se += d * d
			}
		}
		psnr := 10 * math.log10(f64(N * 4) / max(se, 1e-12))
		testing.expectf(t, psnr > 40.0, "step %d open-recorder motion_blur PSNR %.2f dB", step, psnr)
	}

	recorders_resolve(&g)
	sweep_retired(&g)
	testing.expect(t, !is_tex_live(g.device, old_rows), "old motion rows leaked after rec1 finished")
	testing.expect(t, !is_tex_live(g.device, new_rows), "resized motion rows leaked after rec2 finished")
	testing.expect(t, !is_slab_live(g.device, old_slab) && !is_slab_live(g.device, new_slab), "motion slabs leaked")
}

// Calling `job_destroy` while a recorder holding commands for that Job is still open
// must retire the Job's slab and textures until the recorder completes.
@(test)
test_job_destroy_while_recorder_open :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)
	a.scene.depth = true

	W, H :: u32(160), u32(120)
	out := target(&g, W, H)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}

	testing.expect_value(t, render(&g, &a.scene, &a.geos, nil, out, W, H), o3d.Error.None)
	ref, _ := read(&g, out, W, H)
	defer delete(ref)

	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)

	job: Job
	testing.expect_value(t, prepare(&g, &job, &a.scene, &a.geos, nil, W, H), o3d.Error.None)
	old_depth := job.depth_map
	old_slab := job.slabs[job.active_slab].slab

	gpu.begin(&rec)
	testing.expect_value(t, record(&g, &job, out, &rec), o3d.Error.None)

	job_destroy(&g, &job)
	testing.expect(t, is_tex_live(g.device, old_depth), "depth_map freed while recorder still open")
	testing.expect(t, is_slab_live(g.device, old_slab), "job slab freed while recorder still open")

	pt := gpu.submit(&rec)
	gpu.wait(g.device, pt)
	got, _ := read(&g, out, W, H)
	defer delete(got)
	testing.expectf(t, parity.bytes_differ(got, ref) == 0, "rendered frame differed (%d bytes)", parity.bytes_differ(got, ref))

	recorders_resolve(&g)
	sweep_retired(&g)
	testing.expect(t, !is_tex_live(g.device, old_depth), "depth_map leaked after recorder completed")
	testing.expect(t, !is_slab_live(g.device, old_slab), "job slab leaked after recorder completed")
}

// Re-initializing a fresh recorder at the same address each frame after submitting,
// waiting, and destroying it must close the slot and reuse the single job slab.
@(test)
test_aba_fresh_recorder_reinit :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	a: Parity_Assets
	defer parity_assets_destroy(&a)
	test_scene(&a.scene, &a.geos)

	out := target(&g, 160, 120)
	defer {
		flush(&g)
		if out != 0 do gpu.texture_destroy(g.device, out)
	}

	job: Job
	defer job_destroy(&g, &job)
	rec: gpu.Recorder
	for _ in 0 ..< 20 {
		testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
		testing.expect_value(t, prepare(&g, &job, &a.scene, &a.geos, nil, 160, 120), o3d.Error.None)
		gpu.begin(&rec)
		testing.expect_value(t, record(&g, &job, out, &rec), o3d.Error.None)
		gpu.wait(g.device, gpu.submit(&rec))
		gpu.recorder_destroy(&rec)
	}
	testing.expectf(t, len(job.slabs) <= 2, "re-init per frame grew job slabs to %d", len(job.slabs))
	tmp := target(&g, 1, 1)
	if tmp != 0 do gpu.texture_destroy(g.device, tmp)
	for s in g.recorders {
		testing.expect(t, s.rec == nil, "re-init per frame left a recorder slot open")
	}

	// Same loop reusing one recorder begun again each frame (no re-init).
	job2: Job
	defer job_destroy(&g, &job2)
	rec2: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec2), gpu.Error.None)
	defer gpu.recorder_destroy(&rec2)
	for _ in 0 ..< 20 {
		testing.expect_value(t, prepare(&g, &job2, &a.scene, &a.geos, nil, 160, 120), o3d.Error.None)
		gpu.begin(&rec2)
		testing.expect_value(t, record(&g, &job2, out, &rec2), o3d.Error.None)
		gpu.wait(g.device, gpu.submit(&rec2))
	}
	testing.expectf(t, len(job2.slabs) <= 2, "begin per frame grew job slabs to %d", len(job2.slabs))
}

// Custom materials: multi-job prepare/record with distinct Param_Range values,
// late external texture binding on shader_maps, morphed position hook, blending,
// Param_Range mismatch skipping, and Shaders generation reset/retirement.
@(test)
test_custom_materials_gpu :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)

	W, H :: u32(64), u32(64)
	out_a := target(&g, W, H)
	out_b := target(&g, W, H)
	defer {
		flush(&g)
		if out_a != 0 do gpu.texture_destroy(g.device, out_a)
		if out_b != 0 do gpu.texture_destroy(g.device, out_b)
	}

	shaders := o3d.Shaders{formats = shader_formats(&g)}
	defer o3d.shaders_destroy(&shaders)
	geos: o3d.Geometries
	defer o3d.geometries_destroy(&geos)

	Color_P :: struct {
		tint: [3]f32,
	}
	tint_id, terr := o3d.shader(&shaders, {
		params  = "vec3 tint;\n",
		surface = `vec4 surface(Surface_In s, Params p) { return vec4(p.tint, 1.0); }`,
	})
	testing.expect_value(t, len(terr), 0)

	// 1. Two jobs prepared before either is recorded keep distinct Param_Range bytes.
	sa, sb: o3d.Scene
	defer o3d.scene_destroy(&sa)
	defer o3d.scene_destroy(&sb)
	plane_geo := o3d.plane(&geos, 4, 4)
	for sc in ([2]struct {
		sc:  ^o3d.Scene,
		col: [3]f32,
	}{{&sa, {0, 1, 0}}, {&sb, {0, 0, 1}}}) {
		sc.sc.camera = {position = {0, 0, 2}, fov = 50, near = 0.1, far = 20}
		m := o3d.MATERIAL_DEFAULT
		m.shader = tint_id
		m.params = o3d.scene_params(sc.sc, Color_P{tint = sc.col})
		append(&sc.sc.draws, o3d.Draw{plane_geo, o3d.compose(), m})
	}
	ja, jb: Job
	defer job_destroy(&g, &ja)
	defer job_destroy(&g, &jb)
	testing.expect_value(t, prepare(&g, &ja, &sa, &geos, &shaders, W, H), o3d.Error.None)
	testing.expect_value(t, prepare(&g, &jb, &sb, &geos, &shaders, W, H), o3d.Error.None)
	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)
	gpu.begin(&rec)
	testing.expect_value(t, record(&g, &jb, out_b, &rec), o3d.Error.None)
	testing.expect_value(t, record(&g, &ja, out_a, &rec), o3d.Error.None)
	gpu.wait(g.device, gpu.submit(&rec))
	px_a, _ := read(&g, out_a, W, H)
	px_b, _ := read(&g, out_b, W, H)
	defer delete(px_a)
	defer delete(px_b)
	mid := (H / 2 * W + W / 2) * 4
	testing.expectf(t, px_a[mid + 1] > 240 && px_a[mid + 2] < 5, "job A green: %v", px_a[mid:][:4])
	testing.expectf(t, px_b[mid + 2] > 240 && px_b[mid + 1] < 5, "job B blue: %v", px_b[mid:][:4])

	// 2. Late external texture binding on shader_maps between prepare() and record().
	ext_id, eerr := o3d.shader(&shaders, {
		textures = {"albedo"},
		surface  = `vec4 surface(Surface_In s, Params p) { return vec4(tex_sample(tex(albedo), s.uv).rgb, 1.0); }`,
	})
	testing.expect_value(t, len(eerr), 0)
	textures: o3d.Textures
	defer o3d.textures_destroy(&textures)
	ext_handle := o3d.texture_add_external(&textures, 1, 1)
	sc_ext: o3d.Scene
	defer o3d.scene_destroy(&sc_ext)
	sc_ext.camera = {position = {0, 0, 2}, fov = 50, near = 0.1, far = 20}
	m_ext := o3d.MATERIAL_DEFAULT
	m_ext.shader = ext_id
	m_ext.shader_maps[o3d.shader_texture(&shaders, ext_id, "albedo")] = ext_handle
	append(&sc_ext.draws, o3d.Draw{plane_geo, o3d.compose(), m_ext})

	j_ext: Job
	defer job_destroy(&g, &j_ext)
	testing.expect_value(t, prepare(&g, &j_ext, &sc_ext, &geos, &shaders, W, H, &textures), o3d.Error.None)
	ext_gpu_tex, _ := gpu.texture_create(g.device, {width = 1, height = 1, format = COLOR_FORMAT, usage = {.Sampled, .Color_Target}})
	defer {
		flush(&g)
		if ext_gpu_tex != 0 do gpu.texture_destroy(g.device, ext_gpu_tex)
	}
	gpu.begin(&rec)
	gpu.texture_init(&rec, ext_gpu_tex)
	gpu.pass_begin(&rec, {colors = {{texture = ext_gpu_tex, load = .Clear, store = .Store, clear = {0.9, 0.2, 0.1, 1}}, {}, {}, {}}})
	gpu.viewport(&rec, {0, 0, 1, 1})
	gpu.scissor(&rec, {0, 0, 1, 1})
	gpu.pass_end(&rec)
	gpu.barrier(&rec, {.Color_Output}, {.Fragment})
	gpu.wait(g.device, gpu.submit(&rec))
	texture_set_external(&g, &textures, ext_handle, ext_gpu_tex)
	gpu.begin(&rec)
	testing.expect_value(t, record(&g, &j_ext, out_a, &rec), o3d.Error.None)
	gpu.wait(g.device, gpu.submit(&rec))
	px_ext, _ := read(&g, out_a, W, H)
	defer delete(px_ext)
	testing.expectf(t, px_ext[mid] > 230 && px_ext[mid + 1] > 100 && px_ext[mid + 2] < 100, "late-bound external custom map sampled linear red: %v", px_ext[mid:][:4])

	// 3. Mismatched Param_Range cleanly skips draw without validation errors.
	sc_bad: o3d.Scene
	defer o3d.scene_destroy(&sc_bad)
	sc_bad.camera = {position = {0, 0, 2}, fov = 50, near = 0.1, far = 20}
	sc_bad.background_color = {0.2, 0.2, 0.8, 1}
	m_bad := o3d.MATERIAL_DEFAULT
	m_bad.shader = tint_id
	m_bad.params = {offset = 0, size = 4} // wrong size (needs 12)
	append(&sc_bad.draws, o3d.Draw{plane_geo, o3d.compose(), m_bad})
	testing.expect_value(t, render(&g, &sc_bad, &geos, &shaders, out_a, W, H), o3d.Error.None)
	px_bad, _ := read(&g, out_a, W, H)
	defer delete(px_bad)
	testing.expectf(t, px_bad[mid + 2] > 180 && px_bad[mid + 1] < 140, "mismatched Param_Range skipped, background shows: %v", px_bad[mid:][:4])

	// 4. Shaders generation change invalidates stale prepared jobs and retires old pipelines safely.
	j_stale: Job
	defer job_destroy(&g, &j_stale)
	testing.expect_value(t, prepare(&g, &j_stale, &sa, &geos, &shaders, W, H), o3d.Error.None)
	shaders2 := o3d.Shaders{formats = shader_formats(&g)}
	defer o3d.shaders_destroy(&shaders2)
	id2, _ := o3d.shader(&shaders2, {surface = `vec4 surface(Surface_In s, Params p) { return vec4(1.0, 0.8, 0.0, 1.0); }`})
	testing.expect(t, id2 != 0 && shaders2.generation != shaders.generation)
	sc_new: o3d.Scene
	defer o3d.scene_destroy(&sc_new)
	sc_new.camera = {position = {0, 0, 2}, fov = 50, near = 0.1, far = 20}
	m_new := o3d.MATERIAL_DEFAULT
	m_new.shader = id2
	append(&sc_new.draws, o3d.Draw{plane_geo, o3d.compose(), m_new})
	testing.expect_value(t, render(&g, &sc_new, &geos, &shaders2, out_a, W, H), o3d.Error.None)
	gpu.begin(&rec)
	testing.expect_value(t, record(&g, &j_stale, out_b, &rec), o3d.Error.Not_Prepared)
	gpu.wait(g.device, gpu.submit(&rec))

	// 5. custom material without position ignores .Alpha_Mask/.Color_Map/.Alpha_Map/opacity=0 in depth and shadow passes.
	no_pos_id, nperr := o3d.shader(&shaders2, {surface = `vec4 surface(Surface_In s, Params p) { return vec4(0.9, 0.2, 0.1, 1.0); }`})
	testing.expect_value(t, len(nperr), 0)
	zero_tex_tbl: o3d.Textures
	defer o3d.textures_destroy(&zero_tex_tbl)
	zero_px := [4]u8{0, 0, 0, 0}
	zero_tex := o3d.texture_add(&zero_tex_tbl, zero_px[:], 1, 1)
	sc_b4: o3d.Scene
	defer o3d.scene_destroy(&sc_b4)
	sc_b4.camera = {position = {0, 4, 0.01}, target = {0, 0, 0}, orthographic = true, height = 4, near = 0.1, far = 20}
	sc_b4.depth = true
	append(&sc_b4.lights, o3d.Light{kind = .Directional, color = 1, intensity = 3, position = {2.5, 5, 0}, target = {0, 0, 0}, cast_shadow = true})
	append(&sc_b4.lights, o3d.Light{kind = .Ambient, color = 1, intensity = 0.05})
	floor_m := o3d.MATERIAL_DEFAULT
	floor_m.color, floor_m.flags = {1, 1, 1}, {.Receive_Shadow}
	append(&sc_b4.draws, o3d.Draw{o3d.plane(&geos, 6, 6), o3d.compose({0, 0, 0}, {-math.PI / 2, 0, 0}), floor_m})
	b4_m := o3d.MATERIAL_DEFAULT
	b4_m.shader = no_pos_id
	b4_m.side = .Double
	b4_m.flags = {.Cast_Shadow, .Alpha_Mask}
	b4_m.color_map = zero_tex
	b4_m.alpha_map = zero_tex
	b4_m.opacity = 0
	b4_m.alpha_cutoff = 0.5
	append(&sc_b4.draws, o3d.Draw{o3d.box(&geos, 1.5, 0.2, 1.5), o3d.compose({0, 1.5, 0}), b4_m})
	testing.expect_value(t, render(&g, &sc_b4, &geos, &shaders2, out_a, W, H, textures = &zero_tex_tbl), o3d.Error.None)
	px_b4, _ := read(&g, out_a, W, H)
	defer delete(px_b4)
	d_b4, derr_b4 := read_depth(&g, depth(&g), W, H)
	defer delete(d_b4)
	testing.expect_value(t, derr_b4, o3d.Error.None)
	testing.expectf(t, d_b4[H / 2 * W + W / 2] > 0, "GPU custom draw with Alpha_Mask+opacity=0 writes depth: %v", d_b4[H / 2 * W + W / 2])
	shad_g := px_b4[(H / 2 * W + 18) * 4]
	lit_g := px_b4[(H / 2 * W + 56) * 4]
	testing.expectf(t, shad_g < 80 && lit_g > 120, "GPU custom draw with Alpha_Mask+opacity=0 casts shadow: shadowed=%d lit=%d", shad_g, lit_g)

	// 6. sync_shaders keeps cached pipelines and mirrored generation when shaders == nil or generation == 0.
	mirrored_gen := g.mirrored.shaders
	pipe_count := len(g.shader_pipelines)
	testing.expect(t, mirrored_gen != 0 && pipe_count > 0)
	j_custom, j_nil, j_empty: Job
	defer job_destroy(&g, &j_custom)
	defer job_destroy(&g, &j_nil)
	defer job_destroy(&g, &j_empty)
	empty_shaders: o3d.Shaders
	testing.expect_value(t, prepare(&g, &j_custom, &sc_new, &geos, &shaders2, W, H), o3d.Error.None)
	testing.expect_value(t, prepare(&g, &j_nil, &sc_bad, &geos, nil, W, H), o3d.Error.None)
	testing.expect_value(t, prepare(&g, &j_empty, &sc_bad, &geos, &empty_shaders, W, H), o3d.Error.None)
	testing.expect_value(t, g.mirrored.shaders, mirrored_gen)
	testing.expect_value(t, len(g.shader_pipelines), pipe_count)
	gpu.begin(&rec)
	testing.expect_value(t, record(&g, &j_custom, out_a, &rec), o3d.Error.None)
	testing.expect_value(t, record(&g, &j_nil, out_b, &rec), o3d.Error.None)
	testing.expect_value(t, record(&g, &j_empty, out_b, &rec), o3d.Error.None)
	gpu.wait(g.device, gpu.submit(&rec))
}

// A lost device (marked as oplat marks one): every entry point returns
// .Device before any other check and records nothing, the targets return
// 0, no recorder row is added per call, and the tables are destroyed
// cleanly.
@(test)
test_lost_device_returns_device :: proc(t: ^testing.T) {
	g: GPU
	if !test_gpu(t, &g) {
		return
	}
	defer end_gpu(t, &g)
	geos: o3d.Geometries
	defer o3d.geometries_destroy(&geos)
	scene: o3d.Scene
	defer o3d.scene_destroy(&scene)
	o3d.scene_clear(&scene)
	scene.camera = {position = {0, 1, 4}, fov = 50, near = 0.1, far = 100}
	scene.depth = true
	append(&scene.lights, o3d.Light{kind = .Hemisphere, color = {1, 1, 1}, ground = {0.3, 0.3, 0.3}, intensity = 1})
	append(&scene.draws, o3d.Draw{o3d.box(&geos, 1, 1, 1), o3d.compose(), o3d.MATERIAL_DEFAULT})
	W, H :: u32(32), u32(32)
	out := target(&g, W, H)
	img := depth_image_target(&g, W, H)
	defer gpu.texture_destroy(g.device, out)
	defer gpu.texture_destroy(g.device, img)
	testing.expect(t, out != 0 && img != 0)
	job: Job
	defer job_destroy(&g, &job)
	mt: Motion_Tables
	defer motion_tables_destroy(&g, &mt)
	rec: gpu.Recorder
	testing.expect_value(t, gpu.recorder_init(g.device, &rec), gpu.Error.None)
	defer gpu.recorder_destroy(&rec)
	// A frame while the device is well, so the job is prepared and has its depth.
	testing.expect_value(t, prepare(&g, &job, &scene, &geos, nil, W, H), o3d.Error.None)
	gpu.begin(&rec)
	testing.expect_value(t, record(&g, &job, out, &rec), o3d.Error.None)
	gpu.wait(g.device, gpu.submit(&rec))
	testing.expect_value(t, prepare(&g, &job, &scene, &geos, nil, W, H), o3d.Error.None)
	recorders_resolve(&g)
	rows := len(g.recorders)

	when ODIN_OS == .Darwin {
		intrinsics.atomic_store(&g.device.completed.lost, true)
	} else {
		intrinsics.atomic_store(&g.device.lost, true)
	}
	testing.expect(t, gpu.lost(g.device))
	for _ in 0 ..< 3 {
		testing.expect_value(t, record(&g, &job, out, &rec), o3d.Error.Device)
		testing.expect_value(t, record_depth_into(&g, &job, img, 100, &rec), o3d.Error.Device)
		testing.expect_value(t, record_motion_blur(&g, &mt, &rec, out, out, out, img, W, H, {max_blur = 4, depth_scale = 0.02}), o3d.Error.Device)
		testing.expect_value(t, prepare(&g, &job, &scene, &geos, nil, W, H), o3d.Error.Device)
		testing.expect_value(t, render(&g, &scene, &geos, nil, out, W, H), o3d.Error.Device)
		_, rerr := read(&g, out, W, H)
		testing.expect_value(t, rerr, o3d.Error.Device)
		_, derr := read_depth_image(&g, img, W, H)
		testing.expect_value(t, derr, o3d.Error.Device)
		_, zerr := read_depth(&g, 0, W, H)
		testing.expect_value(t, zerr, o3d.Error.Device)
		_, lerr := read_light(&g, W, H)
		testing.expect_value(t, lerr, o3d.Error.Device)
		testing.expect_value(t, target(&g, W, H), gpu.Texture(0))
		testing.expect_value(t, depth_image_target(&g, W, H), gpu.Texture(0))
	}
	testing.expect_value(t, len(g.recorders), rows)
	other: GPU
	testing.expect_value(t, init(&other, g.device), o3d.Error.Device)
}
