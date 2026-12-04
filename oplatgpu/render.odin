package o3d_oplatgpu

import "core:math/linalg"
import "core:mem"

import "deps:oplat/gpu"

import o3d ".."

@(private)
Motion_Maps :: struct {
	rows, tiles, around: gpu.Texture,
	size:                [3]u32,
}

// Standalone GPU motion-blur tables over host textures (`record_motion_blur`),
// kept across frames and freed with `motion_tables_destroy` before `destroy(g)`.
Motion_Tables :: struct {
	maps:  Motion_Maps,
	slabs: [dynamic]Job_Slab,
	use:   Use,
}

@(private = "file")
Post_Step :: struct {
	pass:      o3d.Pass,
	target:    gpu.Texture,
	size:      [2]u32,
	block_off: u32,
}

// Per-job or motion-table Cpu_Write slab slot tracking submission state via
// `Use` so `prepare()` / `record_motion_blur()` never overwrites data referenced
// by an unsubmitted or in-flight GPU frame.
@(private = "file")
Job_Slab :: struct {
	slab:     gpu.Slab,
	gpu_ptr:  gpu.Gpu_Ptr,
	capacity: u32,
	use:      Use,
}

// Byte offsets into the active job slab and shared geometry/index pools,
// resolved against live base pointers at `record()` time.
@(private = "file")
Prepared_Draw :: struct {
	pipe:              gpu.Graphics_Pipeline,
	vert_off:          u64,
	skin_off:          u64,
	draw_off:          u64,
	mat_off:           u64,
	frame_off:         u64,
	params_off:        u64,
	params_opened_off: u64,
	custom_tex_off:    u64,
	index_off:         u64,
	index_count:       u32,
	instances:         u32,
	dyn:               bool,
	has_skin:          bool,
	is_custom:         bool,
}

@(private = "file")
Draw_Range :: struct {
	first, count: int,
}

// Byte offset within the active job slab of a handle referencing an external
// `o3d.Texture_Id`, patched right before recording so callers may bind
// externals up to `record()`.
@(private = "file")
External_Patch :: struct {
	offset: u32,
	id:     o3d.Texture_Id,
}

@(private = "file")
Draw_Bases :: struct {
	verts_dyn, verts_static:     gpu.Gpu_Ptr,
	skin, deltas, words:         gpu.Gpu_Ptr,
	indices_dyn, indices_static: gpu.Gpu_Ptr,
	slab:                        gpu.Gpu_Ptr,
}

@(private = "file")
MAX_LIGHT_PATCHES :: 3 // Bloom_Bright + Focus_Half + Focus_Gather (or Motion_Gather alone)

// A render in two steps, for a host recording it at a point of its own
// command stream where nothing may be made: `prepare` mirrors new geometry and
// textures into the GPU's shared pools, ensures shared render targets fit at
// least `width x height`, builds draws/blocks in an idle or fresh per-frame
// slab, and creates any per-job offscreen maps; `record` then resolves live
// shared buffer bases and render-target handles, patches external textures
// bound up to `record`, and records the frame's passes into the caller's
// `gpu.Recorder`, creating zero GPU resources and waiting on nothing.
//
// Each `prepare` produces a single-use frame that may be recorded once (either
// into a caller-owned `gpu.Recorder` submitted and recycled by the host, or
// via `render()`), under GPU's recorder rule. Destroy every Job made against
// `g` before calling `destroy(g)`.
//
// `record` returns `.Not_Prepared` when `job` has not been prepared (or was
// already recorded), when `Geometries`, `Textures` or `Shaders` restarted a
// generation (`mirrored != g.mirrored`), when shared targets were not
// allocated or are smaller than the prepared frame (including `g.runs_target == 0`
// when `job.reflect` is set), or when `out` or `rec` is nil/0. Preparing another
// job that grows shared pools or targets leaves earlier prepared jobs valid.
// Reused frame after frame (`job_destroy` frees it).
Job :: struct {
	prepared:    bool,
	depth_ready: bool,
	mirrored: struct {
		geometry: o3d.Generation,
		textures: o3d.Generation,
		shaders:  o3d.Generation,
	},
	width, height: u32,

	use:         Use,
	slabs:       [dynamic]Job_Slab,
	active_slab: int,

	// Expanded scene geometry/instances/materials and per-draw variant IDs.
	expanded:        o3d.Expanded_Draws,
	materials:       [dynamic]o3d.Shading_Material,
	material_blocks: [dynamic]o3d.Material_Block,
	joint_table:     [dynamic]o3d.Mat4,
	joint_bases:     [dynamic][2]u32,
	program_ids:     [dynamic]i32,
	mirror_ids:      [dynamic]i32,
	shadow_ids:      [dynamic]i32,
	velocity_ids:    [dynamic]i32,
	skinned_draws:   [dynamic]bool,
	custom_tex_offs: [dynamic]u32,
	order:           [dynamic]int,
	mirror_order:    [dynamic]int,
	depth_draws:     [dynamic]int,
	casters:         [o3d.MAX_SHADOWS][dynamic]int,

	// Shadow state and offscreen textures.
	shadows:       [o3d.MAX_SHADOWS]o3d.Shadow,
	shadow_count:  int,
	shadow_maps:   [o3d.MAX_SHADOWS]gpu.Texture,
	shadow_depths: [o3d.MAX_SHADOWS]gpu.Texture,
	shadow_sizes:  [o3d.MAX_SHADOWS]u32,

	// Depth / velocity / nearness passes.
	depth:            bool,
	motion:           bool,
	depth_map:        gpu.Texture,
	depth_buffer:     gpu.Texture,
	velocity_map:     gpu.Texture,
	nearness_map:     gpu.Texture,
	blurred:          gpu.Texture,
	depth_size:       [2]u32,
	velocity_size:    [2]u32,
	blurred_size:     [2]u32,
	motion_maps:      Motion_Maps,
	camera_block:     o3d.Frame_Block,
	opened_view_proj: o3d.Mat4,

	// The reflection's light and runs, and the transmission snapshot, each
	// with a view per level (what writes it, and what the level above reads).
	reflect:          bool,
	reflection_tex:   gpu.Texture,
	reflection_views: [o3d.MAX_MIPS]gpu.Texture,
	runs_tex:         gpu.Texture,
	runs_views:       [o3d.MAX_MIPS]gpu.Texture,
	reflection_size:  [3]u32,

	snapshot:        int,
	snapshot_tex:    gpu.Texture,
	snapshot_views:  [o3d.MAX_MIPS]gpu.Texture,
	snapshot_levels: u32,
	snapshot_size:   [2]u32,

	// Bloom + depth of field intermediate targets.
	bloom_on:           bool,
	bloom:              o3d.Bloom_Chain,
	bloom_levels:       [o3d.BLOOM_MAX_LEVELS]gpu.Texture,
	bloom_across:       gpu.Texture,
	bloom_across_level: int,
	bloom_size:         [2]u32,
	focus:              bool,
	focus_tables:       [5]gpu.Texture,
	focus_size:         [2]u32,

	// Byte offsets into the active job slab for per-pass fixed data.
	clear:            [4]f32,
	background:       o3d.Texture_Id,
	dyn_verts_off:    u32,
	dyn_indices_off:  u32,
	sprite_rows_off:  u32,
	joints_off:       u32,
	rows_off:         u32,
	materials_off:    u32,
	frame_off:        u32,
	mirror_frame_off: u32,
	bg_off:           u32,
	far_off:          u32,
	post_blocks_off:  u32,
	has_dyn_verts:    bool,
	has_dyn_indices:  bool,
	has_sprites:      bool,
	has_joints:       bool,
	has_rows:         bool,
	has_bg:           bool,
	has_depth_pass:   bool,

	draws:          [dynamic]Prepared_Draw,
	shadow_ranges:  [o3d.MAX_SHADOWS]Draw_Range,
	velocity_range: Draw_Range,
	mirror_range:   Draw_Range,
	main_range:     Draw_Range,
	snapshot_draws: int,

	post_steps:      [dynamic]Post_Step,
	post_blocks:     [dynamic]o3d.Post_Block,
	final_pass:      o3d.Pass,
	final_block_off: u32,
	light_patches:   [MAX_LIGHT_PATCHES]u32,
	light_patch_n:   int,

	ext_patches: [dynamic]External_Patch,
}

// Retires GPU resources held by `job` against its tracked uses and frees host arrays.
// Must be called before `destroy(g)`.
job_destroy :: proc(g: ^GPU, job: ^Job) {
	recorders_resolve(g)
	if g.device != nil {
		for &s in job.slabs {
			retire_slab(g, s.slab, &s.use)
			delete(s.use.recs)
		}
		for i in 0 ..< o3d.MAX_SHADOWS {
			release_shadow_slot(g, job, i)
		}
		release_depth(g, job)
		release_snapshot(g, job)
		release_reflection(g, job)
		release_bloom(g, job)
		release_focus(g, job)
	} else {
		for &s in job.slabs {
			delete(s.use.recs)
		}
	}
	for i in 0 ..< o3d.MAX_SHADOWS {
		delete(job.casters[i])
	}
	delete(job.use.recs)
	delete(job.slabs)
	delete(job.materials)
	delete(job.material_blocks)
	delete(job.joint_table)
	delete(job.joint_bases)
	delete(job.program_ids)
	delete(job.mirror_ids)
	delete(job.shadow_ids)
	delete(job.velocity_ids)
	delete(job.skinned_draws)
	delete(job.custom_tex_offs)
	delete(job.order)
	delete(job.mirror_order)
	delete(job.depth_draws)
	delete(job.draws)
	delete(job.post_steps)
	delete(job.post_blocks)
	delete(job.ext_patches)
	o3d.expanded_draws_destroy(&job.expanded)
	job^ = {}
}

// Prepares `job` for `scene` at `width x height`: builds draw lists, compiles
// needed shaders/pipelines, uploads new geometry/textures, and packs all
// per-frame uniform/dynamic data into an idle or fresh slab.
prepare :: proc(g: ^GPU, job: ^Job, scene: ^o3d.Scene, geos: ^o3d.Geometries, shaders: ^o3d.Shaders, width, height: u32, textures: ^o3d.Textures = nil) -> o3d.Error {
	recorders_resolve(g)
	job.prepared = false
	job.depth_ready = false
	if device_lost(g) {
		return .Device
	}
	if g.device == nil || width == 0 || height == 0 {
		return .Not_Prepared
	}

	sweep_retired(g)
	use_resolve(g, &job.use)

	// Every texture made from here is initialized in the upload recorder,
	// submitted on the way out (if begun), before any record that first uses
	// one; the job's are retired no sooner than that submit is done.
	defer upload_submit(g, &job.use)

	if !ensure_targets(g, width, height) {
		return .Out_Of_Memory
	}
	sync_mirrors(g, geos, textures)
	sync_shaders(g, shaders)

	view, proj := o3d.camera_matrices(scene.camera, int(width), int(height))
	active := o3d.expand_draws(&job.expanded, scene, geos, view, proj, int(width), int(height))
	lights: [o3d.MAX_LIGHTS]o3d.Shading_Light
	nl := o3d.shading_lights(active.lights[:], &lights)
	o3d.shading_materials(o3d.scene_materials(active), &job.materials, textures)
	o3d.instance_tints(job.materials[:len(active.draws)], &job.expanded)
	o3d.sprite_materials(active, geos, &job.expanded, job.materials[:])

	mv, reflect := o3d.mirror_view(active, job.materials[:], geos, view, proj, int(width), int(height), &job.expanded)
	job.reflect = reflect
	views := [2]o3d.Mat4{proj * view, proj * mv.view}
	ns := o3d.frame_shadows(active, geos, shaders, views[:1 + int(reflect)], &job.shadows, &job.expanded)
	for si in 0 ..< ns {
		if !ensure_shadow(g, job, si, u32(job.shadows[si].size)) {
			return .Out_Of_Memory
		}
		o3d.shadow_casters(active, geos, shaders, &job.shadows[si], &job.casters[si], &job.expanded)
		for &l, li in lights[:nl] {
			if li == job.shadows[si].light {
				l.shadowed = u32(si + 1)
			}
		}
	}

	job.motion = o3d.motion_of(active)
	job.depth = o3d.needs_depth(active) || job.motion
	opened_cam: o3d.Camera
	opened_view, opened_proj: o3d.Mat4
	if job.depth {
		if !ensure_depth(g, job, width, height) || !ensure_motion(g, job, width, height, job.motion, active.camera) {
			return .Out_Of_Memory
		}
		o3d.depth_draws(active, geos, shaders, proj * view, &job.depth_draws, &job.expanded)
		opened_cam = o3d.opened_camera(active.camera) or_else active.camera
		opened_view, opened_proj = o3d.camera_matrices(opened_cam, int(width), int(height))
		job.opened_view_proj = opened_proj * opened_view
	}

	job.bloom, job.bloom_on = o3d.bloom_of(active.bloom, int(width), int(height))
	if job.bloom_on && !ensure_bloom(g, job, width, height, job.bloom.levels) {
		return .Out_Of_Memory
	}
	focus, focused := o3d.focus_of(active.camera, int(height))
	job.focus = focused
	if focused && !ensure_focus(g, job, width, height) {
		return .Out_Of_Memory
	}
	if reflect {
		if !ensure_runs(g) || !ensure_reflection(g, job, u32(mv.width), u32(mv.height), u32(mv.levels)) {
			return .Out_Of_Memory
		}
		o3d.mirror_order(active, geos, shaders, job.materials[:], mv.view, proj, &job.mirror_order, &job.expanded)
	}
	job.snapshot = o3d.draw_order(active, geos, shaders, view, proj, &job.order, &job.expanded)
	if job.snapshot < len(job.order) && !ensure_snapshot(g, job, width, height) {
		return .Out_Of_Memory
	}

	upload_static_and_textures(g, geos, textures) or_return

	env := o3d.shading_environment(active, textures)
	bg_tex, bg_intensity, bg_lod := o3d.shading_background(active, textures)
	job.background = bg_tex
	job.clear = o3d.background_clear_light(active)
	shape := o3d.frame_shape(lights[:nl], ns, env, hdr_texture(textures, env.radiance), active.fog.kind)
	o3d.joint_table(active, job.motion, &job.joint_table, &job.joint_bases)

	nd := len(active.draws)
	o3d.table_grow_non_zero(&job.program_ids, nd)
	o3d.table_grow_non_zero(&job.mirror_ids, nd)
	o3d.table_grow_non_zero(&job.shadow_ids, nd)
	o3d.table_grow_non_zero(&job.velocity_ids, nd)
	o3d.table_grow_non_zero(&job.skinned_draws, nd)
	o3d.table_grow_non_zero(&job.material_blocks, nd)

	for &m, i in job.materials[:nd] {
		job.program_ids[i], job.mirror_ids[i], job.shadow_ids[i], job.velocity_ids[i] = -1, -1, -1, -1
		job.skinned_draws[i] = false
		d := &active.draws[i]
		geo, has_geo := o3d.geometry_get_any(geos, &job.expanded, d.geometry)
		if !has_geo {
			continue
		}
		skinned := d.geometry < o3d.DYNAMIC_GEO_BIT && geo.skinned && len(o3d.scene_draw_joints(active, i)) > 0
		job.skinned_draws[i] = skinned
		if m.shader != 0 {
			op, has_op := o3d.scene_draw_opened_params(active, i)
			if !o3d.shader_draw_valid(shaders, m.shader, m.params, len(active.param_bytes), op, has_op) {
				continue
			}
			sh := o3d.shader_get(shaders, m.shader)
			if !sh.has_position {
				if ns > 0 {
					job.shadow_ids[i] = o3d.program_get(&g.programs, o3d.depth_key(&m, skinned, false))
				}
				if job.depth {
					job.velocity_ids[i] = o3d.program_get(&g.programs, o3d.depth_key(&m, skinned, true))
				}
			}
			continue
		}
		if ns > 0 {
			job.shadow_ids[i] = o3d.program_get(&g.programs, o3d.depth_key(&m, skinned, false))
		}
		if job.depth {
			job.velocity_ids[i] = o3d.program_get(&g.programs, o3d.depth_key(&m, skinned, true))
		}
		job.program_ids[i] = o3d.program_get(&g.programs, o3d.program_key(&m, skinned, false, shape))
		if reflect {
			job.mirror_ids[i] = o3d.program_get(&g.programs, o3d.program_key(&m, skinned, true, shape))
		}
		job.material_blocks[i] = o3d.material_block(&m, geo.sprite_table if geo.mode == .Sprites else geo.curve_table)
		for tid, slot in o3d.material_map_ids(&m) {
			job.material_blocks[i].maps[slot] = tex_handle(g, tid)
		}
	}

	o3d.frame_block(&job.camera_block, active.camera, active.camera.position, proj * view, int(width), int(height), lights[:nl], job.shadows[:ns], env, active.fog, view, proj)
	fill_frame_handles(g, job, &job.camera_block, env, ns, false)
	if job.depth {
		job.camera_block.opened_view = opened_view
		job.camera_block.opened_proj = opened_proj
		job.camera_block.opened_eye = {opened_cam.position.x, opened_cam.position.y, opened_cam.position.z, 0}
	}
	if reflect {
		job.camera_block.reflect = {f32(mv.levels - 1), mv.focal, 0, 0}
	}

	shadow_frames: [o3d.MAX_SHADOWS]o3d.Frame_Block
	for si in 0 ..< ns {
		o3d.frame_block_shadow(&shadow_frames[si], job.shadows[si])
	}

	mirror_block: o3d.Frame_Block
	if reflect {
		o3d.frame_block(&mirror_block, active.camera, mv.eye, proj * mv.view, mv.width, mv.height, lights[:nl], job.shadows[:ns], env, active.fog, mv.view, proj)
		fill_frame_handles(g, job, &mirror_block, env, ns, true)
		mirror_block.clip_plane = mv.plane
	}

	bg_block: o3d.Background_Block
	if bg_tex != 0 {
		bg_block = {
			inv_view_proj      = linalg.inverse(proj * view),
			frame              = {f32(width), f32(height), 0, 0},
			background         = {bg_intensity, bg_lod, f32(u32(hdr_texture(textures, bg_tex))), 0},
			background_map     = tex_handle(g, bg_tex),
			background_sampler = o3d.SAMPLER_ENV,
		}
	}

	far_block: o3d.Far_Block
	if job.depth {
		far_block = {
			opened_far = job.opened_view_proj * linalg.inverse(proj * view),
			frame      = {f32(width), f32(height), 0, 0},
		}
	}

	if !pack_job_slab(g, job, active, geos, shaders, textures, width, height, ns, env, bg_tex, &shadow_frames, &mirror_block, &bg_block, &far_block, focus) {
		return .Out_Of_Memory
	}

	job.mirrored = g.mirrored
	job.width, job.height = width, height
	job.shadow_count = ns
	job.depth_ready = job.depth
	job.prepared = true
	return nil
}

// Records `job` into caller-owned `rec`, resolves shared bases/targets, patches
// external textures bound up to `record()`, renders to internal targets, and
// copies `width x height` into `out`. Creates zero GPU resources. Returns
// `.Not_Prepared` when `job` was not prepared or already recorded, when
// `Geometries`, `Textures` or `Shaders` restarted a generation, or when targets
// or arguments are invalid. `rec` is under GPU's recorder rule.
record :: proc(g: ^GPU, job: ^Job, out: gpu.Texture, rec: ^gpu.Recorder) -> o3d.Error {
	recorders_resolve(g)
	if device_lost(g) {
		return .Device
	}
	return record_into(g, job, out, rec, external = true)
}

@(private = "file")
record_into :: proc(g: ^GPU, job: ^Job, out: gpu.Texture, rec: ^gpu.Recorder, external: bool) -> o3d.Error {
	if !job.prepared || job.mirrored != g.mirrored || job.width == 0 || job.height == 0 || job.width > g.capacity.x || job.height > g.capacity.y || g.output == 0 || out == 0 || rec == nil || (job.reflect && g.runs_target == 0) {
		return .Not_Prepared
	}
	job.prepared = false
	width, height := job.width, job.height

	slab := &job.slabs[job.active_slab]
	if len(job.ext_patches) > 0 || job.light_patch_n > 0 {
		cpu := gpu.slab_cpu(g.device, slab.slab)
		for p in job.ext_patches {
			(^o3d.Gpu_Texture)(&cpu[p.offset])^ = tex_handle(g, p.id)
		}
		resolved := o3d.Gpu_Texture(g.resolved)
		for off in job.light_patches[:job.light_patch_n] {
			(^o3d.Gpu_Texture)(&cpu[off])^ = resolved
		}
	}

	if external {
		ref := recorder_track(g, rec)
		use_note_rec(g, &slab.use, ref)
		use_note_rec(g, &job.use, ref)
		use_note_rec(g, &g.use, ref)
	}

	gpu.barrier(rec, {.Color_Output, .Depth_Output, .Fragment, .Copy}, {.Color_Output, .Depth_Output, .Copy, .Vertex, .Fragment})

	bases := Draw_Bases {
		verts_dyn      = slab.gpu_ptr + gpu.Gpu_Ptr(job.dyn_verts_off) if job.has_dyn_verts else 0,
		verts_static   = g.pools[.Vertices].gpu_ptr,
		skin           = g.pools[.Skin_Vertices].gpu_ptr,
		deltas         = g.pools[.Morph_Deltas].gpu_ptr,
		words          = g.pools[.Curve_Words].gpu_ptr,
		indices_dyn    = slab.gpu_ptr + gpu.Gpu_Ptr(job.dyn_indices_off) if job.has_dyn_indices else 0,
		indices_static = g.pools[.Indices].gpu_ptr,
		slab           = slab.gpu_ptr,
	}

	for si in 0 ..< job.shadow_count {
		draw_shadow_pass(job, rec, si, &bases)
	}
	if job.depth {
		draw_velocity_pass(g, job, rec, width, height, &bases)
	}
	if job.shadow_count > 0 || job.depth {
		gpu.barrier(rec, {.Color_Output, .Depth_Output}, {.Fragment})
	}

	if job.reflect {
		mw, mh := job.reflection_size.x, job.reflection_size.y
		r := job.mirror_range
		light_pass(g, job, rec, mw, mh, {}, false, mirror_draws_slice(job, r), true, &bases)
		gpu.barrier(rec, {.Color_Output}, {.Compute, .Copy})
		frame_chain(g, rec, {g.resolved, g.runs_resolved}, {job.reflection_tex, 0}, {job.reflection_views, job.runs_views}, job.reflection_size.z, mw, mh)
		gpu.barrier(rec, {.Color_Output, .Depth_Output, .Compute, .Copy}, {.Color_Output, .Depth_Output, .Fragment})
	}

	mr := job.main_range
	main_slice := job.draws[mr.first:][:mr.count]
	if job.snapshot < len(job.order) {
		n := job.snapshot_draws
		light_pass(g, job, rec, width, height, job.clear, job.background != 0, main_slice[:n], false, &bases, store = true)
		gpu.barrier(rec, {.Color_Output}, {.Compute, .Copy})
		frame_chain(g, rec, {g.resolved}, {job.snapshot_tex}, {job.snapshot_views}, job.snapshot_levels, width, height)
		gpu.barrier(rec, {.Color_Output, .Depth_Output, .Compute, .Copy}, {.Color_Output, .Depth_Output, .Fragment})
		light_pass(g, job, rec, width, height, job.clear, false, main_slice[n:], false, &bases, load = true)
	} else {
		light_pass(g, job, rec, width, height, job.clear, job.background != 0, main_slice, false, &bases)
	}

	gpu.barrier(rec, {.Color_Output}, {.Fragment})
	post_base := slab.gpu_ptr + gpu.Gpu_Ptr(job.post_blocks_off)
	for step in job.post_steps {
		blk := u64(post_base + gpu.Gpu_Ptr(step.block_off))
		if step.pass == .Focus_Half {
			c0 := gpu.Color_Target{texture = step.target, load = .Dont_Care, store = .Store}
			c1 := gpu.Color_Target{texture = job.focus_tables[4], load = .Dont_Care, store = .Store}
			gpu.pass_begin(rec, {colors = {c0, c1, {}, {}}})
			gpu.viewport(rec, {0, 0, i32(step.size.x), i32(step.size.y)})
			gpu.scissor(rec, {0, 0, i32(step.size.x), i32(step.size.y)})
			gpu.draw(rec, g.post_pipelines[.Focus_Half], &o3d.Pass_Push{block = blk}, 3)
			gpu.pass_end(rec)
		} else {
			fullscreen_draw(rec, g.post_pipelines[step.pass], {texture = step.target, load = .Dont_Care, store = .Store}, step.size.x, step.size.y, &o3d.Pass_Push{block = blk})
		}
		gpu.barrier(rec, {.Color_Output}, {.Fragment})
	}
	fullscreen_draw(rec, g.post_pipelines[job.final_pass], {texture = g.output, load = .Dont_Care, store = .Store}, width, height, &o3d.Pass_Push{block = u64(post_base + gpu.Gpu_Ptr(job.final_block_off))})
	gpu.barrier(rec, {.Color_Output}, {.Copy})
	gpu.copy_texture_to_texture(rec, g.output, out, {width = width, height = height}, {width = width, height = height})
	return nil
}

// Prepares and records `scene` into `out` (`width x height`), submitting and
// waiting when `rec == nil`.
render :: proc(g: ^GPU, scene: ^o3d.Scene, geos: ^o3d.Geometries, shaders: ^o3d.Shaders, out: gpu.Texture, width, height: u32, rec: ^gpu.Recorder = nil, textures: ^o3d.Textures = nil) -> o3d.Error {
	prepare(g, &g.job, scene, geos, shaders, width, height, textures) or_return
	if rec != nil {
		return record_into(g, &g.job, out, rec, external = true)
	}
	gpu.begin(&g.render_rec)
	if err := record_into(g, &g.job, out, &g.render_rec, external = false); err != nil {
		return err
	}
	point := gpu.submit(&g.render_rec)
	use_note_point(&g.job.slabs[g.job.active_slab].use, point)
	use_note_point(&g.job.use, point)
	use_note_point(&g.use, point)
	if !gpu.wait(g.device, point) {
		// No limit was given, so the device is lost: the frame was not drawn.
		return .Device
	}
	sweep_retired(g)
	return nil
}

// Returns `job`'s GPU frame depth map (`R32F`), or 0 if `Scene.depth` was false.
job_depth :: proc "contextless" (job: ^Job) -> gpu.Texture {
	return job.depth_map if job.depth else 0
}

// Records the frame's world-space Z distance image into `target` (`DEPTH_IMAGE_FORMAT`,
// `.Color_Target`). Call after `record()` of the same `job` in the same `gpu.Recorder`;
// inserts a `.Color_Output` -> `.Fragment` barrier before reading `job.depth_map` and
// leaves `target` without a trailing barrier (host inserts one before reading or copying
// `target`). Passes its parameters inline: no GPU allocations and no waits. `rec` is under
// GPU's recorder rule.
record_depth_into :: proc(g: ^GPU, job: ^Job, target: gpu.Texture, far: f32, rec: ^gpu.Recorder) -> o3d.Error {
	recorders_resolve(g)
	if device_lost(g) {
		return .Device
	}
	if g.device == nil || !job.depth_ready || job.depth_map == 0 || target == 0 || rec == nil {
		return .Not_Prepared
	}
	use_note_rec(g, &job.use, recorder_track(g, rec))
	w, h := job.depth_size.x, job.depth_size.y
	c := job.camera_block.camera
	push := o3d.Depth_Image_Block {
		params        = {c.x, c.y, far, c.z},
		frame         = {f32(w), f32(h), 0, 0},
		depth_map     = o3d.Gpu_Texture(job.depth_map),
		depth_sampler = o3d.SAMPLER_NEAREST,
	}

	gpu.barrier(rec, {.Color_Output}, {.Fragment})
	fullscreen_draw(rec, g.depth_pipeline, {texture = target, load = .Dont_Care, store = .Store}, w, h, &push)
	return nil
}

// Frees textures and per-frame slabs owned by standalone `Motion_Tables`.
// Must be called before `destroy(g)`.
motion_tables_destroy :: proc(g: ^GPU, t: ^Motion_Tables) {
	recorders_resolve(g)
	if g.device != nil {
		for tex in ([]gpu.Texture{t.maps.rows, t.maps.tiles, t.maps.around}) {
			retire_texture(g, tex, &t.use)
		}
		for &s in t.slabs {
			retire_slab(g, s.slab, &s.use)
			delete(s.use.recs)
		}
	} else {
		for &s in t.slabs {
			delete(s.use.recs)
		}
	}
	delete(t.slabs)
	delete(t.use.recs)
	t^ = {}
}

// Whether `tex` is a live single-sampled 2D texture (not an array) of `format`,
// with `usage`, at least `w x h`.
// gpu/ has no lookup that doesn't assert on a stale handle, so this reads its
// texture rows by the handle's slot and generation, as gpu.texture_size does.
@(private = "file")
tex_fits :: proc "contextless" (d: ^gpu.Device, tex: gpu.Texture, w, h: u32, format: gpu.Format, usage: gpu.Texture_Usage) -> bool {
	if tex == 0 {
		return false
	}
	slot := int(u32(tex) & 0xFFFF)
	gen := u16(u32(tex) >> 16)
	if slot >= len(d.textures) || !d.texture_slots.live[slot] || d.texture_slots.gen[slot] != gen {
		return false
	}
	row := &d.textures[slot]
	return row.width >= w && row.height >= h && row.format == format && usage <= row.usage && row.samples <= 1 && row.layers == 0
}

// Records standalone GPU motion blur (`o3d.motion_blur` on host textures) into `rec`:
// `color` (premultiplied light, `LIGHT_FORMAT`, `.Sampled`) blurred along `velocity`
// (`VELOCITY_FORMAT`, `.Sampled`, pixels over the shutter's first half) and ordered by
// `nearness` (`NEARNESS_FORMAT`, `.Sampled`, larger is nearer), into `out` (`LIGHT_FORMAT`,
// `.Color_Target`, `out != color`), each at least `width x height` from the top-left.
// Caller must have finished writing `color`, `velocity`, and `nearness` in `.Color_Output`
// or `.Copy` before calling, and must issue its own barrier after `record_motion_blur`
// before reading `out`; `out` is none of the inputs. `rec` is under GPU's recorder rule.
record_motion_blur :: proc(g: ^GPU, t: ^Motion_Tables, rec: ^gpu.Recorder, color, velocity, nearness, out: gpu.Texture, width, height: u32, params: o3d.Motion_Blur) -> o3d.Error {
	recorders_resolve(g)
	if device_lost(g) {
		return .Device
	}
	sweep_retired(g)
	if g.device == nil || t == nil || rec == nil || width == 0 || height == 0 || out == color || out == velocity || out == nearness ||
	   !tex_fits(g.device, color, width, height, LIGHT_FORMAT, {.Sampled}) ||
	   !tex_fits(g.device, velocity, width, height, VELOCITY_FORMAT, {.Sampled}) ||
	   !tex_fits(g.device, nearness, width, height, NEARNESS_FORMAT, {.Sampled}) ||
	   !tex_fits(g.device, out, width, height, LIGHT_FORMAT, {.Color_Target}) {
		return .Not_Prepared
	}

	mc := o3d.motion_chain(int(width), int(height), params)
	tiles := [2]u32{u32(mc.tiles_w), u32(mc.tiles_h)}
	if !ensure_motion_maps(g, rec, &t.maps, &t.use, width, height, u32(mc.tile), tiles) {
		return .Out_Of_Memory
	}

	STRIDE :: (u32(size_of(o3d.Post_Block)) + 15) & ~u32(15)
	slot, ok := acquire_slab(g, &t.slabs, STRIDE * 4, 4 << 10)
	if !ok {
		return .Out_Of_Memory
	}
	s := &t.slabs[slot]
	cpu := gpu.slab_cpu(g.device, s.slab)

	blk := mc.block
	blk.maps[.Velocity] = o3d.Gpu_Texture(velocity)
	mem.copy(&cpu[0], &blk, size_of(o3d.Post_Block))

	blk.maps[.Motion] = o3d.Gpu_Texture(t.maps.rows)
	mem.copy(&cpu[STRIDE], &blk, size_of(o3d.Post_Block))

	blk.maps[.Motion] = o3d.Gpu_Texture(t.maps.tiles)
	mem.copy(&cpu[STRIDE * 2], &blk, size_of(o3d.Post_Block))

	blk.maps[.Light] = o3d.Gpu_Texture(color)
	blk.maps[.Nearness] = o3d.Gpu_Texture(nearness)
	blk.maps[.Motion] = o3d.Gpu_Texture(t.maps.around)
	mem.copy(&cpu[STRIDE * 3], &blk, size_of(o3d.Post_Block))

	ref := recorder_track(g, rec)
	use_note_rec(g, &s.use, ref)
	use_note_rec(g, &t.use, ref)

	gpu.barrier(rec, {.Color_Output, .Copy}, {.Fragment})
	fullscreen_draw(rec, g.post_pipelines[.Motion_Rows], {texture = t.maps.rows, load = .Dont_Care, store = .Store}, tiles.x, height, &o3d.Pass_Push{block = u64(s.gpu_ptr)})
	gpu.barrier(rec, {.Color_Output}, {.Fragment})
	fullscreen_draw(rec, g.post_pipelines[.Motion_Tiles], {texture = t.maps.tiles, load = .Dont_Care, store = .Store}, tiles.x, tiles.y, &o3d.Pass_Push{block = u64(s.gpu_ptr + gpu.Gpu_Ptr(STRIDE))})
	gpu.barrier(rec, {.Color_Output}, {.Fragment})
	fullscreen_draw(rec, g.post_pipelines[.Motion_Around], {texture = t.maps.around, load = .Dont_Care, store = .Store}, tiles.x, tiles.y, &o3d.Pass_Push{block = u64(s.gpu_ptr + gpu.Gpu_Ptr(STRIDE * 2))})
	gpu.barrier(rec, {.Color_Output}, {.Fragment})
	fullscreen_draw(rec, g.post_pipelines[.Motion_Gather], {texture = out, load = .Dont_Care, store = .Store}, width, height, &o3d.Pass_Push{block = u64(s.gpu_ptr + gpu.Gpu_Ptr(STRIDE * 3))})
	return nil
}

// ---- mirror syncing & static uploads ----------------------------------------------------

@(private = "file")
sync_mirrors :: proc(g: ^GPU, geos: ^o3d.Geometries, textures: ^o3d.Textures) {
	if geos != nil && geos.generation != g.mirrored.geometry {
		for &p in g.pools {
			retire_slab(g, p.slab, &g.use)
			p = {}
		}
		g.mirrored.geometry = geos.generation
	}
	if textures != nil && textures.generation != g.mirrored.textures {
		for tex in g.textures {
			retire_texture(g, tex, &g.use)
		}
		clear(&g.textures)
		g.mirrored.textures = textures.generation
	}
}

@(private = "file")
upload_static_and_textures :: proc(g: ^GPU, geos: ^o3d.Geometries, textures: ^o3d.Textures) -> o3d.Error {
	pool_data := [Pool][]u8 {
		.Vertices      = mem.slice_to_bytes(geos.vertices[:]),
		.Skin_Vertices = mem.slice_to_bytes(geos.skin_vertices[:]),
		.Morph_Deltas  = mem.slice_to_bytes(geos.morph_deltas[:]),
		.Indices       = mem.slice_to_bytes(geos.indices[:]),
		.Curve_Words   = mem.slice_to_bytes(geos.curve_words[:]),
	}
	align16 :: proc "contextless" (v: u32) -> u32 {
		return (v + 15) & ~u32(15)
	}

	// Phase 1: allocate all pools and new textures before changing state or
	// beginning the upload recorder so any failure leaves mirrors clean.
	total_bytes: u32
	for p in Pool {
		sz := u32(len(pool_data[p]))
		if sz == 0 {
			continue
		}
		ps := &g.pools[p]
		if !ensure_pool_slab(g, ps, sz) {
			g.mirrored = {}
			return .Out_Of_Memory
		}
		if sz > ps.uploaded {
			total_bytes += align16(sz - ps.uploaded)
		}
	}

	first_new_tex := len(g.textures)
	new_count := (len(textures.list) - first_new_tex) if (textures != nil && len(textures.list) > first_new_tex) else 0
	clear(&g.upload_tex_scratch)
	resize(&g.upload_tex_scratch, new_count)
	new_texs := g.upload_tex_scratch[:new_count]
	destroy_new_texs :: proc(g: ^GPU, texs: []gpu.Texture) {
		for t in texs {
			if t != 0 {
				gpu.texture_destroy(g.device, t)
			}
		}
	}

	if new_count > 0 {
		for tex, i in textures.list[first_new_tex:] {
			if tex.external {
				continue
			}
			gpu_tex, terr := gpu.texture_create(g.device, {
				width  = tex.width,
				height = tex.height,
				format = LIGHT_FORMAT if tex.hdr else COLOR_FORMAT,
				usage  = {.Sampled},
				levels = tex.levels,
			})
			if terr != .None {
				destroy_new_texs(g, new_texs)
				g.mirrored = {}
				return .Out_Of_Memory
			}
			new_texs[i] = gpu_tex
			texel_size := u32(size_of([4]f16) if tex.hdr else size_of([4]u8))
			total_bytes += align16(tex.texel_count * texel_size)
		}
	}

	if total_bytes == 0 {
		for t in new_texs {
			append(&g.textures, t)
		}
		return nil
	}

	// The upload's own staging slab, of just its bytes: upload_submit
	// retires it, to be freed once the copies out of it are done, so a
	// large model's upload leaves no staging memory behind.
	assert(g.upload_slab == 0, "an upload's staging slab is retired by upload_submit")
	staging, err := gpu.slab_create(g.device, .Cpu_Write, int(total_bytes))
	if err != .None {
		destroy_new_texs(g, new_texs)
		g.mirrored = {}
		return .Out_Of_Memory
	}
	g.upload_slab = staging
	upload_gpu := gpu.slab_gpu(g.device, staging)
	upload_begin(g)

	// Phase 2: everything allocated; copy into staging slab and record uploads
	// (into g.upload_rec, which prepare submits).
	cpu := gpu.slab_cpu(g.device, staging)
	at: u32

	for p in Pool {
		data := pool_data[p]
		ps := &g.pools[p]
		sz := u32(len(data))
		if sz <= ps.uploaded {
			continue
		}
		n := sz - ps.uploaded
		mem.copy(&cpu[at], raw_data(data[ps.uploaded:]), int(n))
		gpu.copy_buffer_to_buffer(&g.upload_rec, upload_gpu + gpu.Gpu_Ptr(at), ps.gpu_ptr + gpu.Gpu_Ptr(ps.uploaded), int(n))
		ps.uploaded = sz
		at += align16(n)
	}

	if new_count > 0 {
		for tex, i in textures.list[first_new_tex:] {
			gpu_tex := new_texs[i]
			append(&g.textures, gpu_tex)
			if tex.external {
				continue
			}
			texel_size := u32(size_of([4]f16) if tex.hdr else size_of([4]u8))
			byte_size := tex.texel_count * texel_size
			if tex.hdr {
				mem.copy(&cpu[at], raw_data(textures.hdr_texels[tex.first_texel:]), int(byte_size))
			} else {
				mem.copy(&cpu[at], raw_data(textures.texels[tex.first_texel:]), int(byte_size))
			}
			gpu.texture_init(&g.upload_rec, gpu_tex)
			for l in u32(0) ..< tex.levels {
				mw, mh := max(tex.width >> l, 1), max(tex.height >> l, 1)
				mip_off := (tex.mips[l] - tex.first_texel) * texel_size
				gpu.copy_buffer_to_texture(&g.upload_rec, upload_gpu + gpu.Gpu_Ptr(at + mip_off), gpu_tex, {level = l, width = mw, height = mh})
			}
			at += align16(byte_size)
		}
	}

	// Only after copies: with none, a barrier would take the inits of the
	// textures prepare made, ordering them before these stages alone; the
	// submit orders them before every stage they can be used in.
	if at > 0 {
		gpu.barrier(&g.upload_rec, {.Copy}, {.Vertex, .Fragment, .Copy})
	}
	return nil
}

// Textures prepare made, initialized in g.upload_rec (submitted on
// prepare's way out, before any record that first uses them), once all of a
// group exist: a texture destroyed with its init still in the recorder would
// be named by the submit.
@(private)
inits :: proc(g: ^GPU, texs: ..gpu.Texture) {
	for t in texs {
		if t != 0 {
			gpu.texture_init(upload_begin(g), t)
		}
	}
}

// g.upload_rec, begun if it isn't yet. oplat begins a recorder again only
// once its last submit is done (on Vulkan, begin resets its one command
// pool), so this waits for that first; prepare and target begin it only
// when they have work for it, and most frames have none.
@(private)
upload_begin :: proc(g: ^GPU) -> ^gpu.Recorder {
	if !g.uploading {
		gpu.wait(g.device, g.upload_rec.point)
		gpu.begin(&g.upload_rec)
		g.uploading = true
	}
	return &g.upload_rec
}

// Submits g.upload_rec if upload_begin began it, noting its point on g.use
// and on u, the Use the textures it initialized are retired against, and
// retires the staging slab its copies read against that point.
@(private)
upload_submit :: proc(g: ^GPU, u: ^Use) {
	if g.uploading {
		g.uploading = false
		pt := gpu.submit(&g.upload_rec)
		use_note_point(&g.use, pt)
		use_note_point(u, pt)
		if g.upload_slab != 0 {
			copies := Use{point = pt}
			retire_slab(g, g.upload_slab, &copies)
			g.upload_slab = 0
		}
	}
}

// ---- job slab allocation & packing ------------------------------------------------------

@(private = "file")
acquire_slab :: proc(g: ^GPU, slabs: ^[dynamic]Job_Slab, needed: u32, min_cap := u32(64 << 10)) -> (idx: int, ok: bool) {
	chosen := -1
	for &s, i in slabs^ {
		if use_done(g, &s.use) {
			chosen = i
			break
		}
	}
	if chosen < 0 {
		append(slabs, Job_Slab{})
		chosen = len(slabs^) - 1
	}

	s := &slabs[chosen]
	if needed > s.capacity || s.slab == 0 {
		cap_bytes := max(needed, s.capacity * 2, min_cap)
		if s.slab != 0 {
			gpu.slab_destroy(g.device, s.slab)
			s.slab, s.gpu_ptr, s.capacity = 0, 0, 0
		}
		made, err := gpu.slab_create(g.device, .Cpu_Write, int(cap_bytes))
		if err != .None {
			return -1, false
		}
		s.slab = made
		s.gpu_ptr = gpu.slab_gpu(g.device, made)
		s.capacity = cap_bytes
	}
	s.use.point = 0
	clear(&s.use.recs)
	return chosen, true
}

@(private = "file")
mirror_draws_slice :: #force_inline proc "contextless" (job: ^Job, r: Draw_Range) -> []Prepared_Draw {
	return job.draws[r.first:][:r.count]
}

@(private = "file")
is_external :: #force_inline proc "contextless" (textures: ^o3d.Textures, id: o3d.Texture_Id) -> bool {
	tex, ok := o3d.texture_get(textures, id)
	return ok && tex.external
}

@(private = "file")
build_post_chain :: proc(job: ^Job, scene: ^o3d.Scene, width, height: u32, focus: o3d.Focus) {
	clear(&job.post_steps)
	clear(&job.post_blocks)
	job.light_patch_n = 0

	append_block :: proc(job: ^Job, blk: ^o3d.Post_Block, reads_live_light: bool) -> u32 {
		off := u32(len(job.post_blocks) * size_of(o3d.Post_Block))
		if reads_live_light {
			assert(job.light_patch_n < len(job.light_patches))
			job.light_patches[job.light_patch_n] = off + u32(offset_of(o3d.Post_Block, maps)) + u32(o3d.Pass_Map.Light) * size_of(o3d.Gpu_Texture)
			job.light_patch_n += 1
		}
		append(&job.post_blocks, blk^)
		return off
	}
	push_step :: proc(job: ^Job, pass: o3d.Pass, target: gpu.Texture, size: [2]u32, blk: ^o3d.Post_Block, reads_live_light := false) {
		off := append_block(job, blk, reads_live_light)
		append(&job.post_steps, Post_Step{pass = pass, target = target, size = size, block_off = off})
	}

	live_light := !job.motion
	light_src := gpu.Texture(0)

	if job.motion {
		mc := o3d.motion_chain(int(width), int(height), o3d.motion_params(scene.camera, int(height)))
		tiles := [2]u32{u32(mc.tiles_w), u32(mc.tiles_h)}
		mb := mc.block
		mb.maps[.Velocity] = o3d.Gpu_Texture(job.velocity_map)
		push_step(job, .Motion_Rows, job.motion_maps.rows, {tiles.x, height}, &mb)
		mb.maps[.Motion] = o3d.Gpu_Texture(job.motion_maps.rows)
		push_step(job, .Motion_Tiles, job.motion_maps.tiles, tiles, &mb)
		mb.maps[.Motion] = o3d.Gpu_Texture(job.motion_maps.tiles)
		push_step(job, .Motion_Around, job.motion_maps.around, tiles, &mb)
		mb.maps[.Nearness] = o3d.Gpu_Texture(job.nearness_map)
		mb.maps[.Motion] = o3d.Gpu_Texture(job.motion_maps.around)
		push_step(job, .Motion_Gather, job.blurred, {width, height}, &mb, reads_live_light = true)
		light_src = job.blurred
	}

	bloom_tex: gpu.Texture
	bloom_gain: f32
	if job.bloom_on {
		c := job.bloom
		bloom_gain = c.gain
		steps: [o3d.BLOOM_MAX_LEVELS + 2]o3d.Bloom_Step
		n := o3d.bloom_steps(c, int(width), int(height), &steps)
		for &st in steps[:n] {
			dst_tex := job.bloom_across if st.dst == -1 else job.bloom_levels[st.dst]
			if st.src == -2 {
				st.block.maps[.Light] = o3d.Gpu_Texture(light_src)
				push_step(job, st.pass, dst_tex, {u32(st.width), u32(st.height)}, &st.block, reads_live_light = live_light)
			} else {
				src_tex := job.bloom_across if st.src == -1 else job.bloom_levels[st.src]
				st.block.maps[.Bloom] = o3d.Gpu_Texture(src_tex)
				push_step(job, st.pass, dst_tex, {u32(st.width), u32(st.height)}, &st.block)
			}
		}
		bloom_tex = job.bloom_levels[c.levels - 1]
	}

	if job.focus {
		fc := o3d.focus_chain(int(width), int(height), focus, scene.camera, scene.tone_mapping, scene.tone_mapping_exposure, bloom_gain)
		tile_size := [2]u32{u32(fc.tiles_w), u32(fc.tiles_h)}
		half_size := [2]u32{u32(fc.half_w), u32(fc.half_h)}
		fb := fc.block
		fb.maps[.Depth] = o3d.Gpu_Texture(job.depth_map)
		push_step(job, .Focus_Rows, job.focus_tables[0], {tile_size.x, height}, &fb)
		fb.maps[.Tiles] = o3d.Gpu_Texture(job.focus_tables[0])
		push_step(job, .Focus_Tiles, job.focus_tables[1], tile_size, &fb)
		fb.maps[.Tiles] = o3d.Gpu_Texture(job.focus_tables[1])
		push_step(job, .Focus_Near, job.focus_tables[2], tile_size, &fb)
		fb.maps[.Light] = o3d.Gpu_Texture(light_src)
		push_step(job, .Focus_Half, job.focus_tables[3], half_size, &fb, reads_live_light = live_light)

		fb.maps[.Bloom] = o3d.Gpu_Texture(bloom_tex)
		fb.maps[.Tiles] = o3d.Gpu_Texture(job.focus_tables[2])
		fb.maps[.Half] = o3d.Gpu_Texture(job.focus_tables[3])
		fb.maps[.Half_Keys] = o3d.Gpu_Texture(job.focus_tables[4])
		job.final_pass = .Focus_Gather
		job.final_block_off = append_block(job, &fb, live_light)
	} else {
		ob := o3d.post_output_block(int(width), int(height), scene.tone_mapping, scene.tone_mapping_exposure, bloom_gain)
		ob.maps[.Light] = o3d.Gpu_Texture(light_src)
		ob.maps[.Bloom] = o3d.Gpu_Texture(bloom_tex)
		job.final_pass = .Output
		job.final_block_off = append_block(job, &ob, live_light)
	}
}

@(private = "file")
pack_job_slab :: proc(g: ^GPU, job: ^Job, scene: ^o3d.Scene, geos: ^o3d.Geometries, shaders: ^o3d.Shaders, textures: ^o3d.Textures, width, height: u32, ns: int, env: o3d.Shading_Environment, bg_tex: o3d.Texture_Id, shadow_frames: ^[o3d.MAX_SHADOWS]o3d.Frame_Block, mirror_frame: ^o3d.Frame_Block, bg_block: ^o3d.Background_Block, far_block: ^o3d.Far_Block, focus: o3d.Focus) -> bool {
	align16 :: proc "contextless" (v: u32) -> u32 {
		return (v + 15) & ~u32(15)
	}

	build_post_chain(job, scene, width, height, focus)

	dyn_verts_sz := u32(len(job.expanded.vertices) * size_of(o3d.Vertex))
	dyn_indices_sz := u32(len(job.expanded.indices) * size_of(u32))
	sprite_sz := u32(len(job.expanded.sprite_rows) * size_of(o3d.Sprite_Row))
	joints_sz := u32(len(job.joint_table) * size_of(o3d.Mat4))
	rows_sz := u32(job.expanded.row_count * size_of(o3d.Instance_Row))
	mats_sz := u32(len(scene.draws) * size_of(o3d.Material_Block))
	params_sz := u32(len(scene.param_bytes))
	shadow_frame_stride := align16(size_of(o3d.Frame_Block))
	shadow_frames_sz := u32(ns) * shadow_frame_stride
	custom_tex_sz: u32
	for &m, i in job.materials[:len(scene.draws)] {
		if m.shader == 0 {
			continue
		}
		op, has_op := o3d.scene_draw_opened_params(scene, i)
		if !o3d.shader_draw_valid(shaders, m.shader, m.params, len(scene.param_bytes), op, has_op) {
			continue
		}
		sh := o3d.shader_get(shaders, m.shader)
		nt := u32(max(len(sh.textures), 1))
		custom_tex_sz += align16(nt * size_of(o3d.Gpu_Texture))
	}
	posts_sz := u32(len(job.post_blocks) * size_of(o3d.Post_Block))

	shadow_draws_total := 0
	for si in 0 ..< ns {
		shadow_draws_total += len(job.casters[si])
	}
	velocity_draws_n := len(job.depth_draws) if job.depth else 0
	mirror_draws_n := len(job.mirror_order) if job.reflect else 0
	main_draws_n := len(job.order)
	draw_blocks_total := shadow_draws_total + velocity_draws_n + mirror_draws_n + main_draws_n

	total: u32
	off_dyn_verts := total; total += align16(dyn_verts_sz)
	off_dyn_indices := total; total += align16(dyn_indices_sz)
	off_sprites := total; total += align16(sprite_sz)
	off_joints := total; total += align16(joints_sz)
	off_rows := total; total += align16(rows_sz)
	off_mats := total; total += align16(mats_sz)
	off_params := total; total += align16(params_sz)
	off_custom_tex := total; total += custom_tex_sz
	off_frame := total; total += align16(size_of(o3d.Frame_Block))
	off_shadow_frames := total; total += shadow_frames_sz
	off_mirror_frame := total; if job.reflect { total += align16(size_of(o3d.Frame_Block)) }
	off_bg := total; if job.background != 0 { total += align16(size_of(o3d.Background_Block)) }
	off_far := total; if job.depth { total += align16(size_of(o3d.Far_Block)) }
	off_draws := total; total += u32(draw_blocks_total) * align16(size_of(o3d.Draw_Block))
	off_posts := total; total += align16(posts_sz)

	if total == 0 {
		total = 16
	}
	chosen, acquired := acquire_slab(g, &job.slabs, total)
	if !acquired {
		return false
	}
	job.active_slab = chosen

	slab := &job.slabs[job.active_slab]
	cpu := gpu.slab_cpu(g.device, slab.slab)

	job.dyn_verts_off = off_dyn_verts
	job.has_dyn_verts = dyn_verts_sz > 0
	if job.has_dyn_verts {
		mem.copy(&cpu[off_dyn_verts], raw_data(job.expanded.vertices[:]), int(dyn_verts_sz))
	}
	job.dyn_indices_off = off_dyn_indices
	job.has_dyn_indices = dyn_indices_sz > 0
	if job.has_dyn_indices {
		mem.copy(&cpu[off_dyn_indices], raw_data(job.expanded.indices[:]), int(dyn_indices_sz))
	}
	job.sprite_rows_off = off_sprites
	job.has_sprites = sprite_sz > 0
	if job.has_sprites {
		mem.copy(&cpu[off_sprites], raw_data(job.expanded.sprite_rows[:]), int(sprite_sz))
	}
	job.joints_off = off_joints
	job.has_joints = joints_sz > 0
	if job.has_joints {
		mem.copy(&cpu[off_joints], raw_data(job.joint_table[:]), int(joints_sz))
	}
	job.rows_off = off_rows
	job.has_rows = rows_sz > 0
	if job.has_rows {
		mem.copy(&cpu[off_rows], raw_data(job.expanded.rows[:job.expanded.row_count]), int(rows_sz))
	}
	job.materials_off = off_mats
	if mats_sz > 0 {
		mem.copy(&cpu[off_mats], raw_data(job.material_blocks[:len(scene.draws)]), int(mats_sz))
	}
	if params_sz > 0 {
		mem.copy(&cpu[off_params], raw_data(scene.param_bytes[:]), int(params_sz))
	}

	mem.copy(&cpu[off_frame], &job.camera_block, size_of(o3d.Frame_Block))
	job.frame_off = off_frame
	for si in 0 ..< ns {
		mem.copy(&cpu[off_shadow_frames + u32(si) * shadow_frame_stride], &shadow_frames[si], size_of(o3d.Frame_Block))
	}
	if job.reflect {
		mem.copy(&cpu[off_mirror_frame], mirror_frame, size_of(o3d.Frame_Block))
		job.mirror_frame_off = off_mirror_frame
	}
	job.has_bg = job.background != 0
	if job.has_bg {
		mem.copy(&cpu[off_bg], bg_block, size_of(o3d.Background_Block))
		job.bg_off = off_bg
	}
	job.has_depth_pass = job.depth
	if job.depth {
		mem.copy(&cpu[off_far], far_block, size_of(o3d.Far_Block))
		job.far_off = off_far
	}
	if posts_sz > 0 {
		#assert(size_of(o3d.Post_Block) % 16 == 0)
		mem.copy(&cpu[off_posts], raw_data(job.post_blocks[:]), int(posts_sz))
	}
	job.post_blocks_off = off_posts
	for k in 0 ..< job.light_patch_n {
		job.light_patches[k] += off_posts
	}

	// Pack per-draw custom texture tables and record offsets for external
	// texture handles so callers can bind externals up to `record()`.
	clear(&job.ext_patches)
	o3d.table_grow_non_zero(&job.custom_tex_offs, len(scene.draws))
	tex_at := off_custom_tex
	for &m, i in job.materials[:len(scene.draws)] {
		if m.shader == 0 {
			if textures != nil {
				for tid, slot in o3d.material_map_ids(&m) {
					if is_external(textures, tid) {
						off := off_mats + u32(i) * size_of(o3d.Material_Block) + u32(offset_of(o3d.Material_Block, maps)) + u32(slot) * size_of(o3d.Gpu_Texture)
						append(&job.ext_patches, External_Patch{offset = off, id = tid})
					}
				}
			}
			continue
		}
		op, has_op := o3d.scene_draw_opened_params(scene, i)
		if !o3d.shader_draw_valid(shaders, m.shader, m.params, len(scene.param_bytes), op, has_op) {
			continue
		}
		sh := o3d.shader_get(shaders, m.shader)
		nt := max(len(sh.textures), 1)
		job.custom_tex_offs[i] = tex_at
		dst := ([^]o3d.Gpu_Texture)(&cpu[tex_at])
		for slot in 0 ..< nt {
			tid := m.shader_maps[slot] if slot < len(sh.textures) else o3d.Texture_Id(0)
			dst[slot] = tex_handle(g, tid)
			if tid != 0 && textures != nil && is_external(textures, tid) {
				append(&job.ext_patches, External_Patch{offset = tex_at + u32(slot) * size_of(o3d.Gpu_Texture), id = tid})
			}
		}
		tex_at += align16(u32(nt * size_of(o3d.Gpu_Texture)))
	}
	if textures != nil {
		if is_external(textures, env.radiance) {
			append(&job.ext_patches, External_Patch{offset = off_frame + u32(offset_of(o3d.Frame_Block, env_radiance)), id = env.radiance})
			if job.reflect {
				append(&job.ext_patches, External_Patch{offset = off_mirror_frame + u32(offset_of(o3d.Frame_Block, env_radiance)), id = env.radiance})
			}
		}
		if is_external(textures, env.irradiance) {
			append(&job.ext_patches, External_Patch{offset = off_frame + u32(offset_of(o3d.Frame_Block, env_irradiance)), id = env.irradiance})
			if job.reflect {
				append(&job.ext_patches, External_Patch{offset = off_mirror_frame + u32(offset_of(o3d.Frame_Block, env_irradiance)), id = env.irradiance})
			}
		}
		if bg_tex != 0 && is_external(textures, bg_tex) {
			append(&job.ext_patches, External_Patch{offset = off_bg + u32(offset_of(o3d.Background_Block, background_map)), id = bg_tex})
		}
	}

	// Build flat Prepared_Draw table, compiling pipelines once per (id, side, blend, targets).
	clear(&job.draws)
	if cap(job.draws) < draw_blocks_total {
		reserve(&job.draws, max(draw_blocks_total, cap(job.draws) * 2))
	}
	stride_db := align16(size_of(o3d.Draw_Block))
	db_at := off_draws

	custom_params_offs :: #force_inline proc "contextless" (scene: ^o3d.Scene, sh: ^o3d.Shader, off_params: u32, di: int, m: ^o3d.Shading_Material) -> (p_off, po_off: u64) {
		if sh.params_size == 0 {
			return 0, 0
		}
		p_off = u64(off_params + m.params.offset)
		op, has_op := o3d.scene_draw_opened_params(scene, di)
		po_off = u64(off_params + op.offset) if has_op else p_off
		return
	}

	emit_draw :: proc(job: ^Job, cpu: []u8, db_at: ^u32, stride: u32, di: int, geo_id: o3d.Geometry_Id, geo: o3d.Geometry, pipe: gpu.Graphics_Pipeline, frame_off: u32, block: ^o3d.Draw_Block, is_custom: bool, params_off, params_opened_off, custom_tex_off: u64) -> bool {
		if pipe == 0 {
			return false
		}
		dyn := geo_id >= o3d.DYNAMIC_GEO_BIT
		if dyn && (!job.has_dyn_verts || !job.has_dyn_indices) {
			return false
		}
		mem.copy(&cpu[db_at^], block, size_of(o3d.Draw_Block))
		draw_off := u64(db_at^)
		db_at^ += stride

		append(&job.draws, Prepared_Draw{
			pipe              = pipe,
			vert_off          = u64(geo.first_vertex) * size_of(o3d.Vertex),
			skin_off          = u64(geo.first_skin) * size_of(o3d.Skin_Vertex) if !dyn && geo.skinned else 0,
			draw_off          = draw_off,
			mat_off           = u64(job.materials_off + u32(di) * size_of(o3d.Material_Block)),
			frame_off         = u64(frame_off),
			params_off        = params_off,
			params_opened_off = params_opened_off,
			custom_tex_off    = custom_tex_off,
			index_off         = u64(geo.first_index) * size_of(u32),
			index_count       = geo.index_count,
			instances         = job.expanded.draw_rows[di].count,
			dyn               = dyn,
			has_skin          = !dyn && geo.skinned,
			is_custom         = is_custom,
		})
		return true
	}

	for si in 0 ..< ns {
		first := len(job.draws)
		sf_off := off_shadow_frames + u32(si) * shadow_frame_stride
		for di in job.casters[si] {
			m := &job.materials[di]
			if o3d.alpha_masked_out(m) {
				continue
			}
			d := &scene.draws[di]
			geo, has_geo := o3d.geometry_get_any(geos, &job.expanded, d.geometry)
			if !has_geo {
				continue
			}
			db: o3d.Draw_Block = ---
			o3d.draw_block(&db, job.shadows[si].view_proj, geo, o3d.scene_draw_morphs(scene, di), job.joint_bases[di], job.expanded.draw_rows[di], d.material.projection == .Object)
			if m.shader != 0 {
				sh := o3d.shader_get(shaders, m.shader)
				if sh.has_position {
					p := shader_pipeline(g, shaders, m.shader, .Shadow, job.skinned_draws[di], d.material.side, .Opaque, .Shadow)
					p_off, po_off := custom_params_offs(scene, sh, off_params, di, m)
					emit_draw(job, cpu, &db_at, stride_db, di, d.geometry, geo, p, sf_off, &db, true, p_off, po_off, u64(job.custom_tex_offs[di]))
					continue
				}
			}
			p := program_pipeline(g, job.shadow_ids[di], d.material.side, .Opaque, .Shadow)
			emit_draw(job, cpu, &db_at, stride_db, di, d.geometry, geo, p, sf_off, &db, false, 0, 0, 0)
		}
		job.shadow_ranges[si] = {first, len(job.draws) - first}
	}

	if job.depth {
		first := len(job.draws)
		for di in job.depth_draws {
			m := &job.materials[di]
			if o3d.alpha_masked_out(m) {
				continue
			}
			d := &scene.draws[di]
			geo, has_geo := o3d.geometry_get_any(geos, &job.expanded, d.geometry)
			if !has_geo {
				continue
			}
			weights := o3d.scene_draw_morphs(scene, di)
			db: o3d.Draw_Block = ---
			o3d.draw_block(&db, job.camera_block.view_proj, geo, weights, job.joint_bases[di], job.expanded.draw_rows[di], d.material.projection == .Object)
			opened_weights := o3d.scene_draw_opened_morphs(scene, di)
			o3d.draw_block_opened(&db, job.opened_view_proj, geo, opened_weights if opened_weights != nil else weights)
			if m.shader != 0 {
				sh := o3d.shader_get(shaders, m.shader)
				if sh.has_position {
					p := shader_pipeline(g, shaders, m.shader, .Velocity, job.skinned_draws[di], d.material.side, .Opaque, .Velocity)
					p_off, po_off := custom_params_offs(scene, sh, off_params, di, m)
					emit_draw(job, cpu, &db_at, stride_db, di, d.geometry, geo, p, off_frame, &db, true, p_off, po_off, u64(job.custom_tex_offs[di]))
					continue
				}
			}
			p := program_pipeline(g, job.velocity_ids[di], d.material.side, .Opaque, .Velocity)
			emit_draw(job, cpu, &db_at, stride_db, di, d.geometry, geo, p, off_frame, &db, false, 0, 0, 0)
		}
		job.velocity_range = {first, len(job.draws) - first}
	} else {
		job.velocity_range = {}
	}

	if job.reflect {
		first := len(job.draws)
		for di in job.mirror_order {
			m := &job.materials[di]
			d := &scene.draws[di]
			geo, has_geo := o3d.geometry_get_any(geos, &job.expanded, d.geometry)
			if !has_geo {
				continue
			}
			db: o3d.Draw_Block = ---
			o3d.draw_block(&db, mirror_frame.view_proj, geo, o3d.scene_draw_morphs(scene, di), job.joint_bases[di], job.expanded.draw_rows[di], d.material.projection == .Object)
			if m.shader != 0 {
				sh := o3d.shader_get(shaders, m.shader)
				blend := o3d.blend_of(m)
				db.instance.z = 0 if o3d.replaces(blend) else 1
				p := shader_pipeline(g, shaders, m.shader, .Mirror, job.skinned_draws[di], d.material.side, blend, .Mirror)
				p_off, po_off := custom_params_offs(scene, sh, off_params, di, m)
				emit_draw(job, cpu, &db_at, stride_db, di, d.geometry, geo, p, off_mirror_frame, &db, true, p_off, po_off, u64(job.custom_tex_offs[di]))
				continue
			}
			id := job.mirror_ids[di]
			if id < 0 {
				continue
			}
			targets := Targets.Mirror_No_Runs if g.programs.list[id].key.entry == .Sprite else Targets.Mirror
			p := program_pipeline(g, id, d.material.side, o3d.blend_of(m), targets)
			emit_draw(job, cpu, &db_at, stride_db, di, d.geometry, geo, p, off_mirror_frame, &db, false, 0, 0, 0)
		}
		job.mirror_range = {first, len(job.draws) - first}
	} else {
		job.mirror_range = {}
	}

	{
		first := len(job.draws)
		job.snapshot_draws = 0
		for di, oi in job.order {
			m := &job.materials[di]
			d := &scene.draws[di]
			geo, has_geo := o3d.geometry_get_any(geos, &job.expanded, d.geometry)
			if !has_geo {
				continue
			}
			db: o3d.Draw_Block = ---
			o3d.draw_block(&db, job.camera_block.view_proj, geo, o3d.scene_draw_morphs(scene, di), job.joint_bases[di], job.expanded.draw_rows[di], d.material.projection == .Object)
			ok := false
			if m.shader != 0 {
				sh := o3d.shader_get(shaders, m.shader)
				blend := o3d.blend_of(m)
				db.instance.z = 0 if o3d.replaces(blend) else 1
				p := shader_pipeline(g, shaders, m.shader, .Main, job.skinned_draws[di], d.material.side, blend, .Light)
				p_off, po_off := custom_params_offs(scene, sh, off_params, di, m)
				ok = emit_draw(job, cpu, &db_at, stride_db, di, d.geometry, geo, p, off_frame, &db, true, p_off, po_off, u64(job.custom_tex_offs[di]))
			} else if job.program_ids[di] >= 0 {
				p := program_pipeline(g, job.program_ids[di], d.material.side, o3d.blend_of(m), .Light)
				ok = emit_draw(job, cpu, &db_at, stride_db, di, d.geometry, geo, p, off_frame, &db, false, 0, 0, 0)
			}
			if ok && oi < job.snapshot {
				job.snapshot_draws += 1
			}
		}
		job.main_range = {first, len(job.draws) - first}
	}

	return true
}

@(private = "file")
tex_handle :: #force_inline proc "contextless" (g: ^GPU, id: o3d.Texture_Id) -> o3d.Gpu_Texture {
	if id == 0 {
		return o3d.Gpu_Texture(g.dummy_white)
	}
	if int(id) <= len(g.textures) && g.textures[id - 1] != 0 {
		return o3d.Gpu_Texture(g.textures[id - 1])
	}
	if int(id) <= len(g.externals) {
		ext := g.externals[id - 1]
		if ext.texture != 0 && ext.generation == g.mirrored.textures {
			return o3d.Gpu_Texture(ext.texture)
		}
	}
	return o3d.Gpu_Texture(g.dummy_white)
}

@(private = "file")
fill_frame_handles :: proc "contextless" (g: ^GPU, job: ^Job, out: ^o3d.Frame_Block, env: o3d.Shading_Environment, shadows: int, mirrored: bool) {
	out.env_radiance = tex_handle(g, env.radiance)
	out.env_irradiance = tex_handle(g, env.irradiance)
	for i in 0 ..< shadows {
		out.shadow_maps[i] = o3d.Gpu_Texture(job.shadow_maps[i])
	}
	for i in shadows ..< o3d.MAX_SHADOWS {
		out.shadow_maps[i] = o3d.Gpu_Texture(g.dummy_white)
	}
	out.scene_depth = o3d.Gpu_Texture(job.depth_map) if job.depth else 0
	if !mirrored && job.snapshot < len(job.order) {
		out.snapshot = o3d.Gpu_Texture(job.snapshot_tex)
	} else {
		out.snapshot = o3d.Gpu_Texture(g.dummy_frame)
	}
	if !mirrored && job.reflect {
		out.reflection = o3d.Gpu_Texture(job.reflection_tex)
		out.reflection_runs = o3d.Gpu_Texture(job.runs_tex)
	} else {
		out.reflection = o3d.Gpu_Texture(g.dummy_frame)
		out.reflection_runs = o3d.Gpu_Texture(g.dummy_frame)
	}
	out.map_sampler = o3d.SAMPLER_MAP
	out.env_sampler = o3d.SAMPLER_ENV
	out.nearest_sampler = o3d.SAMPLER_NEAREST
	out.frame_sampler = o3d.SAMPLER_FRAME
}

// ---- render pass recording helpers ------------------------------------------------------

@(private = "file")
fullscreen_draw :: proc(rec: ^gpu.Recorder, pipe: gpu.Graphics_Pipeline, color: gpu.Color_Target, w, h: u32, push: ^$T) {
	gpu.pass_begin(rec, {colors = {color, {}, {}, {}}})
	gpu.viewport(rec, {0, 0, i32(w), i32(h)})
	gpu.scissor(rec, {0, 0, i32(w), i32(h)})
	gpu.draw(rec, pipe, push, 3)
	gpu.pass_end(rec)
}

// Frame maps' chains, one per source in `srcs` (`w x h`), built in one
// compute encoder: level 0 of each copied from its source, into
// `copy_into[i]` (the map itself) where the source has its format, else
// converted in compute (the runs); then each level up, `levels` deep, a
// linear tap at its texels' centres in the level below, each written and
// read through its level's view in `views`.
@(private = "file")
frame_chain :: proc(g: ^GPU, rec: ^gpu.Recorder, srcs, copy_into: []gpu.Texture, views: [][o3d.MAX_MIPS]gpu.Texture, levels, w, h: u32) {
	gx, gy := groups(w, h)
	for src, i in srcs {
		if copy_into[i] != 0 {
			gpu.copy_texture_to_texture(rec, src, copy_into[i], {width = w, height = h}, {width = w, height = h})
		} else {
			gpu.dispatch(rec, g.frame_copy_pipe, &Frame_Copy_Push{src = o3d.Gpu_Texture(src), dst = o3d.Gpu_Image(views[i][0]), w = w, h = h}, gx, gy)
		}
	}
	mw, mh := w, h
	for l in u32(1) ..< levels {
		gpu.barrier(rec, {.Compute, .Copy} if l == 1 else {.Compute}, {.Compute})
		mw, mh = max(mw >> 1, 1), max(mh >> 1, 1)
		gx, gy = groups(mw, mh)
		for _, i in srcs {
			push := Mip_Push {
				src   = o3d.Gpu_Texture(views[i][l - 1]),
				smp   = o3d.SAMPLER_FRAME,
				dst   = o3d.Gpu_Image(views[i][l]),
				inv_w = 1.0 / f32(mw),
				inv_h = 1.0 / f32(mh),
				w     = mw,
				h     = mh,
			}
			gpu.dispatch(rec, g.mip_pipe, &push, gx, gy)
		}
	}
}

@(private = "file")
emit_prepared_draws :: #force_inline proc(job: ^Job, rec: ^gpu.Recorder, draws: []Prepared_Draw, b: ^Draw_Bases) {
	sprites_ptr := u64(b.slab + gpu.Gpu_Ptr(job.sprite_rows_off)) if job.has_sprites else 0
	joints_ptr := u64(b.slab + gpu.Gpu_Ptr(job.joints_off)) if job.has_joints else 0
	rows_ptr := u64(b.slab + gpu.Gpu_Ptr(job.rows_off)) if job.has_rows else 0
	for &dr in draws {
		v_base := b.verts_dyn if dr.dyn else b.verts_static
		i_base := b.indices_dyn if dr.dyn else b.indices_static
		if v_base == 0 || i_base == 0 {
			continue
		}
		skin_ptr := u64(b.skin + gpu.Gpu_Ptr(dr.skin_off)) if dr.has_skin && b.skin != 0 else 0
		push := o3d.Push {
			verts           = u64(v_base + gpu.Gpu_Ptr(dr.vert_off)),
			skin            = skin_ptr,
			deltas          = u64(b.deltas),
			joints          = joints_ptr,
			rows            = rows_ptr,
			draw            = u64(b.slab + gpu.Gpu_Ptr(dr.draw_off)),
			material        = 0 if dr.is_custom else u64(b.slab + gpu.Gpu_Ptr(dr.mat_off)),
			frame           = u64(b.slab + gpu.Gpu_Ptr(dr.frame_off)),
			sprites         = sprites_ptr,
			words           = u64(b.words),
			params          = u64(b.slab + gpu.Gpu_Ptr(dr.params_off)) if dr.is_custom else 0,
			params_opened   = u64(b.slab + gpu.Gpu_Ptr(dr.params_opened_off)) if dr.is_custom else 0,
			custom_textures = u64(b.slab + gpu.Gpu_Ptr(dr.custom_tex_off)) if dr.is_custom else 0,
		}
		gpu.draw_indexed(rec, dr.pipe, &push, i_base + gpu.Gpu_Ptr(dr.index_off), .U32, dr.index_count, dr.instances)
	}
}

@(private = "file")
draw_shadow_pass :: proc(job: ^Job, rec: ^gpu.Recorder, si: int, b: ^Draw_Bases) {
	size := job.shadow_sizes[si]
	gpu.pass_begin(rec, {
		colors = {{texture = job.shadow_maps[si], load = .Clear, store = .Store}, {}, {}, {}},
		depth  = {texture = job.shadow_depths[si], load = .Clear, store = .Dont_Care},
	})
	gpu.viewport(rec, {0, 0, i32(size), i32(size)})
	gpu.scissor(rec, {0, 0, i32(size), i32(size)})
	defer gpu.pass_end(rec)

	r := job.shadow_ranges[si]
	emit_prepared_draws(job, rec, job.draws[r.first:][:r.count], b)
}

@(private = "file")
draw_velocity_pass :: proc(g: ^GPU, job: ^Job, rec: ^gpu.Recorder, w, h: u32, b: ^Draw_Bases) {
	gpu.pass_begin(rec, {
		colors = {
			{texture = job.depth_map, load = .Clear, store = .Store},
			{texture = job.velocity_map, load = .Clear, store = .Store},
			{texture = job.nearness_map, load = .Clear, store = .Store, clear = {o3d.MOTION_FAR, 0, 0, 0}},
			{},
		},
		depth = {texture = job.depth_buffer, load = .Clear, store = .Dont_Care},
	})
	gpu.viewport(rec, {0, 0, i32(w), i32(h)})
	gpu.scissor(rec, {0, 0, i32(w), i32(h)})
	defer gpu.pass_end(rec)

	gpu.draw(rec, g.velocity_far_pipe, &o3d.Pass_Push{block = u64(b.slab + gpu.Gpu_Ptr(job.far_off))}, 3)
	r := job.velocity_range
	emit_prepared_draws(job, rec, job.draws[r.first:][:r.count], b)
}

@(private = "file")
light_pass :: proc(g: ^GPU, job: ^Job, rec: ^gpu.Recorder, w, h: u32, clear_color: [4]f32, background: bool, draws: []Prepared_Draw, mirrored: bool, b: ^Draw_Bases, store := false, load := false) {
	c0 := gpu.Color_Target {
		texture = g.color,
		load    = .Load if load else .Clear,
		store   = .Store if store else .Dont_Care,
		clear   = clear_color,
		resolve = g.resolved,
	}
	c1: gpu.Color_Target
	if mirrored {
		c1 = {
			texture = g.runs_target,
			load    = .Clear,
			store   = .Dont_Care,
			resolve = g.runs_resolved,
		}
	}
	depth := gpu.Depth_Target {
		texture = g.depth_tex,
		load    = .Load if load else .Clear,
		store   = .Store if store else .Dont_Care,
	}
	gpu.pass_begin(rec, {colors = {c0, c1, {}, {}}, depth = depth})
	gpu.viewport(rec, {0, 0, i32(w), i32(h)})
	gpu.scissor(rec, {0, 0, i32(w), i32(h)})
	defer gpu.pass_end(rec)

	if background && !load && job.has_bg {
		gpu.draw(rec, g.bg_pipeline, &o3d.Pass_Push{block = u64(b.slab + gpu.Gpu_Ptr(job.bg_off))}, 3)
	}

	emit_prepared_draws(job, rec, draws, b)
}

// ---- offscreen job target pools (retired against the job's tracked uses) ---------

// New maps are initialized in rec, or in the upload recorder when rec is nil
// (from prepare).
@(private = "file")
ensure_motion_maps :: proc(g: ^GPU, rec: ^gpu.Recorder, m: ^Motion_Maps, u: ^Use, w, h, tile: u32, tiles: [2]u32) -> bool {
	if m.size == {w, h, tile} && m.tiles != 0 {
		return true
	}
	for tex in ([]gpu.Texture{m.rows, m.tiles, m.around}) {
		retire_texture(g, tex, u)
	}
	m^ = {}

	next: [3]gpu.Texture
	targets := [3]^gpu.Texture{&m.rows, &m.tiles, &m.around}
	for k in 0 ..< 3 {
		th := h if k == 0 else tiles.y
		tex, err := gpu.texture_create(g.device, {width = tiles.x, height = th, format = VELOCITY_FORMAT, usage = {.Color_Target, .Sampled}})
		if err != .None {
			for t in next[:k] {
				gpu.texture_destroy(g.device, t)
			}
			return false
		}
		next[k] = tex
	}
	for ptr, k in targets {
		ptr^ = next[k]
		gpu.texture_init(rec if rec != nil else upload_begin(g), next[k])
	}
	m.size = {w, h, tile}
	return true
}

@(private)
ensure_shadow :: proc(g: ^GPU, job: ^Job, idx: int, size: u32) -> bool {
	if job.shadow_sizes[idx] == size && job.shadow_maps[idx] != 0 {
		return true
	}
	release_shadow_slot(g, job, idx)
	m, merr := gpu.texture_create(g.device, {width = size, height = size, format = SHADOW_FORMAT, usage = {.Color_Target, .Sampled}})
	d, derr := gpu.texture_create(g.device, {width = size, height = size, format = DEPTH_FORMAT, usage = {.Depth_Target}})
	if merr != .None || derr != .None {
		if m != 0 do gpu.texture_destroy(g.device, m)
		if d != 0 do gpu.texture_destroy(g.device, d)
		return false
	}
	job.shadow_maps[idx], job.shadow_depths[idx], job.shadow_sizes[idx] = m, d, size
	inits(g, m, d)
	return true
}

@(private = "file")
release_shadow_slot :: proc(g: ^GPU, job: ^Job, idx: int) {
	retire_texture(g, job.shadow_maps[idx], &job.use)
	retire_texture(g, job.shadow_depths[idx], &job.use)
	job.shadow_maps[idx], job.shadow_depths[idx], job.shadow_sizes[idx] = 0, 0, 0
}

@(private)
ensure_depth :: proc(g: ^GPU, job: ^Job, w, h: u32) -> bool {
	if job.depth_size == {w, h} && job.depth_map != 0 {
		return true
	}
	release_depth(g, job)
	m, merr := gpu.texture_create(g.device, {width = w, height = h, format = SHADOW_FORMAT, usage = {.Color_Target, .Sampled}})
	d, derr := gpu.texture_create(g.device, {width = w, height = h, format = DEPTH_FORMAT, usage = {.Depth_Target}})
	if merr != .None || derr != .None {
		if m != 0 do gpu.texture_destroy(g.device, m)
		if d != 0 do gpu.texture_destroy(g.device, d)
		return false
	}
	job.depth_map, job.depth_buffer, job.depth_size = m, d, {w, h}
	inits(g, m, d)
	return true
}

@(private)
ensure_motion :: proc(g: ^GPU, job: ^Job, w, h: u32, motion: bool, cam: o3d.Camera) -> bool {
	mc := o3d.motion_chain(int(w), int(h), o3d.motion_params(cam, int(h)))
	tile := u32(mc.tile)
	tiles := [2]u32{u32(mc.tiles_w), u32(mc.tiles_h)}

	if job.velocity_size != {w, h} || job.velocity_map == 0 {
		release_motion(g, job)
		v, verr := gpu.texture_create(g.device, {width = w, height = h, format = VELOCITY_FORMAT, usage = {.Color_Target, .Sampled}})
		n, nerr := gpu.texture_create(g.device, {width = w, height = h, format = NEARNESS_FORMAT, usage = {.Color_Target, .Sampled}})
		if verr != .None || nerr != .None {
			if v != 0 do gpu.texture_destroy(g.device, v)
			if n != 0 do gpu.texture_destroy(g.device, n)
			return false
		}
		job.velocity_map, job.nearness_map, job.velocity_size = v, n, {w, h}
		inits(g, v, n)
	}
	if !motion {
		return true
	}
	if job.blurred_size != {w, h} || job.blurred == 0 {
		retire_texture(g, job.blurred, &job.use)
		job.blurred, job.blurred_size = 0, {}
		b, berr := gpu.texture_create(g.device, {width = w, height = h, format = LIGHT_FORMAT, usage = {.Color_Target, .Sampled}})
		if berr != .None {
			return false
		}
		job.blurred, job.blurred_size = b, {w, h}
		inits(g, b)
	}
	return ensure_motion_maps(g, nil, &job.motion_maps, &job.use, w, h, tile, tiles)
}

@(private = "file")
release_motion :: proc(g: ^GPU, job: ^Job) {
	for tex in ([]gpu.Texture{job.velocity_map, job.nearness_map, job.blurred, job.motion_maps.rows, job.motion_maps.tiles, job.motion_maps.around}) {
		retire_texture(g, tex, &job.use)
	}
	job.velocity_map, job.nearness_map, job.blurred = 0, 0, 0
	job.velocity_size, job.blurred_size = {}, {}
	job.motion_maps = {}
}

@(private = "file")
release_depth :: proc(g: ^GPU, job: ^Job) {
	retire_texture(g, job.depth_map, &job.use)
	retire_texture(g, job.depth_buffer, &job.use)
	job.depth_map, job.depth_buffer, job.depth_size = 0, 0, {}
	release_motion(g, job)
}

@(private)
ensure_snapshot :: proc(g: ^GPU, job: ^Job, w, h: u32) -> bool {
	if job.snapshot_size == {w, h} && job.snapshot_tex != 0 {
		return true
	}
	release_snapshot(g, job)
	levels := min(gpu.level_count(w, h), o3d.MAX_MIPS)
	tex, views, ok := frame_texture(g, w, h, levels)
	if !ok {
		return false
	}
	job.snapshot_views = views
	job.snapshot_tex, job.snapshot_levels, job.snapshot_size = tex, levels, {w, h}
	inits(g, tex)
	return true
}

// A mipmapped light texture, `levels` deep, built in compute
// (frame_chain), with a view per level: what writes that level and what
// the level above reads.
@(private = "file")
frame_texture :: proc(g: ^GPU, w, h, levels: u32) -> (tex: gpu.Texture, views: [o3d.MAX_MIPS]gpu.Texture, ok: bool) {
	err: gpu.Error
	tex, err = gpu.texture_create(g.device, {width = w, height = h, format = LIGHT_FORMAT, usage = {.Sampled, .Storage}, levels = levels})
	if err != .None {
		return
	}
	for l := u32(0); l < levels; l += 1 {
		views[l], err = gpu.texture_view(g.device, tex, l)
		if err != .None {
			for k := u32(0); k < l; k += 1 {
				gpu.texture_destroy(g.device, views[k])
			}
			gpu.texture_destroy(g.device, tex)
			return 0, {}, false
		}
	}
	return tex, views, true
}

@(private = "file")
release_snapshot :: proc(g: ^GPU, job: ^Job) {
	retire_texture(g, job.snapshot_tex, &job.use, job.snapshot_views[:])
	job.snapshot_views = {}
	job.snapshot_tex, job.snapshot_levels, job.snapshot_size = 0, 0, {}
}

@(private)
ensure_reflection :: proc(g: ^GPU, job: ^Job, w, h, levels: u32) -> bool {
	if job.reflection_size == {w, h, levels} && job.reflection_tex != 0 {
		return true
	}
	release_reflection(g, job)
	tex, views, ok := frame_texture(g, w, h, levels)
	if !ok {
		return false
	}
	runs, runs_views, runs_ok := frame_texture(g, w, h, levels)
	if !runs_ok {
		for v in views do if v != 0 do gpu.texture_destroy(g.device, v)
		gpu.texture_destroy(g.device, tex)
		return false
	}
	job.reflection_tex, job.reflection_views = tex, views
	job.runs_tex, job.runs_views = runs, runs_views
	inits(g, tex, runs)
	job.reflection_size = {w, h, levels}
	return true
}

@(private = "file")
release_reflection :: proc(g: ^GPU, job: ^Job) {
	retire_texture(g, job.reflection_tex, &job.use, job.reflection_views[:])
	retire_texture(g, job.runs_tex, &job.use, job.runs_views[:])
	job.reflection_views, job.runs_views = {}, {}
	job.reflection_tex, job.runs_tex, job.reflection_size = 0, 0, {}
}

@(private)
ensure_bloom :: proc(g: ^GPU, job: ^Job, w, h: u32, levels: int) -> bool {
	if job.bloom_size != {w, h} {
		release_bloom(g, job)
	}
	make_level :: proc(g: ^GPU, w, h: u32, k: int) -> gpu.Texture {
		bw, bh := o3d.bloom_level_size(int(w), int(h), k)
		t, err := gpu.texture_create(g.device, {width = u32(bw), height = u32(bh), format = LIGHT_FORMAT, usage = {.Color_Target, .Sampled}})
		return t if err == .None else 0
	}
	destroy_new :: proc(g: ^GPU, texs: []gpu.Texture) {
		for t in texs {
			if t != 0 {
				gpu.texture_destroy(g.device, t)
			}
		}
	}
	new_levels: [o3d.BLOOM_MAX_LEVELS]gpu.Texture
	for k in 0 ..< levels {
		if job.bloom_levels[k] == 0 {
			new_levels[k] = make_level(g, w, h, k)
			if new_levels[k] == 0 {
				destroy_new(g, new_levels[:])
				return false
			}
		}
	}
	new_across: gpu.Texture
	need_across := job.bloom_across == 0 || job.bloom_across_level != levels - 1
	if need_across {
		new_across = make_level(g, w, h, levels - 1)
		if new_across == 0 {
			destroy_new(g, new_levels[:])
			return false
		}
	}
	for k in 0 ..< levels {
		if new_levels[k] != 0 {
			job.bloom_levels[k] = new_levels[k]
			inits(g, new_levels[k])
		}
	}
	if need_across {
		retire_texture(g, job.bloom_across, &job.use)
		job.bloom_across = new_across
		inits(g, new_across)
		job.bloom_across_level = levels - 1
	}
	job.bloom_size = {w, h}
	return true
}

@(private = "file")
release_bloom :: proc(g: ^GPU, job: ^Job) {
	for tex in job.bloom_levels {
		retire_texture(g, tex, &job.use)
	}
	retire_texture(g, job.bloom_across, &job.use)
	job.bloom_levels, job.bloom_across, job.bloom_size = {}, 0, {}
}

@(private)
ensure_focus :: proc(g: ^GPU, job: ^Job, w, h: u32) -> bool {
	if job.focus_size == {w, h} && job.focus_tables[0] != 0 {
		return true
	}
	release_focus(g, job)
	tiw, tih, hw, hh := o3d.focus_sizes(int(w), int(h))
	tw, th := u32(tiw), u32(tih)
	sizes := [5][2]u32{{tw, h}, {tw, th}, {tw, th}, {u32(hw), u32(hh)}, {u32(hw), u32(hh)}}
	formats := [5]gpu.Format{SHADOW_FORMAT, SHADOW_FORMAT, SHADOW_FORMAT, LIGHT_FORMAT, SHADOW_FORMAT}
	tables: [5]gpu.Texture
	for i in 0 ..< 5 {
		t, err := gpu.texture_create(g.device, {width = sizes[i].x, height = sizes[i].y, format = formats[i], usage = {.Color_Target, .Sampled}})
		if err != .None {
			for k in 0 ..< i {
				gpu.texture_destroy(g.device, tables[k])
			}
			return false
		}
		tables[i] = t
	}
	job.focus_tables = tables
	inits(g, ..tables[:])
	job.focus_size = {w, h}
	return true
}

@(private = "file")
release_focus :: proc(g: ^GPU, job: ^Job) {
	for tex in job.focus_tables {
		retire_texture(g, tex, &job.use)
	}
	job.focus_tables, job.focus_size = {}, {}
}

@(private = "file")
hdr_texture :: proc "contextless" (textures: ^o3d.Textures, id: o3d.Texture_Id) -> bool {
	tex, ok := o3d.texture_get(textures, id)
	return ok && tex.hdr
}
