// GPU renderer for o3d built on deps:oplat/gpu (Vulkan 1.3 and Metal 3).
package o3d_oplatgpu

import "base:runtime"
import "core:fmt"
import "core:mem"
import "core:slice"
import "core:strings"

import "deps:oksl"
import "deps:oplat/gpu"

import o3d ".."

// Premultiplied RGBA8 output, linear RGBA16F light/snapshot/reflection, RG16F
// mirror runs and velocities, R32F shadow/depth/focus-tiles, D32F hardware depth.
COLOR_FORMAT :: gpu.Format.RGBA8_Unorm
LIGHT_FORMAT :: gpu.Format.RGBA16_Float
RUNS_FORMAT :: gpu.Format.RG16_Float
VELOCITY_FORMAT :: gpu.Format.RG16_Float
NEARNESS_FORMAT :: gpu.Format.R16_Float
SHADOW_FORMAT :: gpu.Format.R32_Float
DEPTH_FORMAT :: gpu.Format.D32_Float
DEPTH_IMAGE_FORMAT :: gpu.Format.RGBA16_Float

SAMPLES :: u32(4)

SHADER_FORMAT :: o3d.Shader_Format.MSL when ODIN_OS == .Darwin else o3d.Shader_Format.SPIRV

// The frame maps' chains (the snapshot, the reflection's light and runs),
// in compute (render.odin's frame_chain): FRAME_COPY_COMP converts the
// reflection's runs (RG16_Float) into level 0 of their map (the light's
// and the snapshot's level 0 are copied: their format is the map's), then
// MIP_COMP makes each level up a linear tap at its texels' centres in the
// level below, written through each level's view.
@(private = "file")
FRAME_COPY_COMP :: `layout(local_size_x = 8, local_size_y = 8) in;
push Frame_Copy {
	texture2D src;
	layout(rgba16f) writeonly image2D dst;
	uint      w;
	uint      h;
} p;
void main() {
	uvec2 id = gl_GlobalInvocationID.xy;
	if (id.x >= p.w || id.y >= p.h) {
		return;
	}
	imageStore(p.dst, ivec2(id), texelFetch(p.src, ivec2(id), 0));
}
`

@(private = "file")
MIP_COMP :: `layout(local_size_x = 8, local_size_y = 8) in;
push Mip {
	texture2D src;
	sampler   smp;
	layout(rgba16f) writeonly image2D dst;
	float     inv_w;
	float     inv_h;
	uint      w;
	uint      h;
} p;
void main() {
	uvec2 id = gl_GlobalInvocationID.xy;
	if (id.x >= p.w || id.y >= p.h) {
		return;
	}
	vec2 uv = (vec2(id) + 0.5) * vec2(p.inv_w, p.inv_h);
	imageStore(p.dst, ivec2(id), textureLod(p.src, p.smp, uv, 0.0));
}
`

@(private)
Frame_Copy_Push :: struct {
	src:  o3d.Gpu_Texture,
	dst:  o3d.Gpu_Image,
	w, h: u32,
}

@(private)
Mip_Push :: struct {
	src:          o3d.Gpu_Texture,
	smp:          o3d.Gpu_Sampler,
	dst:          o3d.Gpu_Image,
	inv_w, inv_h: f32,
	w, h:         u32,
}

// A compute dispatch's 8 x 8 groups over `w x h`.
@(private)
groups :: #force_inline proc "contextless" (w, h: u32) -> (x, y: u32) {
	return (w + 7) / 8, (h + 7) / 8
}

// Which attachment layout a pipeline draws into: main light, mirror (with or
// without writing mirror runs), shadow depth, or frame velocity+depth.
Targets :: enum u8 {
	Light,
	Mirror,
	Mirror_No_Runs,
	Shadow,
	Velocity,
}

@(private)
Pool :: enum u8 {
	Vertices,
	Skin_Vertices,
	Morph_Deltas,
	Indices,
	Curve_Words,
}

// A GPU-local slab mirroring one of Geometries' flat arrays: the first
// `uploaded` bytes are current on the GPU; growing retires the old slab until
// in-flight commands finish.
Pool_Slab :: struct {
	slab:               gpu.Slab,
	gpu_ptr:            gpu.Gpu_Ptr,
	capacity, uploaded: u32,
}

// A host-supplied GPU texture bound to an external o3d.Texture_Id of a
// specific `o3d.Textures` generation.
External_Texture :: struct {
	texture:    gpu.Texture,
	generation: o3d.Generation,
}

// Per-variant graphics pipelines compiled lazily for each (targets, side, blend).
Program_Pipelines :: struct {
	made, failed: bool,
	vert, frag:   gpu.Shader,
	pipelines:    [Targets][o3d.Side][o3d.Blend]gpu.Graphics_Pipeline,
}

// One tracked external recorder slot: `rec` holds the caller's recorder while
// it stays open at its address (`was` was its `point` at record time). Once
// resolved (submitted, destroyed, or re-initialized), `point` latches its
// timeline bound and `rec` becomes nil.
@(private)
Recorder_Slot :: struct {
	rec:   ^gpu.Recorder,
	was:   gpu.Timeline,
	point: gpu.Timeline,
	gen:   u32,
}

@(private)
Rec_Ref :: struct {
	slot: u32,
	gen:  u32,
}

// Monotonic record of all GPU work (submitted points and open recorder table
// slots) that may still read a resource. Never lowered; cleared only on a
// completed Job_Slab when reused.
@(private)
Use :: struct {
	point: gpu.Timeline,
	recs:  [dynamic]Rec_Ref,
}

@(private)
Shader_Pipelines :: struct {
	variants: [o3d.Shader_Pass][2]Program_Pipelines,
}

// A replaced GPU slab, texture, or pipeline (plus optional views destroyed
// before a texture) held until all uses in `use` finish.
@(private)
Retired :: struct {
	slab:  gpu.Slab,
	tex:   gpu.Texture,
	pipe:  gpu.Graphics_Pipeline,
	views: [o3d.MAX_MIPS]gpu.Texture,
	use:   Use,
}

// A renderer sharing or owning a gpu.Device. Multiple Jobs can be prepared
// against one GPU and recorded into any number of caller-owned gpu.Recorders
// in any order.
//
// The recorder rule: o3d keeps a pointer to each recorder it recorded into.
// The recorder stays at its address until it is submitted or destroyed and
// then `recorders_resolve(g)`, or any other proc taking `g` but `depth` and
// `shader_formats`, has returned. Before `destroy(g)`, destroy every Job and
// Motion_Tables made against `g`, and submit or destroy every recorder o3d
// recorded into.
//
// A lost device (oplat's `gpu.lost`: the GPU faulted or hung, or the driver
// lost it): `init`, `prepare`, `render`, the `record` procs and the reads
// return `.Device` from then on, before any other check, recording
// nothing, and `target` and `depth_image_target` return 0; destroy the
// Jobs, Motion_Tables and `g`, then the device.
GPU :: struct {
	device:       ^gpu.Device,
	owned_device: gpu.Device,
	owns_device:  bool,

	upload_rec:   gpu.Recorder,
	readback_rec: gpu.Recorder,
	render_rec:   gpu.Recorder,
	// upload_rec is begun (upload_begin) and not yet submitted.
	uploading:    bool,

	recorders: [dynamic]Recorder_Slot,
	use:       Use,
	retired:   [dynamic]Retired,

	// The staging slab of the upload being recorded (0: none): made for
	// it, and retired when it is submitted.
	upload_slab:        gpu.Slab,
	upload_tex_scratch: [dynamic]gpu.Texture,
	readback_slab:      gpu.Slab,
	readback_gpu:       gpu.Gpu_Ptr,
	readback_capacity:  u32,

	// Push-mode o3d shader variants, custom shader pipelines, and fullscreen passes.
	programs:          o3d.Programs,
	program_pipelines: [dynamic]Program_Pipelines,
	shader_pipelines:  [dynamic]Shader_Pipelines,
	bg_pipeline:       gpu.Graphics_Pipeline,
	depth_pipeline:    gpu.Graphics_Pipeline,
	velocity_far_pipe: gpu.Graphics_Pipeline,
	post_pipelines:    [o3d.Pass]gpu.Graphics_Pipeline,
	frame_copy_pipe:   gpu.Compute_Pipeline,
	mip_pipe:          gpu.Compute_Pipeline,

	// Fallback textures: zeroed 1x1 light (absent snapshot or reflection) and
	// 1x1 opaque white (unbound material map / env / background slots).
	dummy_frame: gpu.Texture,
	dummy_white: gpu.Texture,

	// Mirror of Geometries' static arrays, Textures' images/externals, and Shaders.
	mirrored: struct {
		geometry: o3d.Generation,
		textures: o3d.Generation,
		shaders:  o3d.Generation,
	},
	pools:     [Pool]Pool_Slab,
	textures:  [dynamic]gpu.Texture,
	externals: [dynamic]External_Texture,

	// Grow-only multisampled light + depth (+ mirror runs when used) + single-sampled
	// RGBA8 output targets reused across frames.
	color:         gpu.Texture,
	resolved:      gpu.Texture,
	depth_tex:     gpu.Texture,
	runs_target:   gpu.Texture,
	runs_resolved: gpu.Texture,
	output:        gpu.Texture,
	capacity:      [2]u32,

	// Single-frame convenience job used by `render()`.
	job: Job,
}

// Initializes `g`, opening its own gpu.Device when `device == nil` (with Vulkan
// validation enabled when `debug` is true) or borrowing the caller's. gpu/
// allows one Device per process, so a host with its own passes it: opening
// another fails with .Device.
init :: proc(g: ^GPU, device: ^gpu.Device = nil, debug := false) -> (err: o3d.Error) {
	assert(o3d.SAMPLER_MAP == o3d.Gpu_Sampler(gpu.sampler({.Linear, .Repeat, .Repeat})))
	assert(o3d.SAMPLER_ENV == o3d.Gpu_Sampler(gpu.sampler({.Linear, .Repeat, .Clamp})))
	assert(o3d.SAMPLER_NEAREST == o3d.Gpu_Sampler(gpu.sampler({.Nearest, .Clamp, .Clamp})))
	assert(o3d.SAMPLER_FRAME == o3d.Gpu_Sampler(gpu.sampler({.Linear, .Clamp, .Clamp})))

	g^ = {device = device}
	defer if err != nil {
		destroy(g)
	}
	if g.device == nil {
		if gpu.device_init(&g.owned_device, {debug = debug}) != .None {
			return .Device
		}
		g.device = &g.owned_device
		g.owns_device = true
	}
	if gpu.lost(g.device) {
		return .Device
	}
	if gpu.recorder_init(g.device, &g.upload_rec) != .None ||
	   gpu.recorder_init(g.device, &g.readback_rec) != .None ||
	   gpu.recorder_init(g.device, &g.render_rec) != .None {
		return .Device
	}

	g.programs = {formats = {SHADER_FORMAT}}
	pass_shaders: [o3d.Pass][2]gpu.Shader
	for pass in o3d.Pass {
		x := o3d.pass_get(&g.programs, pass)
		if x == nil {
			return .Shader
		}
		pass_shaders[pass][0] = module_shader(x.pipeline.vertex)
		pass_shaders[pass][1] = module_shader(x.pipeline.fragment)
		if !has_shader(pass_shaders[pass][0]) || !has_shader(pass_shaders[pass][1]) {
			return .Shader
		}
	}

	if !create_helper_pipelines(g) {
		return .Shader
	}

	g.bg_pipeline = make_fullscreen_pipe(g.device, pass_shaders[.Background], {LIGHT_FORMAT}, DEPTH_FORMAT, SAMPLES)
	g.depth_pipeline = make_fullscreen_pipe(g.device, pass_shaders[.Depth_Image], {DEPTH_IMAGE_FORMAT})
	g.velocity_far_pipe = make_fullscreen_pipe(g.device, pass_shaders[.Velocity_Far], {SHADOW_FORMAT, VELOCITY_FORMAT, NEARNESS_FORMAT}, DEPTH_FORMAT, 1)
	if g.bg_pipeline == 0 || g.depth_pipeline == 0 || g.velocity_far_pipe == 0 {
		return .Shader
	}
	for pass in o3d.POST_PASSES {
		sh := pass_shaders[pass]
		p: gpu.Graphics_Pipeline
		#partial switch pass {
		case .Output, .Focus_Gather:
			p = make_fullscreen_pipe(g.device, sh, {COLOR_FORMAT})
		case .Bloom_Bright, .Bloom_Down, .Bloom_Blur, .Motion_Gather:
			p = make_fullscreen_pipe(g.device, sh, {LIGHT_FORMAT})
		case .Focus_Rows, .Focus_Tiles, .Focus_Near:
			p = make_fullscreen_pipe(g.device, sh, {SHADOW_FORMAT})
		case .Focus_Half:
			p = make_fullscreen_pipe(g.device, sh, {LIGHT_FORMAT, SHADOW_FORMAT})
		case .Motion_Rows, .Motion_Tiles, .Motion_Around:
			p = make_fullscreen_pipe(g.device, sh, {VELOCITY_FORMAT})
		}
		if p == 0 {
			return .Shader
		}
		g.post_pipelines[pass] = p
	}

	terr, werr: gpu.Error
	g.dummy_frame, terr = gpu.texture_create(g.device, {
		width  = 1,
		height = 1,
		format = LIGHT_FORMAT,
		usage  = {.Sampled, .Color_Target},
		levels = 1,
	})
	g.dummy_white, werr = gpu.texture_create(g.device, {
		width  = 1,
		height = 1,
		format = COLOR_FORMAT,
		usage  = {.Sampled, .Color_Target},
		levels = 1,
	})
	if terr != .None || werr != .None {
		return .Out_Of_Memory
	}
	gpu.begin(&g.upload_rec)
	gpu.texture_init(&g.upload_rec, g.dummy_frame)
	gpu.texture_init(&g.upload_rec, g.dummy_white)
	gpu.pass_begin(&g.upload_rec, {colors = {{texture = g.dummy_frame, load = .Clear, store = .Store}, {}, {}, {}}})
	gpu.viewport(&g.upload_rec, {0, 0, 1, 1})
	gpu.scissor(&g.upload_rec, {0, 0, 1, 1})
	gpu.pass_end(&g.upload_rec)
	gpu.pass_begin(&g.upload_rec, {colors = {{texture = g.dummy_white, load = .Clear, store = .Store, clear = {1, 1, 1, 1}}, {}, {}, {}}})
	gpu.viewport(&g.upload_rec, {0, 0, 1, 1})
	gpu.scissor(&g.upload_rec, {0, 0, 1, 1})
	gpu.pass_end(&g.upload_rec)
	gpu.barrier(&g.upload_rec, {.Color_Output}, {.Fragment})
	gpu.submit(&g.upload_rec)
	return nil
}

// Frees all GPU resources created by `g`, waiting once on any submitted work.
// Destroy every Job and Motion_Tables made against `g`, and submit or destroy
// every recorder o3d recorded into, first (asserted).
destroy :: proc(g: ^GPU) {
	if g.device != nil {
		recorders_resolve(g)
		for s in g.recorders {
			assert(s.rec == nil, "oplatgpu.destroy: a recorder with o3d commands is still open")
		}
		if cur := gpu.submitted(g.device); cur != 0 {
			gpu.wait(g.device, cur)
		}
		job_destroy(g, &g.job)
		for t in ([]gpu.Texture{g.color, g.resolved, g.depth_tex, g.runs_target, g.runs_resolved, g.output}) {
			if t != 0 {
				gpu.texture_destroy(g.device, t)
			}
		}
		g.color, g.resolved, g.depth_tex, g.runs_target, g.runs_resolved, g.output, g.capacity = 0, 0, 0, 0, 0, 0, {}
		for t in g.textures {
			if t != 0 {
				gpu.texture_destroy(g.device, t)
			}
		}
		for &r in g.retired {
			for v in r.views {
				if v != 0 {
					gpu.texture_destroy(g.device, v)
				}
			}
			if r.tex != 0 {
				gpu.texture_destroy(g.device, r.tex)
			}
			if r.slab != 0 {
				gpu.slab_destroy(g.device, r.slab)
			}
			if r.pipe != 0 {
				gpu.pipeline_destroy(g.device, r.pipe)
			}
			delete(r.use.recs)
		}
		for &pp in g.program_pipelines {
			release_program(g.device, &pp)
		}
		for &sp in g.shader_pipelines {
			for &by_geom in sp.variants {
				for &pp in by_geom {
					release_program(g.device, &pp)
				}
			}
		}
		for pass in o3d.Pass {
			if p := g.post_pipelines[pass]; p != 0 {
				gpu.pipeline_destroy(g.device, p)
			}
		}
		for p in ([]gpu.Graphics_Pipeline{g.bg_pipeline, g.depth_pipeline, g.velocity_far_pipe}) {
			if p != 0 {
				gpu.pipeline_destroy(g.device, p)
			}
		}
		for p in ([]gpu.Compute_Pipeline{g.frame_copy_pipe, g.mip_pipe}) {
			if p != 0 {
				gpu.compute_pipeline_destroy(g.device, p)
			}
		}
		for t in ([]gpu.Texture{g.dummy_frame, g.dummy_white}) {
			if t != 0 {
				gpu.texture_destroy(g.device, t)
			}
		}
		for &p in g.pools {
			if p.slab != 0 {
				gpu.slab_destroy(g.device, p.slab)
			}
			p = {}
		}
		for s in ([]gpu.Slab{g.upload_slab, g.readback_slab}) {
			if s != 0 {
				gpu.slab_destroy(g.device, s)
			}
		}
		gpu.recorder_destroy(&g.upload_rec)
		gpu.recorder_destroy(&g.readback_rec)
		gpu.recorder_destroy(&g.render_rec)
		if g.owns_device {
			gpu.device_destroy(&g.owned_device)
		}
	} else {
		for &r in g.retired {
			delete(r.use.recs)
		}
	}
	delete(g.recorders)
	delete(g.use.recs)
	delete(g.retired)
	delete(g.upload_tex_scratch)
	delete(g.program_pipelines)
	delete(g.shader_pipelines)
	delete(g.textures)
	delete(g.externals)
	o3d.programs_destroy(&g.programs)
	g^ = {}
}

// Returns the shader format expected by this backend (SPIR-V on Linux/Windows, MSL on macOS).
shader_formats :: proc "contextless" (g: ^GPU) -> o3d.Shader_Formats {
	_ = g
	return {SHADER_FORMAT}
}

// Settles every recorder o3d recorded into: one submitted since has its
// point taken, and one destroyed or initialised again is bounded by the
// device's latest submit. o3d keeps no pointer to a recorder once this has
// seen it submitted or destroyed. Every proc that takes a ^GPU calls it on
// entry (but `depth` and `shader_formats`); a host may call it itself before
// letting a recorder it submitted or destroyed go out of scope.
recorders_resolve :: proc(g: ^GPU) {
	if g.device == nil {
		return
	}
	for &s in g.recorders {
		if s.rec == nil {
			continue
		}
		r := s.rec
		if r.device != nil && r.point == s.was {
			continue
		}
		if r.device != nil && r.point > s.was {
			s.point = r.point
		} else {
			s.point = gpu.submitted(g.device)
		}
		s.rec = nil
	}
}

// The table slot for `rec`, reusing a settled one whose point is done. The
// table is settled by the calling entry point (recorders_resolve).
@(private)
recorder_track :: proc(g: ^GPU, rec: ^gpu.Recorder) -> Rec_Ref {
	reuse := -1
	for &s, i in g.recorders {
		if s.rec == rec {
			return {u32(i), s.gen}
		}
		if reuse < 0 && s.rec == nil && (s.point == 0 || gpu.done(g.device, s.point)) {
			reuse = i
		}
	}
	if reuse >= 0 {
		s := &g.recorders[reuse]
		s.gen += 1
		s.rec = rec
		s.was = rec.point
		s.point = 0
		return {u32(reuse), s.gen}
	}
	append(&g.recorders, Recorder_Slot{rec = rec, was = rec.point, gen = 1})
	return {u32(len(g.recorders) - 1), 1}
}

// Moves `u`'s settled recorders into its point. The table is settled by the
// calling entry point (recorders_resolve).
@(private)
use_resolve :: proc(g: ^GPU, u: ^Use) {
	i := 0
	for i < len(u.recs) {
		ref := u.recs[i]
		if int(ref.slot) >= len(g.recorders) || g.recorders[ref.slot].gen != ref.gen {
			unordered_remove(&u.recs, i)
			continue
		}
		s := &g.recorders[ref.slot]
		if s.rec == nil {
			if s.point > u.point {
				u.point = s.point
			}
			unordered_remove(&u.recs, i)
			continue
		}
		i += 1
	}
}

@(private)
use_done :: proc(g: ^GPU, u: ^Use) -> bool {
	use_resolve(g, u)
	return len(u.recs) == 0 && (u.point == 0 || gpu.done(g.device, u.point))
}

@(private)
use_note_point :: proc(u: ^Use, pt: gpu.Timeline) {
	if pt > u.point {
		u.point = pt
	}
}

// Adds `ref` to `u`, first moving its settled recorders into its point, so a
// Use recorded into every frame keeps only the recorders still open.
@(private)
use_note_rec :: proc(g: ^GPU, u: ^Use, ref: Rec_Ref) {
	use_resolve(g, u)
	for e in u.recs {
		if e == ref {
			return
		}
	}
	append(&u.recs, ref)
}

@(private = "file")
use_clone :: proc(u: ^Use) -> (out: Use) {
	out.point = u.point
	if len(u.recs) > 0 {
		out.recs = slice.clone_to_dynamic(u.recs[:])
	}
	return
}

@(private)
retire_slab :: proc(g: ^GPU, slab: gpu.Slab, u: ^Use) {
	if slab == 0 || g.device == nil {
		return
	}
	if use_done(g, u) {
		gpu.slab_destroy(g.device, slab)
		return
	}
	append(&g.retired, Retired{slab = slab, use = use_clone(u)})
}

// Retires `tex` (and any `views` destroyed before it) until `u` is done.
@(private)
retire_texture :: proc(g: ^GPU, tex: gpu.Texture, u: ^Use, views: []gpu.Texture = nil) {
	if tex == 0 || g.device == nil {
		return
	}
	if use_done(g, u) {
		for v in views {
			if v != 0 {
				gpu.texture_destroy(g.device, v)
			}
		}
		gpu.texture_destroy(g.device, tex)
		return
	}
	r := Retired{tex = tex, use = use_clone(u)}
	n := 0
	for v in views {
		if v != 0 {
			r.views[n] = v
			n += 1
		}
	}
	append(&g.retired, r)
}

@(private)
retire_pipeline :: proc(g: ^GPU, pipe: gpu.Graphics_Pipeline, u: ^Use) {
	if pipe == 0 || g.device == nil {
		return
	}
	if use_done(g, u) {
		gpu.pipeline_destroy(g.device, pipe)
		return
	}
	append(&g.retired, Retired{pipe = pipe, use = use_clone(u)})
}

// Destroys retired GPU slabs, textures, and pipelines whose uses have all finished.
@(private)
sweep_retired :: proc(g: ^GPU) {
	if g.device == nil {
		return
	}
	use_resolve(g, &g.use)
	i := 0
	for i < len(g.retired) {
		r := &g.retired[i]
		if !use_done(g, &r.use) {
			i += 1
			continue
		}
		for v in r.views {
			if v != 0 {
				gpu.texture_destroy(g.device, v)
			}
		}
		if r.tex != 0 {
			gpu.texture_destroy(g.device, r.tex)
		}
		if r.slab != 0 {
			gpu.slab_destroy(g.device, r.slab)
		}
		if r.pipe != 0 {
			gpu.pipeline_destroy(g.device, r.pipe)
		}
		delete(r.use.recs)
		unordered_remove(&g.retired, i)
	}
}

// Creates a single-sampled RGBA8 texture usable as `render()` output destination
// (0 if it can't, or the device is lost).
target :: proc(g: ^GPU, width, height: u32) -> gpu.Texture {
	recorders_resolve(g)
	if g.device == nil || gpu.lost(g.device) {
		return 0
	}
	t, err := gpu.texture_create(g.device, {
		width  = width,
		height = height,
		format = COLOR_FORMAT,
		usage  = {.Color_Target, .Sampled},
	})
	if err != .None {
		return 0
	}
	// Its init in a submit of its own, waited for: the texture is the host's,
	// to destroy whenever its own uses allow, even before any.
	gpu.texture_init(upload_begin(g), t)
	upload_submit(g, &g.use)
	if !gpu.wait(g.device, g.upload_rec.point) {
		// The device is lost: its init never ran.
		gpu.texture_destroy(g.device, t)
		return 0
	}
	return t
}

// Creates a single-sampled RGBA16F texture for `record_depth_into()`.
depth_image_target :: proc(g: ^GPU, width, height: u32) -> gpu.Texture {
	recorders_resolve(g)
	if g.device == nil || gpu.lost(g.device) {
		return 0
	}
	t, err := gpu.texture_create(g.device, {
		width  = width,
		height = height,
		format = DEPTH_IMAGE_FORMAT,
		usage  = {.Color_Target, .Sampled},
	})
	if err != .None {
		return 0
	}
	// Its init in a submit of its own, waited for: the texture is the host's,
	// to destroy whenever its own uses allow, even before any.
	gpu.texture_init(upload_begin(g), t)
	upload_submit(g, &g.use)
	if !gpu.wait(g.device, g.upload_rec.point) {
		// The device is lost: its init never ran.
		gpu.texture_destroy(g.device, t)
		return 0
	}
	return t
}

// Binds (or clears with 0) a caller-owned gpu.Texture to an external o3d.Texture_Id.
// May be called between `prepare()` and `record()`.
texture_set_external :: proc(g: ^GPU, textures: ^o3d.Textures, id: o3d.Texture_Id, tex: gpu.Texture) {
	recorders_resolve(g)
	if textures == nil || id == 0 {
		return
	}
	idx := int(id)
	if idx > len(g.externals) {
		resize(&g.externals, idx)
	}
	g.externals[idx - 1] = {tex, textures.generation}
}

@(private = "file")
has_shader :: proc(s: gpu.Shader) -> bool {
	return len(s.spirv) > 0 when SHADER_FORMAT == .SPIRV else len(s.msl) > 0
}

@(private = "file")
module_shader :: proc(m: ^oksl.Module) -> (s: gpu.Shader) {
	if m == nil {
		return
	}
	when SHADER_FORMAT == .SPIRV {
		if len(m.spirv) == 0 {
			fmt.eprintln("o3d/oplatgpu: shader has no SPIR-V")
			return
		}
		s.spirv = slice.to_bytes(m.spirv)
		s.spirv_entry = oksl.SPIRV_ENTRY
	} else {
		if len(m.msl) == 0 {
			fmt.eprintln("o3d/oplatgpu: shader has no MSL")
			return
		}
		s.msl = m.msl
		s.msl_entry = oksl.MSL_ENTRY
	}
	return
}

@(private = "file")
create_helper_pipelines :: proc(g: ^GPU) -> bool {
	runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
	opts := o3d.shader_options({SHADER_FORMAT})

	opts.stage = .Compute

	compute :: proc(g: ^GPU, src: string, push: typeid, opts: oksl.Options) -> gpu.Compute_Pipeline {
		m, errs, ok := oksl.compile_glsl(src, opts)
		defer oksl.destroy(m)
		if !ok {
			fmt.eprintln(oksl.format_errors(errs, context.temp_allocator))
			return 0
		}
		bad := strings.builder_make(context.temp_allocator)
		o3d.push_check(m, push, nil, &bad)
		if strings.builder_len(bad) > 0 {
			fmt.eprintln(strings.to_string(bad))
			return 0
		}
		p, err := gpu.compute_pipeline_create(g.device, {shader = module_shader(m), group_size = m.threadcount})
		return p if err == .None else 0
	}

	g.frame_copy_pipe = compute(g, FRAME_COPY_COMP, Frame_Copy_Push, opts)
	g.mip_pipe = compute(g, MIP_COMP, Mip_Push, opts)
	return g.frame_copy_pipe != 0 && g.mip_pipe != 0
}

@(private = "file")
make_fullscreen_pipe :: proc(d: ^gpu.Device, sh: [2]gpu.Shader, formats: []gpu.Format, depth_format := gpu.Format.Invalid, samples := u32(1)) -> gpu.Graphics_Pipeline {
	desc := gpu.Graphics_Pipeline_Desc {
		vertex       = sh[0],
		fragment     = sh[1],
		depth_format = depth_format,
		depth        = {compare = .Always, write = false},
		samples      = samples,
		cull         = .None,
		front        = .Counter_Clockwise,
	}
	for f, i in formats {
		desc.colors[i] = {format = f}
	}
	p, err := gpu.pipeline_create(d, desc)
	if err != .None {
		return 0
	}
	return p
}

@(private = "file")
cull_for :: proc "contextless" (side: o3d.Side) -> gpu.Cull {
	switch side {
	case .Front:
		return .Back
	case .Back:
		return .Front
	case .Double:
		return .None
	}
	return .Back
}

@(private = "file")
release_program :: proc(d: ^gpu.Device, pp: ^Program_Pipelines) {
	for &by_targets in pp.pipelines {
		for &by_side in by_targets {
			for p in by_side {
				if p != 0 {
					gpu.pipeline_destroy(d, p)
				}
			}
		}
	}
	pp^ = {}
}

@(private = "file")
program_pipeline_desc :: proc(pp: ^Program_Pipelines, side: o3d.Side, blend: o3d.Blend, targets: Targets) -> gpu.Graphics_Pipeline_Desc {
	desc := gpu.Graphics_Pipeline_Desc {
		vertex       = pp.vert,
		fragment     = pp.frag,
		depth_format = DEPTH_FORMAT,
		front        = .Counter_Clockwise,
	}
	#partial switch targets {
	case .Shadow:
		desc.colors[0] = {format = SHADOW_FORMAT}
		desc.depth = {compare = .Greater, write = true}
		desc.samples = 1
		desc.cull = cull_for(o3d.shadow_side(side))
	case .Velocity:
		desc.colors[0] = {format = SHADOW_FORMAT}
		desc.colors[1] = {format = VELOCITY_FORMAT}
		desc.colors[2] = {format = NEARNESS_FORMAT}
		desc.depth = {compare = .Greater, write = true}
		desc.samples = 1
		desc.cull = cull_for(side)
	case .Light:
		desc.colors[0] = {
			format    = LIGHT_FORMAT,
			blend     = !o3d.replaces(blend),
			src_color = .One,
			dst_color = .One if blend == .Add else .One_Minus_Src_Alpha,
			src_alpha = .One,
			dst_alpha = .One_Minus_Src_Alpha,
		}
		desc.depth = {compare = .Greater, write = o3d.replaces(blend)}
		desc.samples = SAMPLES
		desc.cull = cull_for(side)
	case .Mirror, .Mirror_No_Runs:
		desc.colors[0] = {
			format    = LIGHT_FORMAT,
			blend     = !o3d.replaces(blend),
			src_color = .One,
			dst_color = .One if blend == .Add else .One_Minus_Src_Alpha,
			src_alpha = .One,
			dst_alpha = .One_Minus_Src_Alpha,
		}
		desc.colors[1] = {
			format    = RUNS_FORMAT,
			blend     = !o3d.replaces(blend),
			src_color = .One,
			dst_color = .One_Minus_Src_Alpha,
			src_alpha = .One,
			dst_alpha = .One_Minus_Src_Alpha,
			keep      = {.R, .G, .B, .A} if targets == .Mirror_No_Runs else {},
		}
		desc.depth = {compare = .Greater, write = o3d.replaces(blend)}
		desc.samples = SAMPLES
		desc.cull = cull_for(side)
		desc.front = .Clockwise
	}
	return desc
}

// Looks up or lazily compiles the graphics pipeline for variant `id` under
// `(side, blend, targets)`. Returns 0 for draws whose pipeline fails.
@(private)
program_pipeline :: proc(g: ^GPU, id: i32, side: o3d.Side, blend: o3d.Blend, targets: Targets) -> gpu.Graphics_Pipeline {
	if id < 0 {
		return 0
	}
	if int(id) >= len(g.program_pipelines) {
		resize(&g.program_pipelines, int(id) + 1)
	}
	pp := &g.program_pipelines[id]
	x := &g.programs.list[id]
	if !pp.made {
		pp.made = true
		if x.pipeline == nil {
			pp.failed = true
			return 0
		}
		pp.vert = module_shader(x.pipeline.vertex)
		pp.frag = module_shader(x.pipeline.fragment)
		pp.failed = !has_shader(pp.vert) || !has_shader(pp.frag)
	}
	if pp.failed {
		return 0
	}
	p := &pp.pipelines[targets][side][blend]
	if p^ == 0 {
		desc := program_pipeline_desc(pp, side, blend, targets)
		made, err := gpu.pipeline_create(g.device, desc)
		if err != .None {
			return 0
		}
		p^ = made
	}
	return p^
}

// Retires cached custom-shader pipelines when `shaders` generation resets.
@(private)
sync_shaders :: proc(g: ^GPU, shaders: ^o3d.Shaders) {
	if shaders == nil || shaders.generation == 0 || shaders.generation == g.mirrored.shaders {
		return
	}
	for &sp in g.shader_pipelines {
		for &by_geom in sp.variants {
			for &pp in by_geom {
				for &by_targets in pp.pipelines {
					for &by_side in by_targets {
						for p in by_side {
							retire_pipeline(g, p, &g.use)
						}
					}
				}
			}
		}
	}
	clear(&g.shader_pipelines)
	g.mirrored.shaders = shaders.generation
}

// Looks up or lazily compiles the graphics pipeline for custom shader `id`.
@(private)
shader_pipeline :: proc(g: ^GPU, shaders: ^o3d.Shaders, id: o3d.Shader_Id, pass: o3d.Shader_Pass, skinned: bool, side: o3d.Side, blend: o3d.Blend, targets: Targets) -> gpu.Graphics_Pipeline {
	sh := o3d.shader_get(shaders, id)
	if sh == nil {
		return 0
	}
	if int(id) > len(g.shader_pipelines) {
		resize(&g.shader_pipelines, int(id))
	}
	pp := &g.shader_pipelines[id - 1].variants[pass][int(skinned)]
	if !pp.made {
		pp.made = true
		pl := sh.pipelines[pass][int(skinned)]
		if pl == nil {
			pp.failed = true
			return 0
		}
		pp.vert = module_shader(pl.vertex)
		pp.frag = module_shader(pl.fragment)
		pp.failed = !has_shader(pp.vert) || !has_shader(pp.frag)
	}
	if pp.failed {
		return 0
	}
	p := &pp.pipelines[targets][side][blend]
	if p^ == 0 {
		desc := program_pipeline_desc(pp, side, blend, targets)
		made, err := gpu.pipeline_create(g.device, desc)
		if err != .None {
			return 0
		}
		p^ = made
	}
	return p^
}

@(private)
ensure_pool_slab :: proc(g: ^GPU, p: ^Pool_Slab, bytes: u32) -> bool {
	if bytes <= p.capacity && p.slab != 0 {
		return true
	}
	cap_bytes := max(bytes, p.capacity * 2, 64 << 10)
	if p.slab != 0 {
		retire_slab(g, p.slab, &g.use)
		p^ = {}
	}
	s, err := gpu.slab_create(g.device, .Gpu_Only, int(cap_bytes))
	if err != .None {
		return false
	}
	p.slab = s
	p.gpu_ptr = gpu.slab_gpu(g.device, s)
	p.capacity = cap_bytes
	p.uploaded = 0
	return true
}

@(private)
retire_targets :: proc(g: ^GPU) {
	for t in ([]gpu.Texture{g.color, g.resolved, g.depth_tex, g.runs_target, g.runs_resolved, g.output}) {
		retire_texture(g, t, &g.use)
	}
	g.color, g.resolved, g.depth_tex, g.runs_target, g.runs_resolved, g.output, g.capacity = 0, 0, 0, 0, 0, 0, {}
}

@(private)
ensure_targets :: proc(g: ^GPU, w, h: u32) -> bool {
	if w <= g.capacity.x && h <= g.capacity.y && g.depth_tex != 0 && g.output != 0 {
		return true
	}
	had_any := g.color != 0 || g.resolved != 0 || g.depth_tex != 0 || g.output != 0
	had_runs := g.runs_target != 0
	size := [2]u32{max(w, g.capacity.x), max(h, g.capacity.y)}
	if had_any {
		retire_targets(g)
	}
	c, cerr := gpu.texture_create(g.device, {
		width   = size.x,
		height  = size.y,
		format  = LIGHT_FORMAT,
		usage   = {.Color_Target},
		samples = SAMPLES,
	})
	r, rerr := gpu.texture_create(g.device, {
		width   = size.x,
		height  = size.y,
		format  = LIGHT_FORMAT,
		usage   = {.Color_Target, .Sampled},
		samples = 1,
	})
	d, derr := gpu.texture_create(g.device, {
		width   = size.x,
		height  = size.y,
		format  = DEPTH_FORMAT,
		usage   = {.Depth_Target},
		samples = SAMPLES,
	})
	o, oerr := gpu.texture_create(g.device, {
		width   = size.x,
		height  = size.y,
		format  = COLOR_FORMAT,
		usage   = {.Color_Target, .Sampled},
		samples = 1,
	})
	if cerr != .None || rerr != .None || derr != .None || oerr != .None {
		for t in ([]gpu.Texture{c, r, d, o}) {
			if t != 0 {
				gpu.texture_destroy(g.device, t)
			}
		}
		return false
	}
	g.color, g.resolved, g.depth_tex, g.output, g.capacity = c, r, d, o, size
	inits(g, c, r, d, o)
	if had_runs {
		return ensure_runs(g)
	}
	return true
}

@(private)
ensure_runs :: proc(g: ^GPU) -> bool {
	if g.runs_target != 0 {
		return true
	}
	rt, rterr := gpu.texture_create(g.device, {
		width   = g.capacity.x,
		height  = g.capacity.y,
		format  = RUNS_FORMAT,
		usage   = {.Color_Target},
		samples = SAMPLES,
	})
	rr, rrerr := gpu.texture_create(g.device, {
		width   = g.capacity.x,
		height  = g.capacity.y,
		format  = RUNS_FORMAT,
		usage   = {.Color_Target, .Sampled},
		samples = 1,
	})
	if rterr != .None || rrerr != .None {
		if rt != 0 do gpu.texture_destroy(g.device, rt)
		if rr != 0 do gpu.texture_destroy(g.device, rr)
		return false
	}
	g.runs_target, g.runs_resolved = rt, rr
	inits(g, rt, rr)
	return true
}

// Returns the GPU frame depth map (`R32F`) from the last `render()` of a scene
// with `Scene.depth = true` (0 otherwise).
depth :: proc "contextless" (g: ^GPU) -> gpu.Texture {
	return job_depth(&g.job)
}

// Downloads `width x height` top-left pixels as premultiplied RGBA8 bytes.
read :: proc(g: ^GPU, tex: gpu.Texture, width, height: u32, allocator := context.allocator) -> (pixels: []u8, err: o3d.Error) {
	recorders_resolve(g)
	if device_lost(g) {
		return nil, .Device
	}
	return download(g, tex, width, height, 4, allocator)
}

// Downloads a depth map's `width x height` top-left f32 values.
read_depth :: proc(g: ^GPU, tex: gpu.Texture, width, height: u32, allocator := context.allocator) -> (depths: []f32, err: o3d.Error) {
	recorders_resolve(g)
	if device_lost(g) {
		return nil, .Device
	}
	if tex == 0 {
		return nil, .Not_Prepared
	}
	bytes := download(g, tex, width, height, size_of(f32), allocator) or_return
	return slice.reinterpret([]f32, bytes), nil
}

// Downloads a `record_depth_into` texture's `width x height * 4` f16 values.
read_depth_image :: proc(g: ^GPU, tex: gpu.Texture, width, height: u32, allocator := context.allocator) -> (values: []f16, err: o3d.Error) {
	recorders_resolve(g)
	if device_lost(g) {
		return nil, .Device
	}
	if tex == 0 {
		return nil, .Not_Prepared
	}
	bytes := download(g, tex, width, height, size_of([4]f16), allocator) or_return
	return slice.reinterpret([]f16, bytes), nil
}

// Downloads the resolved linear RGBA16F light target's `width x height`
// top-left texels (captured before post/output passes) as `[4]f32`.
// Exposed for `tools/gpu_check -light` parity debugging.
read_light :: proc(g: ^GPU, width, height: u32, allocator := context.allocator) -> (light: [][4]f32, err: o3d.Error) {
	recorders_resolve(g)
	if device_lost(g) {
		return nil, .Device
	}
	if g.resolved == 0 || width == 0 || height == 0 || width > g.capacity.x || height > g.capacity.y {
		return nil, .Not_Prepared
	}
	bytes := download(g, g.resolved, width, height, size_of([4]f16)) or_return
	defer delete(bytes)
	halves := slice.reinterpret([][4]f16, bytes)
	light = make([][4]f32, len(halves), allocator)
	for h, i in halves {
		light[i] = {f32(h[0]), f32(h[1]), f32(h[2]), f32(h[3])}
	}
	return light, nil
}

// Whether `g`'s device is lost (GPU's note): its entry points check first.
@(private)
device_lost :: proc(g: ^GPU) -> bool {
	return g.device != nil && gpu.lost(g.device)
}

@(private)
download :: proc(g: ^GPU, tex: gpu.Texture, width, height: u32, bpp: u32, allocator := context.allocator) -> (bytes: []u8, err: o3d.Error) {
	if g.device == nil || tex == 0 || width == 0 || height == 0 {
		return nil, .Not_Prepared
	}
	total := width * height * bpp
	if total > g.readback_capacity || g.readback_slab == 0 {
		cap_bytes := max(total, g.readback_capacity * 2, 1 << 20)
		if g.readback_slab != 0 {
			gpu.slab_destroy(g.device, g.readback_slab)
			g.readback_slab, g.readback_gpu, g.readback_capacity = 0, 0, 0
		}
		s, serr := gpu.slab_create(g.device, .Cpu_Read, int(cap_bytes))
		if serr != .None {
			return nil, .Out_Of_Memory
		}
		g.readback_slab = s
		g.readback_gpu = gpu.slab_gpu(g.device, s)
		g.readback_capacity = cap_bytes
	}
	gpu.begin(&g.readback_rec)
	gpu.barrier(&g.readback_rec, {.Color_Output, .Depth_Output, .Copy}, {.Copy})
	gpu.copy_texture_to_buffer(&g.readback_rec, tex, g.readback_gpu, {width = width, height = height})
	gpu.barrier(&g.readback_rec, {.Copy}, {.Host})
	point := gpu.submit(&g.readback_rec)
	if !gpu.wait(g.device, point) {
		// No limit was given, so the device is lost: the copy never ran.
		return nil, .Device
	}

	out := make([]u8, total, allocator)
	cpu := gpu.slab_cpu(g.device, g.readback_slab)
	mem.copy(raw_data(out), raw_data(cpu), int(total))
	return out, nil
}
