package o3d

import "core:math"
import "core:math/linalg"
import "core:slice"

// A frame's scene: one camera, the lights, and draws (geometry, its world
// transform, its material). Filled from scratch every frame; the draws keep
// their order (transparent ones are drawn after the opaque ones, farthest
// first). The draws are a structure of arrays: the per-frame passes
// (`draw_order`, `shading_materials`) read one or two of its columns.

Camera :: struct {
	position:     Vec3,
	target:       Vec3,
	up:           Vec3, // zero means +Y
	// PerspectiveCamera's vertical field of view, degrees; near and far.
	fov:          f32,
	near, far:    f32,
	// OrthographicCamera instead: the view's height in world units.
	orthographic: bool,
	height:       f32,
	// The lens, a thin lens as a physical camera's (perspective only): the
	// aperture's f-number (0: a pinhole, everything sharp), the distance in
	// focus along the camera's axis (world units taken as metres), and the
	// film's height in millimetres (0: 24, 35 mm film's), which with `fov`
	// gives the focal length. A point at depth z blurs over a circle
	// (f / f_stop) * f / (focus - f) * |1 - focus / z| across on the film.
	f_stop:       f32,
	focus:        f32,
	film_height:  f32,
	// Where on the aperture this view is drawn from, a point on the unit
	// disc: sharp through it, a pinhole there with the focus plane kept
	// (`camera_matrices`), so a host averaging views over the aperture gets
	// depth of field exactly, what a blurred foreground hides included.
	// Unset with an f-stop: the depth of field is gathered from one view
	// (`focus_of`).
	lens:         Maybe(Vec2),
	// How long the shutter is open, seconds (0: an instant): particles
	// smear along their velocity over it, and with anything's state at its
	// opening (`opened` here, `Draw.opened`, `scene_set_draw_opened_joints`
	// and `_morphs`) the frame blurs along its motion: from there to now,
	// the shutter's middle, and on as far again.
	shutter:      f32,
	// The camera's pose at the shutter's opening (unset: it did not move).
	opened:       Maybe(Camera_Pose),
	// The longest half streak motion blurs over, a share of the frame's
	// height (0: MOTION_MAX_BLUR); longer motion is cut to it.
	max_blur:     f32,
}

// Where a camera is and looks (`Camera`'s fields of the same names).
Camera_Pose :: struct {
	position, target, up: Vec3,
	fov, height:          f32,
}

MOTION_MAX_BLUR :: 0.04

CAMERA_DEFAULT :: Camera{position = {0, 0, 5}, fov = 50, near = 0.1, far = 2000}

// The values are the shader's LIGHT_* constants (o3d_test checks).
Light_Kind :: enum u8 {
	Ambient     = 0, // AmbientLight(color, intensity)
	Hemisphere  = 1, // HemisphereLight(skyColor, groundColor, intensity)
	Directional = 2, // DirectionalLight(color, intensity): from `position` toward `target`
	Point       = 3, // PointLight(color, intensity, distance, decay)
	Spot        = 4, // SpotLight(color, intensity, distance, angle, penumbra, decay): from `position` toward `target`
}

Light :: struct {
	kind:        Light_Kind,
	color:       Vec3, // sRGB (the sky's for a hemisphere light)
	ground:      Vec3, // a hemisphere light's ground colour, sRGB
	intensity:   f32,
	position:    Vec3,
	target:      Vec3,
	// Point and spot lights: the range (0: none) and the falloff exponent
	// (2 is physical, three.js's default).
	distance:    f32,
	decay:       f32,
	// Spot lights: cone half-angle in radians (0: PI / 3, max PI / 2) and
	// soft edge fraction (0..1; 0 is sharp).
	angle:       f32,
	penumbra:    f32,
	// Directional and spot lights: casts a shadow (three.js's castShadow;
	// up to MAX_SHADOWS such lights do, shadow.odin) with these settings.
	cast_shadow: bool,
	shadow:      Light_Shadow,
}

// three.js's Fog (linear from `near` to `far`) and FogExp2 (exponential-squared
// with `density`), blending drawn surfaces toward `color` by view distance.
Fog_Kind :: enum u8 {
	None   = 0,
	Linear = 1, // Fog(color, near, far)
	Exp2   = 2, // FogExp2(color, density)
}

Fog :: struct {
	kind:      Fog_Kind,
	color:     Vec3, // sRGB
	near, far: f32, // Linear (far <= near defaults to 1..1000)
	density:   f32, // Exp2 (0 defaults to 0.00025)
}

// A frame's depth of field gathered from one view (`focus_of`): the
// distance in focus, and in pixels the blur radius of what is infinitely
// far behind it and the most any pixel blurs. A pixel blurs by
// blur * |1 - focus / depth| (the depth along the camera's axis of the
// nearest opaque surface there; where nothing is drawn, infinitely far),
// gathered from the frame's light before it is tone mapped: a
// golden-angle spiral out to the largest blur near the pixel (per 16-pixel
// tile), each sample counting where its own blur reaches back, one behind
// a sharp pixel blurring into it no more than twice that pixel's blur;
// samples past 6 pixels read a half-size copy (fframes-three-d's gather,
// after Gustafsson). What a blurred foreground hides is not there: views
// averaged over the aperture (`Camera.lens`) have it.
Focus :: struct {
	focus, blur, max_blur: f32,
}

// The gather's tiles (their largest blur), in pixels; the most any pixel
// blurs, a share of the frame's height (its samples grow with the square
// of its blur: a bound on a frame's time; views averaged over the
// aperture have none).
FOCUS_TILE :: 16
FOCUS_MAX_BLUR :: 1.0 / 16

// 35 mm film's height, the film a camera has unless it says.
FILM_HEIGHT :: 24

// The camera's focal length (millimetres) and aperture radius (world
// units, metres), from its field of view, film and f-stop.
lens_of :: proc "contextless" (c: Camera) -> (focal, aperture: f32) {
	film := c.film_height if c.film_height > 0 else FILM_HEIGHT
	focal = film * 0.5 / math.tan((c.fov if c.fov > 0 else 50) * math.RAD_PER_DEG * 0.5)
	if c.f_stop > 0 {
		aperture = focal / c.f_stop * 0.5 / 1000
	}
	return
}

// A camera's depth of field gathered on a frame `height` pixels tall: a
// perspective camera with an f-stop and a focus, not drawn from a point of
// its aperture (`Camera.lens`).
focus_of :: proc "contextless" (c: Camera, height: int) -> (f: Focus, ok: bool) {
	_, from_lens := c.lens.?
	if c.orthographic || !(c.f_stop > 0) || !(c.focus > 0) || from_lens {
		return
	}
	focal, _ := lens_of(c)
	film := c.film_height if c.film_height > 0 else FILM_HEIGHT
	// The circle's radius on the film for a point at infinity, in pixels.
	s := max(c.focus * 1000, focal * 1.001)
	h := f32(height)
	f.focus = c.focus
	f.blur = 0.5 * (focal / c.f_stop) * focal / (s - focal) / film * h
	f.max_blur = min(f.blur, h * FOCUS_MAX_BLUR)
	return f, true
}

// A plane mirroring the scene (three.js's Reflector): before the frame, the
// scene is drawn mirrored in it, at `scale` of the frame's size, leaving
// out what is behind it, the particles, the shadow catchers and the
// surfaces that show it, with how far each sample's mirrored ray ran past
// the plane (shaders/o3d.frag's `mirror_run_of`); those (`.Reflector`
// materials) read it where they are on the screen, blurred for their
// roughness as far as their ray runs (`reflection_lod`, `reflected_run`):
// sharp where things touch it.
// Not drawn when the camera is behind it or no surface that shows it is in
// view. Custom materials clip and write mirror runs via their mirror variant.
Reflector :: struct {
	// A point on the plane, and its normal toward the side it mirrors (a
	// zero normal: no reflector).
	point, normal: Vec3,
	// The reflection's size as a share of the frame's, 0.1 to 1 (0: 0.5;
	// roughness blurs most, so mirrors need more).
	scale:         f32,
}

Side :: enum u8 {
	Front,
	Back,
	Double,
}

// three.js's boolean material properties.
Material_Flag :: enum u8 {
	// Unlit: the colour as is (MeshBasicMaterial, LineBasicMaterial, PointsMaterial).
	Basic,
	// Cel-shaded diffuse bands + stepped specular highlight (MeshToonMaterial).
	Toon,
	// One normal per triangle (flatShading).
	Flat_Shading,
	// Blended over what is behind (opacity < 1 needs it, as in three.js).
	Transparent,
	// Drawn into the shadow map, and darkened where it is shadowed: three.js
	// puts castShadow and receiveShadow on the mesh, and a draw's material
	// is its own.
	Cast_Shadow,
	Receive_Shadow,
	// Discards fragments with alpha below `alpha_cutoff` (glTF alphaMode: MASK,
	// three.js alphaTest), including in the shadow pass.
	Alpha_Mask,
	// LineSegments / Points: `size` is in screen pixels rather than world
	// units (three.js's `sizeAttenuation: false`).
	No_Size_Attenuation,
	// Only the shadows it receives (three.js's ShadowMaterial): `color` at
	// `opacity` times the light its shadows take, blended over what is
	// behind; it receives shadows, is lit by nothing and reads no maps.
	Shadow_Only,
	// Added to what is behind (three.js's AdditiveBlending: sparks,
	// flames, glows, atmospheres), not blended over it: any material,
	// drawn with the transparent ones (depth tested, not written), its
	// colour times its opacity added.
	Additive,
	// The `color_map`'s colour is premultiplied by its alpha (a canvas's,
	// a GPU-rendered image's): divided by it after filtering, both
	// renderers alike.
	Premultiplied_Color_Map,
	// Its geometry's vertex colours (`Vertex.color`) times its colour and
	// their alpha times its opacity (three.js's vertexColors; glTF's
	// COLOR_0): interpolated in linear light, lines and points too.
	Vertex_Colors,
	// The surface is the reflector's (three.js's Reflector: a floor, a
	// table top, a wet street, a mirror on `Scene.reflector`'s plane): it
	// shows the scene mirrored there in place of the environment map's
	// reflection. How much and how sharp is the material's own, as for the
	// environment: its Fresnel (metalness, ior, a clear coat's layer), its
	// roughness blurring it more the farther its ray runs (sharp where
	// things touch the plane). Where the mirror shows nothing (past what it
	// drew) the environment does. The standard lit material's (not basic,
	// toon, a custom material, a particle or a shadow catcher); transmission
	// takes its place where both are set.
	Reflector,
}

Material_Flags :: bit_set[Material_Flag; u16]

Texture_Slot :: enum u8 {
	Color               = 0,
	Normal              = 1,
	Roughness           = 2,
	Emissive            = 3,
	Metalness           = 4,
	Ao                  = 5,
	Alpha               = 6,
	Clearcoat           = 7,
	Clearcoat_Roughness = 8,
	Clearcoat_Normal    = 9,
	Sheen_Color         = 10,
	Sheen_Roughness     = 11,
	Transmission        = 12,
	Thickness           = 13,
}

// UV set (0 or 1) and KHR_texture_transform for a texture slot; zero is the
// identity transform on UV set 0 (`scale = {0, 0}` means `{1, 1}`).
Texture_Transform :: struct {
	offset:    Vec2,
	rotation:  f32,
	scale:     Vec2,
	tex_coord: u8,
}

// MeshStandardMaterial (or MeshBasicMaterial with `.Basic`, MeshToonMaterial
// with `.Toon`), or a custom material with `shader` (shader.odin): then only
// `side`, `.Transparent`, `.Additive`, `params` and `shader_maps` apply.
Material :: struct {
	color:               Vec3, // sRGB
	metalness:           f32,
	roughness:           f32,
	emissive:            Vec3, // sRGB
	emissive_intensity:  f32,
	opacity:             f32,
	alpha_cutoff:        f32,
	// Particles: how far before an opaque surface they fade out (world
	// units; soft particles, by the frame's depth; 0: a hard edge).
	softness:            f32,
	// Particles: moved this far toward the camera along the ray to each
	// (world units; negative, away), as they look the same size in the
	// same place: a label pinned to a surface is drawn in front of it.
	depth_offset:        f32,
	// Particles: each faded by the share of a disc this many pixels in
	// radius about its position that the frame's depth leaves unhidden
	// (three.js's Lensflare: a sun's flare fades as a hull passes in front
	// of it; off the frame counts as hidden); 0: not faded. With a
	// `depth_offset` past the camera's distance the quads are drawn over
	// everything, as a flare's are, still probed at their positions.
	occlusion_radius:    f32,
	ao_map_intensity:    f32,
	// Line width (`.Lines`) or point size (`.Points`); 0 takes defaults
	// (0.03 world / 2 px for lines, 0.08 world / 4 px for points).
	size:                f32,
	// Inverted-hull cartoon outline thickness in world units (> 0 appends a
	// back-face extruded shell draw) and sRGB colour (default black).
	outline_width:       f32,
	outline_color:       Vec3,
	mode:                Draw_Mode,
	side:                Side,
	flags:               Material_Flags,
	color_map:           Texture_Id,
	normal_map:          Texture_Id,
	roughness_map:       Texture_Id, // its green channel (three.js's roughnessMap)
	emissive_map:        Texture_Id,
	metalness_map:       Texture_Id, // its blue channel (metalnessMap; glTF packs both in one)
	ao_map:              Texture_Id, // its red channel (three.js's aoMap; indirect light only)
	alpha_map:           Texture_Id, // its green channel times opacity (three.js's alphaMap; with .Transparent or .Alpha_Mask)
	// The normal map's tangent x and y scale (three.js's normalScale; 0:
	// 1, a negative y for a map with green down).
	normal_scale:        Vec2,
	color_transform:     Texture_Transform,
	normal_transform:    Texture_Transform,
	roughness_transform: Texture_Transform,
	emissive_transform:  Texture_Transform,
	metalness_transform: Texture_Transform,
	ao_transform:        Texture_Transform,
	alpha_transform:     Texture_Transform,
	// Where the maps are read: by the vertices' uvs, or projected along the
	// three axes and blended by the normal (triplanar mapping, for meshes
	// without uvs) from the object's position (the pattern moves with it)
	// or the world's. The slots' transforms apply to each projection.
	projection:          Map_Projection,
	// Triplanar: texture repeats per unit (0: 1), and how sharply the
	// projections hand over as the normal turns (the weights' power; 0: 4).
	projection_scale:    f32,
	projection_sharpness: f32,
	// MeshPhysicalMaterial's (glTF's KHR_materials_ior, _clearcoat,
	// _sheen): the index of refraction (0: 1.5), which sets a dielectric's
	// reflectance; a clear coat over the surface (0 to 1: none to full,
	// GGX with its own roughness, F0 0.04); sheen, a cloth's or velvet's
	// rim (sRGB, black: none; Charlie distribution with its roughness).
	ior:                 f32,
	clearcoat:           f32,
	clearcoat_roughness: f32,
	sheen_color:         Vec3, // sRGB
	sheen_roughness:     f32,
	// The layers' maps, three.js's: clear coat in red and its roughness in
	// green (times the factors), the coat's own normal map (and its scale,
	// 0: 1; without it the coat follows the surface's normal, not
	// `normal_map`), sheen colour in rgb (sRGB) and its roughness in alpha,
	// transmission in red, thickness in green. Each with its transform.
	clearcoat_map:                 Texture_Id,
	clearcoat_roughness_map:       Texture_Id,
	clearcoat_normal_map:          Texture_Id,
	clearcoat_normal_scale:        Vec2,
	sheen_color_map:               Texture_Id,
	sheen_roughness_map:           Texture_Id,
	transmission_map:              Texture_Id,
	thickness_map:                 Texture_Id,
	clearcoat_transform:           Texture_Transform,
	clearcoat_roughness_transform: Texture_Transform,
	clearcoat_normal_transform:    Texture_Transform,
	sheen_color_transform:         Texture_Transform,
	sheen_roughness_transform:     Texture_Transform,
	transmission_transform:        Texture_Transform,
	thickness_transform:           Texture_Transform,
	// Transmission (KHR_materials_transmission, _volume): how much light
	// passes through (0 to 1), seen through the surface as the frame drawn
	// before it (the opaque draws), refracted by the ior through
	// `thickness` (in the model's units; 0: thin), blurred by roughness,
	// tinted by the colour and absorbed toward `attenuation_color` (sRGB)
	// over `attenuation_distance` (0: none). three.js's
	// MeshPhysicalMaterial: transmissive draws come after the other opaque
	// ones, which they see; they do not see each other or transparent draws.
	transmission:        f32,
	thickness:           f32,
	attenuation_color:   Vec3,
	attenuation_distance: f32,
	// The environment's light on this material, diffuse and reflected, as
	// a share of the scene's (three.js's envMapIntensity; 0 means 1).
	env_intensity:       f32,
	shader:              Shader_Id,
	// The shader's parameters (`scene_params`, `scene_pack_params`).
	params:              Param_Range,
	// The shader's custom textures (`shader_texture` finds a name's slot):
	// mipmapped, repeating; 0 samples white.
	shader_maps:         [SHADER_MAPS]Texture_Id,
}

Map_Projection :: enum u8 {
	Uv,
	Object,
	World,
}

MAX_JOINTS :: 64

Joint_Range :: struct {
	first, count: u32,
}

Morph_Range :: struct {
	first, count: u32,
}

// One instance of an instanced draw (three.js's InstancedMesh): its local
// transform (multiplied on the right of `Draw.model`), optional sRGB tint
// (`color != {}` or `has_color` multiplies `Material.color` in linear space)
// and optional sRGB emissive (`emissive != {}` or `has_emissive` takes the
// place of `Material.emissive`, times its `emissive_intensity` and map as
// the material's is): the lit dots of an LED matrix, one material.
Instance :: struct {
	transform:    Mat4,
	color:        Vec3,
	emissive:     Vec3,
	has_color:    bool,
	has_emissive: bool,
}

Instance_Range :: struct {
	first, count: u32,
}

MATERIAL_DEFAULT :: Material{
	color              = {1, 1, 1},
	metalness          = 0,
	roughness          = 1,
	emissive_intensity = 1,
	opacity            = 1,
	alpha_cutoff       = 0.5,
	ao_map_intensity   = 1,
}

Draw :: struct {
	geometry: Geometry_Id,
	model:    Mat4,
	material: Material,
}

Scene :: struct {
	camera:                Camera,
	lights:                [dynamic]Light,
	draws:                 #soa[dynamic]Draw,
	// Equirectangular environment map (image-based lighting) and background.
	environment:           Texture_Id,
	environment_intensity: f32, // 0 means 1
	background:            Texture_Id,
	background_intensity:  f32, // 0 means 1
	background_blurriness: f32, // 0..1
	// What the frame is cleared to under everything (three.js's
	// scene.background as a Color, or the renderer's clear colour): sRGB
	// and alpha, its light tone-mapped with the frame's as a material's
	// colour is (as three.js's composer with an OutputPass does), not
	// fogged; a fog of the same colour fades into it. A tone mapping with
	// a toe darkens a dark one: #2a2a2a shows as #0b0b0b through .Neutral
	// (#464646 shows as #2a2a2a), #181818 through .ACES_Filmic, and stays
	// through .None, .Linear, .Reinhard and .AgX. The default, alpha 0,
	// leaves the frame transparent where nothing is drawn, to composite
	// over (the colour exactly); alpha 1 makes it opaque. A `background`
	// texture covers it.
	background_color:      Vec4,
	// Tone mapping (default .None) and exposure (0 means 1), plus scene fog.
	tone_mapping:          Tone_Mapping,
	tone_mapping_exposure: f32,
	// Bloom on its light, before tone mapping (bloom.odin; none by default).
	bloom:                 Bloom,
	fog:                   Fog,
	// The plane mirroring the scene for materials' `reflection` (none with
	// a zero normal).
	reflector:             Reflector,
	// Also draw the frame's depth (`software_depth`, `oplatgpu.depth` /
	// `read_depth`): per pixel, the depth both renderers test (reversed: 1
	// near, 0 far, 0 where nothing is) of the nearest opaque draw at its centre, as
	// `camera_project` gives a point's. For post effects (depth of field,
	// haze) and to know whether something hides a point (a flare, a label).
	depth:                 bool,
	// Custom materials' raw Odin-layout parameter bytes (16-byte aligned ranges).
	param_bytes:           [dynamic]u8,
	// Skinned draws' joint matrices: draw i's are joints[draw_joints[i].first:][:draw_joints[i].count].
	draw_joints:           [dynamic]Joint_Range,
	joints:                [dynamic]Mat4,
	// Morphed draws' target weights: draw i's are morph_weights[draw_morphs[i].first:][:draw_morphs[i].count].
	draw_morphs:           [dynamic]Morph_Range,
	// The draws at the shutter's opening (motion blur, `Camera.shutter`):
	// their models (`scene_set_draw_opened`; none, or zero: where they are,
	// moving only as the camera does), joints and weights (in the tables
	// above; none: as now).
	draw_opened:           [dynamic]Mat4,
	// An instanced draw's instances at the opening, row for row with its
	// own (a different count: they move only with the draw).
	draw_opened_instances: [dynamic]Instance_Range,
	draw_opened_joints:    [dynamic]Joint_Range,
	draw_opened_morphs:    [dynamic]Morph_Range,
	// Custom materials' parameters at shutter open (`scene_set_draw_opened_params`; unset: as now).
	draw_opened_params:    [dynamic]struct {
		r:   Param_Range,
		set: bool,
	},
	morph_weights:         [dynamic]f32,
	// Instanced draws' instances: draw i's are instances[draw_instances[i].first:][:draw_instances[i].count].
	draw_instances:        [dynamic]Instance_Range,
	instances:             [dynamic]Instance,
	// Per-frame line/point geometries (SCENE_GEO_BIT + index).
	path_geos:             [dynamic]Geometry,
	// Per-frame particles (`scene_particles`), by row.
	particles:             [dynamic]Particle,
	path_vertices:         [dynamic]Vertex,
	path_indices:          [dynamic]u32,
}

scene_clear :: proc(s: ^Scene) {
	s.camera = CAMERA_DEFAULT
	s.environment = 0
	s.environment_intensity = 0
	s.background = 0
	s.background_intensity = 0
	s.background_blurriness = 0
	s.background_color = {}
	s.tone_mapping = .None
	s.tone_mapping_exposure = 0
	s.bloom = {}
	s.fog = {}
	s.reflector = {}
	s.depth = false
	clear(&s.lights)
	clear(&s.draws)
	clear(&s.param_bytes)
	clear(&s.draw_joints)
	clear(&s.joints)
	clear(&s.draw_morphs)
	clear(&s.draw_opened)
	clear(&s.draw_opened_instances)
	clear(&s.draw_opened_joints)
	clear(&s.draw_opened_morphs)
	clear(&s.draw_opened_params)
	clear(&s.morph_weights)
	clear(&s.draw_instances)
	clear(&s.instances)
	clear(&s.path_geos)
	clear(&s.particles)
	clear(&s.path_vertices)
	clear(&s.path_indices)
}

// Per-frame LineSegments geometry in `s` from pairs of endpoints
// `(positions[2*i], positions[2*i+1])`, and their colours (sRGB and alpha,
// one a position; for a `.Vertex_Colors` material) when given.
scene_line_segments :: proc(s: ^Scene, positions: []Vec3, colors: []Vec4 = nil) -> Geometry_Id {
	n := (len(positions) / 2) * 2
	if n < 2 {
		return 0
	}
	first_v := u32(len(s.path_vertices))
	first_i := u32(len(s.path_indices))
	table_grow(&s.path_vertices, int(first_v) + n)
	table_grow_non_zero(&s.path_indices, int(first_i) + n)
	r: f32
	for i in 0 ..< n {
		p := positions[i]
		s.path_vertices[int(first_v) + i] = {position = p, normal = {0, 0, 1}, color = vertex_color(colors[i]) if i < len(colors) else {}}
		s.path_indices[int(first_i) + i] = u32(i)
		r = max(r, linalg.length(p))
	}
	id := SCENE_GEO_BIT + Geometry_Id(len(s.path_geos))
	append(&s.path_geos, Geometry{
		first_vertex = first_v,
		vertex_count = u32(n),
		first_index  = first_i,
		index_count  = u32(n),
		mode         = .Lines,
		radius       = r,
	})
	return id
}

// Per-frame connected polyline geometry in `s` as LineSegments, and its
// points' colours (sRGB and alpha; for a `.Vertex_Colors` material: a
// gradient along it) when given.
scene_polyline :: proc(s: ^Scene, positions: []Vec3, closed := false, colors: []Vec4 = nil) -> Geometry_Id {
	n := len(positions)
	if n < 2 {
		return 0
	}
	segs := n if closed else n - 1
	first_v := u32(len(s.path_vertices))
	first_i := u32(len(s.path_indices))
	table_grow(&s.path_vertices, int(first_v) + n)
	table_grow_non_zero(&s.path_indices, int(first_i) + segs * 2)
	r: f32
	for p, i in positions {
		s.path_vertices[int(first_v) + i] = {position = p, normal = {0, 0, 1}, color = vertex_color(colors[i]) if i < len(colors) else {}}
		r = max(r, linalg.length(p))
	}
	for i in 0 ..< segs {
		s.path_indices[int(first_i) + i * 2] = u32(i)
		s.path_indices[int(first_i) + i * 2 + 1] = u32((i + 1) % n)
	}
	id := SCENE_GEO_BIT + Geometry_Id(len(s.path_geos))
	append(&s.path_geos, Geometry{
		first_vertex = first_v,
		vertex_count = u32(n),
		first_index  = first_i,
		index_count  = u32(segs * 2),
		mode         = .Lines,
		radius       = r,
	})
	return id
}

// Per-frame TubeGeometry in `s`: a tube of `radius` swept along `points`
// (`radial_segments` around, its frame carried along the curve without
// twisting), capped unless `closed`. Triangles, lit and shaded like any mesh.
scene_tube :: proc(s: ^Scene, points: []Vec3, radius: f32 = 0.08, radial_segments := 12, closed := false) -> Geometry_Id {
	n := len(points)
	if n < 2 {
		return 0
	}
	rs := max(radial_segments, 3)
	r := max(radius, 1e-5)
	rings := n + (1 if closed else 0)
	caps := 0 if closed else 2
	first_v := u32(len(s.path_vertices))
	first_i := u32(len(s.path_indices))
	n_verts := rings * (rs + 1) + caps
	n_idx := (rings - 1) * rs * 6 + caps * rs * 3
	table_grow_non_zero(&s.path_vertices, int(first_v) + n_verts)
	table_grow_non_zero(&s.path_indices, int(first_i) + n_idx)
	verts := s.path_vertices[first_v:][:n_verts]
	idx := s.path_indices[first_i:][:n_idx]
	tangent :: proc(points: []Vec3, i: int, closed: bool) -> Vec3 {
		n := len(points)
		prev := points[(i - 1 + n) % n] if closed else points[max(i - 1, 0)]
		next := points[(i + 1) % n] if closed else points[min(i + 1, n - 1)]
		d := next - prev
		l := linalg.length(d)
		return d / l if l > 1e-6 else {0, 1, 0}
	}
	t0 := tangent(points, 0, closed)
	normal := linalg.normalize(linalg.cross(Vec3{0, 1, 0} if abs(t0.y) < 0.9 else Vec3{1, 0, 0}, t0))
	rad: f32
	for i in 0 ..< rings {
		p := points[i % n]
		t := tangent(points, i % n, closed)
		// The previous ring's normal, turned onto this tangent's plane.
		if proj := normal - t * linalg.dot(normal, t); linalg.length(proj) > 1e-5 {
			normal = linalg.normalize(proj)
		}
		binormal := linalg.cross(t, normal)
		for k in 0 ..= rs {
			u := f32(k) / f32(rs)
			nv := normal * math.cos(u * 2 * math.PI) + binormal * math.sin(u * 2 * math.PI)
			verts[i * (rs + 1) + k] = {position = p + nv * r, normal = nv, uv = {u, f32(i) / f32(rings - 1)}}
		}
		rad = max(rad, linalg.length(p) + r)
	}
	w := 0
	for i in 0 ..< rings - 1 {
		row0, row1 := u32(i * (rs + 1)), u32((i + 1) * (rs + 1))
		for k in 0 ..< rs {
			a, b := row0 + u32(k), row0 + u32(k + 1)
			c, d := row1 + u32(k), row1 + u32(k + 1)
			idx[w], idx[w + 1], idx[w + 2], idx[w + 3], idx[w + 4], idx[w + 5] = a, b, c, b, d, c
			w += 6
		}
	}
	if !closed {
		start, end := u32(rings * (rs + 1)), u32(rings * (rs + 1) + 1)
		last := u32((rings - 1) * (rs + 1))
		verts[start] = {position = points[0], normal = -t0, uv = {0.5, 0}}
		verts[end] = {position = points[n - 1], normal = tangent(points, n - 1, false), uv = {0.5, 1}}
		for k in 0 ..< rs {
			idx[w], idx[w + 1], idx[w + 2] = start, u32(k + 1), u32(k)
			idx[w + 3], idx[w + 4], idx[w + 5] = end, last + u32(k), last + u32(k + 1)
			w += 6
		}
	}
	id := SCENE_GEO_BIT + Geometry_Id(len(s.path_geos))
	append(&s.path_geos, Geometry{
		first_vertex = first_v,
		vertex_count = u32(n_verts),
		first_index  = first_i,
		index_count  = u32(n_idx),
		mode         = .Triangles,
		radius       = rad,
	})
	return id
}

// A particle: a camera-facing quad `size` (width, height: world units, or
// pixels with `.No_Size_Attenuation`; three.js's Sprite.scale) turned
// `rotation` radians in the view plane, its colour (sRGB) and opacity
// (clamped to 0..1) times its material's (and its `color_map`'s, the
// sprite). `offset` is the quad's centre from `position` in its width and
// height, x right and y up in the quad's turned frame: {0, 0} centred on
// it, {0, 0.5} its bottom edge's middle on it (a label's anchor), turning
// about it. `velocity` (world units a second, in the draw's frame) moves
// it while the camera's shutter is open (`Camera.shutter`, centred on the
// frame's moment): it is drawn smeared over the way it went, its light
// spread along it (a spark's streak), as the film would take it.
Particle :: struct {
	position: Vec3,
	size:     Vec2,
	color:    Vec4,
	rotation: f32,
	offset:   Vec2,
	velocity: Vec3,
}

// Per-frame particles in `s`: draw the geometry with a transparent (or
// `.Additive`) material, its `color_map` the sprite, `softness` to fade
// them into what they meet. Drawn unlit, farthest first when blended.
scene_particles :: proc(s: ^Scene, particles: []Particle) -> Geometry_Id {
	if len(particles) == 0 {
		return 0
	}
	first := u32(len(s.particles))
	append(&s.particles, ..particles)
	r: f32
	for p in particles {
		r = max(r, linalg.length(p.position) + linalg.length(p.size) * (0.5 + linalg.length(p.offset)))
	}
	id := SCENE_GEO_BIT + Geometry_Id(len(s.path_geos))
	append(&s.path_geos, Geometry{vertex_count = u32(len(particles)), sprite_table = first, mode = .Sprites, radius = r})
	return id
}

// Per-frame Points geometry in `s` from 3D positions, and their colours
// (sRGB and alpha; for a `.Vertex_Colors` material) when given. Points of
// their own sizes are particles (`scene_particles`).
scene_points :: proc(s: ^Scene, positions: []Vec3, colors: []Vec4 = nil) -> Geometry_Id {
	n := len(positions)
	if n == 0 {
		return 0
	}
	first_v := u32(len(s.path_vertices))
	first_i := u32(len(s.path_indices))
	table_grow(&s.path_vertices, int(first_v) + n)
	table_grow_non_zero(&s.path_indices, int(first_i) + n)
	r: f32
	for p, i in positions {
		s.path_vertices[int(first_v) + i] = {position = p, normal = {0, 0, 1}, color = vertex_color(colors[i]) if i < len(colors) else {}}
		s.path_indices[int(first_i) + i] = u32(i)
		r = max(r, linalg.length(p))
	}
	id := SCENE_GEO_BIT + Geometry_Id(len(s.path_geos))
	append(&s.path_geos, Geometry{
		first_vertex = first_v,
		vertex_count = u32(n),
		first_index  = first_i,
		index_count  = u32(n),
		mode         = .Points,
		radius       = r,
	})
	return id
}

// Stores raw Odin-layout parameter bytes for a custom material this frame
// (`Material.params`), 16-byte aligned.
scene_params_bytes :: proc(s: ^Scene, bytes: []u8) -> Param_Range {
	n := len(bytes)
	if n == 0 {
		return {}
	}
	old := len(s.param_bytes)
	alias_off := -1
	if old > 0 {
		base := uintptr(raw_data(s.param_bytes))
		src := uintptr(raw_data(bytes))
		if src >= base && src - base + uintptr(n) <= uintptr(old) {
			alias_off = int(src - base)
		}
	}
	off := (old + 15) & ~int(15)
	table_grow_non_zero(&s.param_bytes, off + n)
	if off > old {
		slice.zero(s.param_bytes[old:off])
	}
	src_slice := s.param_bytes[alias_off:][:n] if alias_off >= 0 else bytes
	copy(s.param_bytes[off:], src_slice)
	return {u32(off), u32(n)}
}

// Stores an Odin parameter struct value for a custom material this frame.
scene_params :: proc(s: ^Scene, value: $T) -> Param_Range {
	v := value
	return scene_params_bytes(s, ([^]u8)(&v)[:size_of(T)])
}

// Packs named parameter values into `s.param_bytes` for shader `id`.
scene_pack_params :: proc(s: ^Scene, shaders: ^Shaders, id: Shader_Id, values: ..Param) -> Param_Range {
	sz := shader_params_size(shaders, id)
	if sz == 0 {
		return {}
	}
	old := len(s.param_bytes)
	off := (old + 15) & ~int(15)
	table_grow_non_zero(&s.param_bytes, off + sz)
	slice.zero(s.param_bytes[old:][:off - old + sz])
	shader_pack_params(shaders, id, s.param_bytes[off:][:sz], ..values)
	return {u32(off), u32(sz)}
}

// Clones `base` (when matching `shader_params_size`) and applies `overrides` at shutter open.
scene_pack_opened_params :: proc(s: ^Scene, shaders: ^Shaders, id: Shader_Id, base: Param_Range, overrides: ..Param) -> Param_Range {
	sz := shader_params_size(shaders, id)
	if sz == 0 {
		return {}
	}
	old := len(s.param_bytes)
	off := (old + 15) & ~int(15)
	table_grow_non_zero(&s.param_bytes, off + sz)
	if off > old {
		slice.zero(s.param_bytes[old:off])
	}
	dst := s.param_bytes[off:][:sz]
	if int(base.size) == sz && int(base.offset) + sz <= old {
		copy(dst, s.param_bytes[base.offset:][:sz])
	} else {
		slice.zero(dst)
	}
	shader_pack_params(shaders, id, dst, ..overrides)
	return {u32(off), u32(sz)}
}

// Keeps joint matrices in `s.joints` this frame.
scene_joints :: proc(s: ^Scene, matrices: []Mat4) -> Joint_Range {
	if len(matrices) == 0 {
		return {}
	}
	first := len(s.joints)
	table_grow_non_zero(&s.joints, first + len(matrices))
	copy(s.joints[first:], matrices)
	return {u32(first), u32(len(matrices))}
}

// Draw `di`'s model at the shutter's opening (motion blur) this frame.
scene_set_draw_opened :: proc(s: ^Scene, di: int, model: Mat4) {
	draw_table_set(&s.draw_opened, di, model)
}

// Draw `di`'s instances at the shutter's opening (motion blur), from
// `scene_instances`, row for row with its own.
scene_set_draw_opened_instances :: proc(s: ^Scene, di: int, r: Instance_Range) {
	if r.count > 0 {
		draw_table_set(&s.draw_opened_instances, di, r)
	}
}

// Draw `di`'s instances at the shutter's opening (nil: none).
scene_draw_opened_instances :: proc "contextless" (s: ^Scene, di: int) -> []Instance {
	if di < 0 || di >= len(s.draw_opened_instances) {
		return nil
	}
	r := s.draw_opened_instances[di]
	if r.count == 0 || int(r.first + r.count) > len(s.instances) {
		return nil
	}
	return s.instances[r.first:][:r.count]
}

// Draw `di`'s model at the shutter's opening: zero when it has none.
scene_draw_opened :: #force_inline proc "contextless" (s: ^Scene, di: int) -> Mat4 {
	return s.draw_opened[di] if di >= 0 && di < len(s.draw_opened) else {}
}

// Associates `r` with draw `di` for this frame.
scene_set_draw_joints :: proc(s: ^Scene, di: int, r: Joint_Range) {
	if r.count > 0 {
		draw_table_set(&s.draw_joints, di, r)
	}
}

// Draw `di`'s joints at the shutter's opening (motion blur), from
// `scene_joints` as its current ones.
scene_set_draw_opened_joints :: proc(s: ^Scene, di: int, r: Joint_Range) {
	if r.count > 0 {
		draw_table_set(&s.draw_opened_joints, di, r)
	}
}

// Sets draw `di`'s custom shader parameters at shutter opening (`position()` runs twice).
scene_set_draw_opened_params :: proc(s: ^Scene, di: int, r: Param_Range) {
	if di >= 0 {
		draw_table_set(&s.draw_opened_params, di, type_of(s.draw_opened_params[0]){r = r, set = true})
	}
}

// Draw `di`'s parameters at shutter opening (`ok` false when unset).
scene_draw_opened_params :: #force_inline proc "contextless" (s: ^Scene, di: int) -> (r: Param_Range, ok: bool) {
	if di < 0 || di >= len(s.draw_opened_params) {
		return
	}
	entry := s.draw_opened_params[di]
	return entry.r, entry.set
}

// Draw `di`'s joint matrices (nil when unskinned).
scene_draw_joints :: #force_inline proc "contextless" (s: ^Scene, di: int) -> []Mat4 {
	return joints_of(s, s.draw_joints[:], di)
}

// Draw `di`'s joint matrices at the shutter's opening (nil: as now).
scene_draw_opened_joints :: #force_inline proc "contextless" (s: ^Scene, di: int) -> []Mat4 {
	return joints_of(s, s.draw_opened_joints[:], di)
}

@(private = "file")
joints_of :: #force_inline proc "contextless" (s: ^Scene, ranges: []Joint_Range, di: int) -> []Mat4 {
	if di < 0 || di >= len(ranges) {
		return nil
	}
	r := ranges[di]
	if r.count == 0 || int(r.first + r.count) > len(s.joints) {
		return nil
	}
	return s.joints[r.first:][:r.count]
}

// Sets draw `di`'s entry of a per-draw table, growing it to hold it (the
// draws before without one).
@(private = "file")
draw_table_set :: proc(table: ^[dynamic]$T, di: int, value: T) {
	if len(table) <= di {
		old := len(table)
		table_grow_non_zero(table, di + 1)
		for i in old ..< di {
			table[i] = {}
		}
	}
	table[di] = value
}

// Keeps morph target weights in `s.morph_weights` this frame.
scene_morphs :: proc(s: ^Scene, weights: []f32) -> Morph_Range {
	has_nonzero := false
	for w in weights {
		if w != 0 {
			has_nonzero = true
			break
		}
	}
	if !has_nonzero {
		return {}
	}
	first := len(s.morph_weights)
	table_grow_non_zero(&s.morph_weights, first + len(weights))
	copy(s.morph_weights[first:], weights)
	return {u32(first), u32(len(weights))}
}

// Associates morph weights `r` with draw `di` for this frame.
scene_set_draw_morphs :: proc(s: ^Scene, di: int, r: Morph_Range) {
	if r.count > 0 {
		draw_table_set(&s.draw_morphs, di, r)
	}
}

// Draw `di`'s morph weights at the shutter's opening (motion blur), from
// `scene_morphs` as its current ones.
scene_set_draw_opened_morphs :: proc(s: ^Scene, di: int, r: Morph_Range) {
	if r.count > 0 {
		draw_table_set(&s.draw_opened_morphs, di, r)
	}
}

// Draw `di`'s morph target weights (nil when unmorphed).
scene_draw_morphs :: #force_inline proc "contextless" (s: ^Scene, di: int) -> []f32 {
	return morphs_of(s, s.draw_morphs[:], di)
}

// Draw `di`'s morph target weights at the shutter's opening (nil: as now).
scene_draw_opened_morphs :: #force_inline proc "contextless" (s: ^Scene, di: int) -> []f32 {
	return morphs_of(s, s.draw_opened_morphs[:], di)
}

@(private = "file")
morphs_of :: #force_inline proc "contextless" (s: ^Scene, ranges: []Morph_Range, di: int) -> []f32 {
	if di < 0 || di >= len(ranges) {
		return nil
	}
	r := ranges[di]
	if r.count == 0 || int(r.first + r.count) > len(s.morph_weights) {
		return nil
	}
	return s.morph_weights[r.first:][:r.count]
}

// Keeps instance transforms and colours in `s.instances` this frame.
scene_instances :: proc(s: ^Scene, items: []Instance) -> Instance_Range {
	if len(items) == 0 {
		return {}
	}
	first := len(s.instances)
	table_grow_non_zero(&s.instances, first + len(items))
	copy(s.instances[first:], items)
	return {u32(first), u32(len(items))}
}

// Associates instances `r` with draw `di` for this frame.
scene_set_draw_instances :: proc(s: ^Scene, di: int, r: Instance_Range) {
	if r.count > 0 {
		draw_table_set(&s.draw_instances, di, r)
	}
}

// Draw `di`'s instances (nil when not instanced).
scene_draw_instances :: #force_inline proc "contextless" (s: ^Scene, di: int) -> []Instance {
	if di < 0 || di >= len(s.draw_instances) {
		return nil
	}
	r := s.draw_instances[di]
	if r.count == 0 || int(r.first + r.count) > len(s.instances) {
		return nil
	}
	return s.instances[r.first:][:r.count]
}

// The draws' materials, one column of the table.
scene_materials :: proc "contextless" (s: ^Scene) -> []Material {
	return s.draws.material[:len(s.draws)]
}

scene_destroy :: proc(s: ^Scene) {
	delete(s.lights)
	delete(s.draws)
	delete(s.param_bytes)
	delete(s.draw_joints)
	delete(s.joints)
	delete(s.draw_morphs)
	delete(s.draw_opened)
	delete(s.draw_opened_instances)
	delete(s.draw_opened_joints)
	delete(s.draw_opened_morphs)
	delete(s.draw_opened_params)
	delete(s.morph_weights)
	delete(s.draw_instances)
	delete(s.instances)
	delete(s.path_geos)
	delete(s.particles)
	delete(s.path_vertices)
	delete(s.path_indices)
	s^ = {}
}

// One instance of a draw as the vertex stage reads it (o3d.vert's
// `Instance_Rows`, std430): its model, normal matrix and
// model at the shutter's opening by their columns (a buffer element holds
// no matrices), the linear colour the material's is multiplied by (white:
// none; w the instance's index, three.js's instanceId) and the linear
// emissive, times the material's intensity, in place of the material's
// when w is 1. A draw without instances is one row of its own model.
Instance_Row :: struct {
	model:    [4]Vec4,
	normal:   [3]Vec4,
	opened:   [4]Vec4,
	tint:     Vec4,
	emissive: Vec4,
}
#assert(size_of(Instance_Row) == 208)

// A draw's bounds in the world over its instances (`centre`, `radius`;
// radius < 0: nothing to draw) and its geometry's sphere about its origin
// before an instance's model scales it (`local`).
Draw_Bound :: struct {
	centre: Vec3,
	radius: f32,
	local:  f32,
}

// Per-frame expanded draws and camera-facing quad geometries for
// outlines, LineSegments, Points and exact shapes, and every draw's
// instance rows and bounds, shared by the software renderer and `o3d/oplatgpu`
// (zero warm-frame allocations).
Expanded_Draws :: struct {
	scene:       Scene,
	geos:        [dynamic]Geometry,
	vertices:    [dynamic]Vertex,
	indices:     [dynamic]u32,
	// Each drawn draw's instances (`expand_draws`' scene's, by draw): its
	// range of `rows`, and its bounds.
	rows:        [dynamic]Instance_Row,
	row_count:   int, // the rows filled (`rows` may hold more)
	draw_rows:   [dynamic]Instance_Range,
	bounds:      [dynamic]Draw_Bound,
	// Whether a draw's instances carry colours or emissives of their own.
	tinted:      [dynamic]bool,
	// An expanded draw's own row's index (instanceId): the instance an
	// exact shape's, a line's or a point's draw was expanded from; -1: an
	// outline's instances, not tinted.
	row_ids:     [dynamic]i32,
	// Scratch: a blended draw's instances by depth.
	row_keys:    [dynamic]u64,
	row_sorted:  [dynamic]Instance_Row,
	posed_verts: [dynamic]Vertex,
	// The drawn particle quads' rows, one a quad.
	sprite_rows: [dynamic]Sprite_Row,
	// Scratch: particles by distance, to draw the farthest first.
	sprite_keys: [dynamic]Sprite_Key,
}

// A drawn particle quad's colour (sRGB, times the material's) and opacity,
// where its visibility is probed (`Material.occlusion_radius`): the
// particle's position on the frame (pixels from the top left), its depth,
// and the disc's radius (0: not probed); and its smear over the shutter:
// how far it moved in its sprite's uv, and how many moments its pixels
// average (1: none; the quad grown to hold the sprite's whole way).
Sprite_Row :: struct {
	color:  Vec4,
	probe:  Vec4,
	motion: Vec4,
}

// The most moments a smeared particle's pixels average (one a pixel of its
// way on the frame, up to this).
SMEAR_TAPS :: 64

@(private)
Sprite_Key :: struct {
	distance: f32,
	row:      u32,
}

expanded_draws_destroy :: proc(e: ^Expanded_Draws) {
	scene_destroy(&e.scene)
	delete(e.geos)
	delete(e.vertices)
	delete(e.indices)
	delete(e.posed_verts)
	delete(e.sprite_rows)
	delete(e.sprite_keys)
	delete(e.rows)
	delete(e.draw_rows)
	delete(e.bounds)
	delete(e.tinted)
	delete(e.row_ids)
	delete(e.row_keys)
	delete(e.row_sorted)
	e^ = {}
}

geometry_get_any :: proc "contextless" (g: ^Geometries, exp: ^Expanded_Draws, id: Geometry_Id) -> (Geometry, bool) {
	if id >= DYNAMIC_GEO_BIT {
		idx := int(id - DYNAMIC_GEO_BIT)
		if exp == nil || idx < 0 || idx >= len(exp.geos) {
			return {}, false
		}
		return exp.geos[idx], true
	}
	return geometry_get(g, id)
}

geometry_mesh_any :: proc "contextless" (g: ^Geometries, exp: ^Expanded_Draws, id: Geometry_Id) -> (vertices: []Vertex, indices: []u32, ok: bool) {
	if id >= DYNAMIC_GEO_BIT {
		geo := geometry_get_any(g, exp, id) or_return
		return exp.vertices[geo.first_vertex:][:geo.vertex_count], exp.indices[geo.first_index:][:geo.index_count], true
	}
	return geometry_mesh(g, id)
}

@(private = "file")
scene_geometry_get :: proc "contextless" (scene: ^Scene, g: ^Geometries, id: Geometry_Id) -> (Geometry, bool) {
	if id >= SCENE_GEO_BIT && id < DYNAMIC_GEO_BIT {
		idx := int(id - SCENE_GEO_BIT)
		if idx < 0 || idx >= len(scene.path_geos) {
			return {}, false
		}
		return scene.path_geos[idx], true
	}
	return geometry_get(g, id)
}

@(private = "file")
scene_geometry_mesh :: proc "contextless" (scene: ^Scene, g: ^Geometries, id: Geometry_Id) -> (vertices: []Vertex, indices: []u32, ok: bool) {
	if id >= SCENE_GEO_BIT && id < DYNAMIC_GEO_BIT {
		geo := scene_geometry_get(scene, g, id) or_return
		return scene.path_vertices[geo.first_vertex:][:geo.vertex_count], scene.path_indices[geo.first_index:][:geo.index_count], true
	}
	return geometry_mesh(g, id)
}

// A particle draw's quads (per instance), the farthest first unless they
// add, each with its row in `exp.sprite_rows`.
@(private = "file")
expand_particles :: proc(exp: ^Expanded_Draws, scene: ^Scene, d: Draw, geo: Geometry, insts: []Instance, view_proj: Mat4, cam_right, cam_up, cam_back: Vec3, scale_px: f32, frame: Vec2, draws: ^#soa[dynamic]Draw) {
	rows := scene.particles[geo.sprite_table:][:geo.vertex_count]
	px_space := .No_Size_Attenuation in d.material.flags
	offset := d.material.depth_offset
	eye := scene.camera.position
	near := scene.camera.near if scene.camera.near > 0 else 0.1
	probe_radius := max(d.material.occlusion_radius, 0)
	shutter := max(scene.camera.shutter, 0)
	default_inst := [1]Instance{{transform = linalg.MATRIX4F32_IDENTITY}}
	run_insts := insts if len(insts) > 0 else default_inst[:]
	base_lin := linear(d.material.color)
	for inst in run_insts {
		M := d.model * inst.transform if len(insts) > 0 else d.model
		m_scale := mat_scale(M)
		// World positions, and the order to draw them in.
		clear(&exp.sprite_keys)
		for p, i in rows {
			w := (M * Vec4{p.position.x, p.position.y, p.position.z, 1}).xyz
			clip := view_proj * Vec4{w.x, w.y, w.z, 1}
			append(&exp.sprite_keys, Sprite_Key{distance = clip.w if !scene.camera.orthographic else -clip.z, row = u32(i)})
		}
		if .Additive not_in d.material.flags {
			slice.stable_sort_by(exp.sprite_keys[:], proc(a, b: Sprite_Key) -> bool {return a.distance > b.distance})
		}
		first_v := u32(len(exp.vertices))
		first_i := u32(len(exp.indices))
		first_row := u32(len(exp.sprite_rows))
		r_max: f32
		for key in exp.sprite_keys {
			p := rows[key.row]
			w := (M * Vec4{p.position.x, p.position.y, p.position.z, 1}).xyz
			half: Vec2
			if px_space {
				w_clip := (view_proj * Vec4{w.x, w.y, w.z, 1}).w if !scene.camera.orthographic else 1
				half = 0.5 * p.size * max(w_clip, 1e-4) * scale_px
			} else {
				half = 0.5 * p.size * m_scale
			}
			c, sn := math.cos(p.rotation), math.sin(p.rotation)
			rx := (cam_right * c + cam_up * sn) * half.x
			uy := (cam_up * c - cam_right * sn) * half.y
			centre := w + (rx * p.offset.x + uy * p.offset.y) * 2
			// Its way over the shutter, as the frame sees it: the ends
			// projected, their displacement back in the quad's plane at its
			// depth, in the sprite's uv (1: its width, its height).
			motion: Vec2
			taps := 1
			if shutter > 0 && p.velocity != {} {
				m := (M * Vec4{p.velocity.x, p.velocity.y, p.velocity.z, 0}).xyz * shutter
				c0 := view_proj * Vec4{w.x - m.x * 0.5, w.y - m.y * 0.5, w.z - m.z * 0.5, 1}
				c1 := view_proj * Vec4{w.x + m.x * 0.5, w.y + m.y * 0.5, w.z + m.z * 0.5, 1}
				if c0.w > 1e-6 && c1.w > 1e-6 && half.x > 1e-6 && half.y > 1e-6 {
					depth := (view_proj * Vec4{w.x, w.y, w.z, 1}).w if !scene.camera.orthographic else 1
					px := (c1.xy / c1.w - c0.xy / c0.w) * frame * 0.5
					way := px * scale_px * depth
					motion = {(way.x * c + way.y * sn) / (2 * half.x), (way.y * c - way.x * sn) / (2 * half.y)}
					taps = min(1 + int(math.ceil(linalg.length(px))), SMEAR_TAPS)
				}
			}
			// The quad over the sprite's whole way (its uv past 0..1).
			lo, hi := Vec2{0, 0}, Vec2{1, 1}
			if taps > 1 {
				lo, hi = -0.5 * linalg.abs(motion), 1 + 0.5 * linalg.abs(motion)
			}
			at :: #force_inline proc "contextless" (centre, rx, uy: Vec3, uv: Vec2) -> Vec3 {
				return centre + rx * (2 * uv.x - 1) + uy * (2 * uv.y - 1)
			}
			uvs := [4]Vec2{lo, {hi.x, lo.y}, hi, {lo.x, hi.y}}
			corners := [4]Vec3{at(centre, rx, uy, uvs[0]), at(centre, rx, uy, uvs[1]), at(centre, rx, uy, uvs[2]), at(centre, rx, uy, uvs[3])}
			if offset != 0 {
				if scene.camera.orthographic {
					for &v in corners {
						v += cam_back * offset
					}
				} else {
					// Scaled about the eye, so the same on screen; not past
					// the near plane.
					along := linalg.dot(eye - w, cam_back)
					k := max(1 - offset / max(linalg.length(w - eye), 1e-6), near * 1.001 / max(along, 1e-6))
					for &v in corners {
						v = eye + (v - eye) * k
					}
				}
			}
			base := u32(len(exp.vertices)) - first_v
			append(&exp.vertices, Vertex{position = corners[0], normal = cam_back, uv = uvs[0]}, Vertex{position = corners[1], normal = cam_back, uv = uvs[1]}, Vertex{position = corners[2], normal = cam_back, uv = uvs[2]}, Vertex{position = corners[3], normal = cam_back, uv = uvs[3]})
			append(&exp.indices, base, base + 1, base + 2, base, base + 2, base + 3)
			row := Sprite_Row{color = p.color, motion = {motion.x, motion.y, f32(taps), 0}}
			if probe_radius > 0 {
				// Behind the camera: off the frame.
				row.probe = {-1e6, -1e6, -1, probe_radius}
				clip := view_proj * Vec4{w.x, w.y, w.z, 1}
				if clip.w > 0 && (!scene.camera.orthographic || clip.z <= clip.w) {
					row.probe.xyz = {(clip.x / clip.w * 0.5 + 0.5) * frame.x, (0.5 - clip.y / clip.w * 0.5) * frame.y, clip.z / clip.w}
				}
			}
			append(&exp.sprite_rows, row)
			for v in corners {
				r_max = max(r_max, linalg.length(v))
			}
		}
		append(&exp.geos, Geometry{first_vertex = first_v, vertex_count = u32(len(exp.vertices)) - first_v, first_index = first_i, index_count = u32(len(exp.indices)) - first_i, mode = .Sprites, sprite_table = first_row, radius = r_max})
		// Unlit, always blended (each particle's own opacity) or added.
		mat := instance_material(d.material, base_lin, inst)
		mat.mode = .Sprites
		mat.flags += {.Basic, .Transparent}
		mat.flags -= {.Vertex_Colors, .Shadow_Only}
		append(draws, Draw{geometry = DYNAMIC_GEO_BIT + Geometry_Id(len(exp.geos) - 1), model = linalg.MATRIX4F32_IDENTITY, material = mat})
	}
}

@(private = "file")
effective_draw_mode :: #force_inline proc "contextless" (m: Material, geo: Geometry) -> Draw_Mode {
	return m.mode if m.mode != .Triangles else geo.mode
}

// Expands inverted-hull outlines (`outline_width > 0`) into back-face
// extruded shells, `.Lines` / `.Points` draws into camera-facing quad
// triangles, and `.Curves` draws' quads grown by half a pixel for the view
// (`dilate_curve_quads`) in `exp`, each instance of these its own draw,
// returning `scene` unchanged when no draw uses outlines, lines, points or
// curves; then every drawn draw's instance rows and bounds
// (`Expanded_Draws.rows`, `instance_rows`). An instanced mesh stays one
// draw of its instances.
expand_draws :: proc(exp: ^Expanded_Draws, scene: ^Scene, geos: ^Geometries, view, proj: Mat4, width, height: int) -> ^Scene {
	clear(&exp.geos)
	clear(&exp.vertices)
	clear(&exp.indices)
	clear(&exp.sprite_rows)
	clear(&exp.row_ids)
	need_expand := len(scene.path_geos) > 0
	if !need_expand {
		for i in 0 ..< len(scene.draws) {
			d := &scene.draws[i]
			if geo, ok := scene_geometry_get(scene, geos, d.geometry); ok {
				if effective_draw_mode(d.material, geo) != .Triangles || (d.material.outline_width > 0 && d.material.side == .Front) {
					need_expand = true
					break
				}
			}
		}
	}
	if !need_expand {
		instance_rows(exp, scene, geos, view)
		return scene
	}
	out := &exp.scene
	scene_clear(out)
	out.camera = scene.camera
	out.environment = scene.environment
	out.environment_intensity = scene.environment_intensity
	out.background = scene.background
	out.background_intensity = scene.background_intensity
	out.background_blurriness = scene.background_blurriness
	out.background_color = scene.background_color
	out.tone_mapping = scene.tone_mapping
	out.tone_mapping_exposure = scene.tone_mapping_exposure
	out.bloom = scene.bloom
	out.fog = scene.fog
	out.reflector = scene.reflector
	out.depth = scene.depth
	append(&out.lights, ..scene.lights[:])
	append(&out.param_bytes, ..scene.param_bytes[:])
	append(&out.joints, ..scene.joints[:])
	append(&out.morph_weights, ..scene.morph_weights[:])
	// The instances as they are: an instanced mesh's draw keeps its ranges.
	append(&out.instances, ..scene.instances[:])

	view_proj := proj * view
	view_rows := Row_Mat4(view)
	cam_right, cam_up := view_rows[0].xyz, view_rows[1].xyz
	cam_back := view_rows[2].xyz // points toward camera in view space
	scale_px := 2.0 / (f32(max(height, 1)) * max(proj[1, 1], 1e-6))

	for di in 0 ..< len(scene.draws) {
		d := scene.draws[di]
		geo, ok := scene_geometry_get(scene, geos, d.geometry)
		if !ok {
			continue
		}
		j_range := scene.draw_joints[di] if di < len(scene.draw_joints) else Joint_Range{}
		m_range := scene.draw_morphs[di] if di < len(scene.draw_morphs) else Morph_Range{}
		oj_range := scene.draw_opened_joints[di] if di < len(scene.draw_opened_joints) else Joint_Range{}
		op_range, has_op := scene_draw_opened_params(scene, di)
		om_range := scene.draw_opened_morphs[di] if di < len(scene.draw_opened_morphs) else Morph_Range{}
		d_opened := scene_draw_opened(scene, di)
		insts := scene_draw_instances(scene, di)
		opened_insts := scene_draw_opened_instances(scene, di)
		if len(opened_insts) != len(insts) {
			opened_insts = nil
		}
		mode := effective_draw_mode(d.material, geo)
		if mode == .Curves && geo.mode != .Curves {
			// Asked of geometry without curves: its triangles as they are.
			mode = .Triangles
			d.material.mode = .Triangles
		}
		if mode == .Curves {
			// The cover quads grown for this view, per instance.
			src_v, src_i, _ := scene_geometry_mesh(scene, geos, d.geometry)
			default_inst := [1]Instance{{transform = linalg.MATRIX4F32_IDENTITY}}
			run_insts := insts if len(insts) > 0 else default_inst[:]
			base_lin := linear(d.material.color)
			for inst, k in run_insts {
				M := d.model * inst.transform if len(insts) > 0 else d.model
				first_v := u32(len(exp.vertices))
				first_i := u32(len(exp.indices))
				table_grow_non_zero(&exp.vertices, int(first_v) + len(src_v))
				dst := exp.vertices[first_v:]
				dilate_curve_quads(src_v, dst, view_proj * M, width, height)
				r_max: f32
				for v in dst {
					r_max = max(r_max, linalg.length(v.position))
				}
				append(&exp.indices, ..src_i)
				dyn := geo
				dyn.first_vertex, dyn.first_index = first_v, first_i
				dyn.skinned, dyn.morph_targets, dyn.radius = false, 0, r_max
				append(&exp.geos, dyn)
				mat := instance_material(d.material, base_lin, inst)
				mat.mode = .Curves
				opened_set(out, len(out.draws), instance_opened(d.model, d_opened, opened_insts, k, inst.transform if len(insts) > 0 else 1))
				row_id_set(exp, len(out.draws), i32(k))
				append(&out.draws, Draw{geometry = DYNAMIC_GEO_BIT + Geometry_Id(len(exp.geos) - 1), model = M, material = mat})
			}
			continue
		}
		if mode == .Sprites {
			if geo.mode == .Sprites && d.geometry >= SCENE_GEO_BIT {
				expand_particles(exp, scene, d, geo, insts, view_proj, cam_right, cam_up, cam_back, scale_px, {f32(width), f32(height)}, &out.draws)
			}
			continue
		}
		if mode == .Triangles {
			src_geo := d.geometry
			if d.geometry >= SCENE_GEO_BIT {
				// A per-frame mesh (scene_tube): into the expanded geometry the
				// renderers draw.
				src_v, src_i, _ := scene_geometry_mesh(scene, geos, d.geometry)
				first_v := u32(len(exp.vertices))
				first_i := u32(len(exp.indices))
				append(&exp.vertices, ..src_v)
				append(&exp.indices, ..src_i)
				d.geometry = DYNAMIC_GEO_BIT + Geometry_Id(len(exp.geos))
				append(&exp.geos, Geometry{first_vertex = first_v, vertex_count = u32(len(src_v)), first_index = first_i, index_count = u32(len(src_i)), radius = geo.radius})
			}
			outline_geo_id := Geometry_Id(0)
			if d.material.outline_width > 0 && d.material.side == .Front {
				raw_verts, raw_idx, m_ok := scene_geometry_mesh(scene, geos, src_geo)
				if m_ok && len(raw_verts) > 0 && len(raw_idx) > 0 {
					skin := geometry_skin(geos, d.geometry) if d.geometry < SCENE_GEO_BIT else nil
					joints := scene_draw_joints(scene, di)
					skinned := len(skin) > 0 && len(joints) > 0
					active_buf: [MAX_MORPH_TARGETS]Active_Morph = ---
					na := active_morphs(geo, scene_draw_morphs(scene, di), &active_buf) if d.geometry < SCENE_GEO_BIT else 0
					morphed := na > 0 && geos != nil && len(geos.morph_deltas) > 0
					deltas := geos.morph_deltas[:] if geos != nil else nil
					m_scale := max(mat_scale(d.model), 1e-4)
					local_off := d.material.outline_width / m_scale
					first_v := u32(len(exp.vertices))
					first_i := u32(len(exp.indices))
					table_grow_non_zero(&exp.vertices, int(first_v) + len(raw_verts))
					table_grow_non_zero(&exp.indices, int(first_i) + len(raw_idx))
					r_max: f32
					for vtx, vi in raw_verts {
						v := vtx
						if morphed {
							v.position, v.normal = morph_vertex(v, u32(vi), deltas, active_buf[:na])
						}
						if skinned {
							v.position, v.normal = skin_vertex(v, skin[vi], joints)
						}
						nlen := linalg.length(v.normal)
						n_dir := v.normal / nlen if nlen > 1e-6 else Vec3{0, 1, 0}
						v.position += n_dir * local_off
						exp.vertices[int(first_v) + vi] = v
						r_max = max(r_max, linalg.length(v.position))
					}
					copy(exp.indices[first_i:], raw_idx)
					outline_geo_id = DYNAMIC_GEO_BIT + Geometry_Id(len(exp.geos))
					append(&exp.geos, Geometry{
						first_vertex = first_v,
						vertex_count = u32(len(raw_verts)),
						first_index  = first_i,
						index_count  = u32(len(raw_idx)),
						radius       = r_max,
					})
				}
			}
			outline_mat := MATERIAL_DEFAULT
			outline_mat.color = d.material.outline_color
			outline_mat.opacity = d.material.opacity
			outline_mat.side = .Back
			outline_mat.flags = {.Basic} + ({.Transparent} if .Transparent in d.material.flags else {})
			if len(insts) == 0 {
				ei := len(out.draws)
				append(&out.draws, d)
				scene_set_draw_joints(out, ei, j_range)
				scene_set_draw_morphs(out, ei, m_range)
				scene_set_draw_opened_joints(out, ei, oj_range)
				scene_set_draw_opened_morphs(out, ei, om_range)
				if has_op {
					scene_set_draw_opened_params(out, ei, op_range)
				}
				opened_set(out, ei, d_opened)
				if outline_geo_id != 0 {
					opened_set(out, len(out.draws), d_opened)
					append(&out.draws, Draw{geometry = outline_geo_id, model = d.model, material = outline_mat})
				}
			} else {
				// One draw of its instances, as their rows place them; its
				// outline too, its instances not tinted.
				ei := len(out.draws)
				append(&out.draws, d)
				scene_set_draw_instances(out, ei, scene.draw_instances[di])
				if opened_insts != nil {
					scene_set_draw_opened_instances(out, ei, scene.draw_opened_instances[di])
				}
				scene_set_draw_joints(out, ei, j_range)
				scene_set_draw_morphs(out, ei, m_range)
				scene_set_draw_opened_joints(out, ei, oj_range)
				scene_set_draw_opened_morphs(out, ei, om_range)
				if has_op {
					scene_set_draw_opened_params(out, ei, op_range)
				}
				opened_set(out, ei, d_opened)
				if outline_geo_id != 0 {
					oi := len(out.draws)
					opened_set(out, oi, d_opened)
					append(&out.draws, Draw{geometry = outline_geo_id, model = d.model, material = outline_mat})
					scene_set_draw_instances(out, oi, scene.draw_instances[di])
					if opened_insts != nil {
						scene_set_draw_opened_instances(out, oi, scene.draw_opened_instances[di])
					}
					row_id_set(exp, oi, -1)
				}
			}
			continue
		}

		// .Lines or .Points: pose local vertices (morph, then skin) once per draw.
		raw_verts, raw_idx, _ := scene_geometry_mesh(scene, geos, d.geometry)
		skin := geometry_skin(geos, d.geometry) if d.geometry < SCENE_GEO_BIT else nil
		joints := scene_draw_joints(scene, di)
		skinned := len(skin) > 0 && len(joints) > 0
		active_buf: [MAX_MORPH_TARGETS]Active_Morph = ---
		na := active_morphs(geo, scene_draw_morphs(scene, di), &active_buf) if d.geometry < SCENE_GEO_BIT else 0
		morphed := na > 0 && geos != nil && len(geos.morph_deltas) > 0
		src_verts := raw_verts
		if morphed || skinned {
			table_grow_non_zero(&exp.posed_verts, len(raw_verts))
			deltas := geos.morph_deltas[:] if geos != nil else nil
			for vtx, vi in raw_verts {
				v := vtx
				if morphed {
					v.position, v.normal = morph_vertex(v, u32(vi), deltas, active_buf[:na])
				}
				if skinned {
					v.position, v.normal = skin_vertex(v, skin[vi], joints)
				}
				exp.posed_verts[vi] = v
			}
			src_verts = exp.posed_verts[:len(raw_verts)]
		}

		default_inst := [1]Instance{{transform = linalg.MATRIX4F32_IDENTITY}}
		run_insts := insts if len(insts) > 0 else default_inst[:]
		base_lin := linear(d.material.color)
		px_space := .No_Size_Attenuation in d.material.flags

		for inst, k in run_insts {
			M := d.model * inst.transform if len(insts) > 0 else d.model
			m_scale := mat_scale(M)
			first_v := u32(len(exp.vertices))
			first_i := u32(len(exp.indices))
			r_max: f32
			if mode == .Points {
				raw_s := d.material.size if d.material.size > 0 else (4.0 if px_space else 0.08)
				for v in src_verts {
					p := (M * Vec4{v.position.x, v.position.y, v.position.z, 1}).xyz
					c := v.color
					half: f32
					if px_space {
						w_clip := (view_proj * Vec4{p.x, p.y, p.z, 1}).w if !scene.camera.orthographic else 1
						half = 0.5 * raw_s * max(w_clip, 1e-4) * scale_px
					} else {
						half = 0.5 * raw_s * m_scale
					}
					rx := cam_right * half
					uy := cam_up * half
					q0 := p - rx - uy
					q1 := p + rx - uy
					q2 := p + rx + uy
					q3 := p - rx + uy
					base_u := u32(len(exp.vertices)) - first_v
					append(
						&exp.vertices,
						Vertex{q0, cam_back, {0, 0}, {}, c},
						Vertex{q1, cam_back, {1, 0}, {}, c},
						Vertex{q2, cam_back, {1, 1}, {}, c},
						Vertex{q3, cam_back, {0, 1}, {}, c},
					)
					append(&exp.indices, base_u + 0, base_u + 1, base_u + 2, base_u + 0, base_u + 2, base_u + 3)
					r_max = max(r_max, linalg.length(p) + half * 1.5)
				}
			} else {
				raw_w := d.material.size if d.material.size > 0 else (2.0 if px_space else 0.03)
				emit_seg :: proc(exp: ^Expanded_Draws, first_v: u32, p0, p1: Vec3, c0, c1: [4]u8, cam_back, cam_up, cam_right: Vec3, view_proj: Mat4, ortho, px_space: bool, raw_w, m_scale, scale_px: f32, r_max: ^f32) {
					seg := p1 - p0
					seg_len := linalg.length(seg)
					if seg_len < 1e-7 {
						return
					}
					dir := seg / seg_len
					side_v := linalg.cross(dir, cam_back)
					if linalg.length(side_v) < 1e-5 {
						side_v = linalg.cross(dir, cam_up)
						if linalg.length(side_v) < 1e-5 {
							side_v = cam_right
						}
					}
					side_dir := linalg.normalize(side_v)
					n := linalg.normalize(linalg.cross(side_dir, dir))
					h0, h1: f32
					if px_space {
						w0 := (view_proj * Vec4{p0.x, p0.y, p0.z, 1}).w if !ortho else 1
						w1 := (view_proj * Vec4{p1.x, p1.y, p1.z, 1}).w if !ortho else 1
						h0 = 0.5 * raw_w * max(w0, 1e-4) * scale_px
						h1 = 0.5 * raw_w * max(w1, 1e-4) * scale_px
					} else {
						h0 = 0.5 * raw_w * m_scale
						h1 = h0
					}
					q0 := p0 - side_dir * h0
					q1 := p0 + side_dir * h0
					q2 := p1 + side_dir * h1
					q3 := p1 - side_dir * h1
					base_u := u32(len(exp.vertices)) - first_v
					append(
						&exp.vertices,
						Vertex{q0, n, {0, 0}, {}, c0},
						Vertex{q1, n, {1, 0}, {}, c0},
						Vertex{q2, n, {1, 1}, {}, c1},
						Vertex{q3, n, {0, 1}, {}, c1},
					)
					append(&exp.indices, base_u + 0, base_u + 1, base_u + 2, base_u + 0, base_u + 2, base_u + 3)
					r_max^ = max(r_max^, linalg.length(p0) + h0, linalg.length(p1) + h1)
				}
				if geo.mode == .Lines {
					for s := 0; s + 1 < len(raw_idx); s += 2 {
						ia, ib := raw_idx[s], raw_idx[s + 1]
						if int(ia) >= len(src_verts) || int(ib) >= len(src_verts) {
							continue
						}
						p0 := (M * Vec4{src_verts[ia].position.x, src_verts[ia].position.y, src_verts[ia].position.z, 1}).xyz
						p1 := (M * Vec4{src_verts[ib].position.x, src_verts[ib].position.y, src_verts[ib].position.z, 1}).xyz
						emit_seg(exp, first_v, p0, p1, src_verts[ia].color, src_verts[ib].color, cam_back, cam_up, cam_right, view_proj, scene.camera.orthographic, px_space, raw_w, m_scale, scale_px, &r_max)
					}
				} else {
					for t := 0; t + 2 < len(raw_idx); t += 3 {
						i0, i1, i2 := raw_idx[t], raw_idx[t + 1], raw_idx[t + 2]
						if int(i0) >= len(src_verts) || int(i1) >= len(src_verts) || int(i2) >= len(src_verts) {
							continue
						}
						p0 := (M * Vec4{src_verts[i0].position.x, src_verts[i0].position.y, src_verts[i0].position.z, 1}).xyz
						p1 := (M * Vec4{src_verts[i1].position.x, src_verts[i1].position.y, src_verts[i1].position.z, 1}).xyz
						p2 := (M * Vec4{src_verts[i2].position.x, src_verts[i2].position.y, src_verts[i2].position.z, 1}).xyz
						emit_seg(exp, first_v, p0, p1, src_verts[i0].color, src_verts[i1].color, cam_back, cam_up, cam_right, view_proj, scene.camera.orthographic, px_space, raw_w, m_scale, scale_px, &r_max)
						emit_seg(exp, first_v, p1, p2, src_verts[i1].color, src_verts[i2].color, cam_back, cam_up, cam_right, view_proj, scene.camera.orthographic, px_space, raw_w, m_scale, scale_px, &r_max)
						emit_seg(exp, first_v, p2, p0, src_verts[i2].color, src_verts[i0].color, cam_back, cam_up, cam_right, view_proj, scene.camera.orthographic, px_space, raw_w, m_scale, scale_px, &r_max)
					}
				}
			}
			v_count := u32(len(exp.vertices)) - first_v
			i_count := u32(len(exp.indices)) - first_i
			if i_count == 0 {
				continue
			}
			dyn_id := DYNAMIC_GEO_BIT + Geometry_Id(len(exp.geos))
			append(&exp.geos, Geometry{
				first_vertex = first_v,
				vertex_count = v_count,
				first_index  = first_i,
				index_count  = i_count,
				radius       = r_max,
			})
			mat := instance_material(d.material, base_lin, inst)
			mat.mode = .Triangles
			mat.side = .Double
			// Made in world space: its opened model takes the world to where
			// it was.
			if opened := instance_opened(d.model, d_opened, opened_insts, k, inst.transform if len(insts) > 0 else 1); opened != {} {
				opened_set(out, len(out.draws), opened * linalg.inverse(M))
			}
			row_id_set(exp, len(out.draws), i32(k))
			append(&out.draws, Draw{geometry = dyn_id, model = linalg.MATRIX4F32_IDENTITY, material = mat})
		}
	}
	instance_rows(exp, out, geos, view)
	return out
}

// Expanded draw `ei`'s own row's index (Expanded_Draws.row_ids).
@(private = "file")
row_id_set :: proc(exp: ^Expanded_Draws, ei: int, id: i32) {
	table_grow(&exp.row_ids, ei + 1)
	exp.row_ids[ei] = id
}

// Every draw's instance rows (`Expanded_Draws.rows`, by `draw_rows`) and
// bounds: its instances placed by its model, each at the shutter's
// opening (as now when it has no state then), tinted by its colour and
// emissive (an outline's not); a draw without instances is one row of
// its own. A blended or transmissive draw's instances go far to near
// through `view`, as draws do (draw_order).
@(private = "file")
instance_rows :: proc(exp: ^Expanded_Draws, scene: ^Scene, geos: ^Geometries, view: Mat4) {
	n := len(scene.draws)
	total := 0
	for di in 0 ..< n {
		total += max(len(scene_draw_instances(scene, di)), 1)
	}
	table_grow_non_zero(&exp.rows, total)
	exp.row_count = total
	table_grow_non_zero(&exp.draw_rows, n)
	table_grow_non_zero(&exp.bounds, n)
	table_grow_non_zero(&exp.tinted, n)
	ids := exp.row_ids[:] if scene == &exp.scene else nil
	at := 0
	for di in 0 ..< n {
		d := scene.draws[di]
		insts := scene_draw_instances(scene, di)
		opened_insts := scene_draw_opened_instances(scene, di)
		if len(opened_insts) != len(insts) {
			opened_insts = nil
		}
		d_opened := scene_draw_opened(scene, di)
		id := ids[di] if di < len(ids) else 0
		count := max(len(insts), 1)
		rows := exp.rows[at:][:count]
		exp.draw_rows[di] = {u32(at), u32(count)}
		at += count
		b := Draw_Bound{radius = -1}
		_, local, seen := draw_sphere(geos, d.geometry, 1, scene_draw_joints(scene, di), scene_draw_morphs(scene, di), exp)
		b.local = local
		if len(insts) == 0 {
			rows[0] = instance_row(d.model, d_opened if d_opened != {} else d.model, {1, 1, 1, f32(max(id, 0))}, {})
			if seen {
				b.centre, b.radius = d.model[3].xyz, local * mat_scale(d.model)
			}
			exp.bounds[di] = b
			exp.tinted[di] = false
			continue
		}
		tinted := id >= 0
		lit_emissive := .Shadow_Only not_in d.material.flags
		lo, hi := Vec3(max(f32)), Vec3(-max(f32))
		any_tint := false
		for inst, k in insts {
			model := d.model * inst.transform
			opened := instance_opened(d.model, d_opened, opened_insts, k, inst.transform)
			tint := Vec4{1, 1, 1, f32(k)}
			emissive: Vec4
			if tinted && (inst.has_color || inst.color != {}) {
				tint.rgb = linear(inst.color)
			}
			if tinted && lit_emissive && (inst.has_emissive || inst.emissive != {}) {
				emissive = {0, 0, 0, 1}
				emissive.rgb = linear(inst.emissive) * d.material.emissive_intensity
			}
			rows[k] = instance_row(model, opened if opened != {} else model, tint, emissive)
			any_tint ||= tint.rgb != 1 || emissive.w != 0
			r := local * mat_scale(model)
			lo, hi = linalg.min(lo, model[3].xyz - r), linalg.max(hi, model[3].xyz + r)
		}
		if seen {
			b.centre = (lo + hi) * 0.5
			for row in rows {
				b.radius = max(b.radius, linalg.length(row.model[3].xyz - b.centre) + local * mat_scale(instance_model(row)))
			}
		}
		exp.bounds[di] = b
		exp.tinted[di] = any_tint
		if blended(d.material) || transmissive(d.material) {
			sort_rows(exp, rows, view)
		}
	}
}

@(private = "file")
instance_row :: proc "contextless" (model, opened: Mat4, tint, emissive: Vec4) -> (r: Instance_Row) {
	nm := normal_matrix(model)
	r.model = {model[0], model[1], model[2], model[3]}
	r.normal = {{nm[0, 0], nm[1, 0], nm[2, 0], 0}, {nm[0, 1], nm[1, 1], nm[2, 1], 0}, {nm[0, 2], nm[1, 2], nm[2, 2], 0}}
	r.opened = {opened[0], opened[1], opened[2], opened[3]}
	r.tint, r.emissive = tint, emissive
	return
}

// Each draw whose instances carry colours or emissives of their own reads
// them (`.Instance_Tint`; `expand_draws`' `exp`).
instance_tints :: proc "contextless" (materials: []Shading_Material, exp: ^Expanded_Draws) {
	for &m, i in materials {
		if exp.tinted[i] {
			m.flags += {.Instance_Tint}
		}
	}
}

// A row's model.
instance_model :: #force_inline proc "contextless" (r: Instance_Row) -> Mat4 {
	return transmute(Mat4)r.model
}

// A blended draw's instances far to near through `view`, each kept by its
// index at equal depth.
@(private = "file")
sort_rows :: proc(exp: ^Expanded_Draws, rows: []Instance_Row, view: Mat4) {
	table_grow_non_zero(&exp.row_keys, len(rows))
	table_grow_non_zero(&exp.row_sorted, len(rows))
	keys := exp.row_keys[:len(rows)]
	for r, k in rows {
		keys[k] = depth_key((view * r.model[3]).z) << 32 | u64(k)
	}
	slice.sort(keys)
	sorted := exp.row_sorted[:len(rows)]
	for key, k in keys {
		sorted[k] = rows[key & 0xFFFF_FFFF]
	}
	copy(rows, sorted)
}

// A depth's bits as an unsigned integer, in the floats' order (-0 as 0).
@(private = "file")
depth_key :: #force_inline proc "contextless" (z: f32) -> u64 {
	b := transmute(u32)z if z != 0 else 0
	return u64(~b if b >> 31 != 0 else b | 0x8000_0000)
}

// An expanded draw `ei`'s model at the shutter's opening (zero: none).
@(private = "file")
opened_set :: proc(out: ^Scene, ei: int, opened: Mat4) {
	if opened != {} {
		scene_set_draw_opened(out, ei, opened)
	}
}

// `m` as instance `inst` has it (`Instance`'s colour and emissive);
// `base_lin` is `m.color` in linear light.
@(private = "file")
instance_material :: #force_inline proc "contextless" (m: Material, base_lin: Vec3, inst: Instance) -> Material {
	out := m
	if inst.has_color || inst.color != {} {
		out.color = linear_to_srgb_vec3(base_lin * linear(inst.color))
	}
	if inst.has_emissive || inst.emissive != {} {
		out.emissive = inst.emissive
	}
	return out
}

// Instance `k`'s model at the shutter's opening (zero: none): the draw's
// then (`opened`, zero: its `model`) by the instance's then (`insts`, nil:
// its `inst` now).
@(private = "file")
instance_opened :: proc "contextless" (model, opened: Mat4, insts: []Instance, k: int, inst: Mat4) -> Mat4 {
	if insts != nil {
		return (opened if opened != {} else model) * insts[k].transform
	}
	return opened * inst if opened != {} else {}
}

// The camera at the shutter's opening (motion blur): its pose then, the
// rest as now; false when it has none.
opened_camera :: proc "contextless" (c: Camera) -> (o: Camera, ok: bool) {
	pose := c.opened.? or_return
	o = c
	o.position, o.target, o.up, o.fov, o.height = pose.position, pose.target, pose.up, pose.fov, pose.height
	return o, true
}

// Whether the frame blurs along motion: the shutter open and something's
// state at its opening known.
motion_of :: proc "contextless" (s: ^Scene) -> bool {
	if !(s.camera.shutter > 0) {
		return false
	}
	_, moved := s.camera.opened.?
	return moved || len(s.draw_opened) > 0 || len(s.draw_opened_instances) > 0 || len(s.draw_opened_joints) > 0 || len(s.draw_opened_morphs) > 0 || len(s.draw_opened_params) > 0
}

// The camera's view and projection for a `width x height` target.
camera_matrices :: proc "contextless" (c: Camera, width, height: int) -> (view, proj: Mat4) {
	up := c.up if c.up != {} else Vec3{0, 1, 0}
	aspect := f32(max(width, 1)) / f32(max(height, 1))
	near := c.near if c.near > 0 else 0.1
	far := c.far if c.far > near else near * 1e4
	if c.orthographic {
		return look_at(c.position, c.target, up), orthographic(c.height if c.height > 0 else 2, aspect, near, far)
	}
	proj = perspective(c.fov if c.fov > 0 else 50, aspect, near, far)
	lens, from_lens := c.lens.?
	_, aperture := lens_of(c)
	if !from_lens || aperture == 0 || !(c.focus > 0) {
		return look_at(c.position, c.target, up), proj
	}
	// From a point of the aperture: the eye moved across the camera's
	// plane, the projection sheared so the focus plane falls where it does
	// through the centre.
	o := lens * aperture
	v0 := look_at(c.position, c.target, up)
	right := Vec3{v0[0, 0], v0[0, 1], v0[0, 2]}
	cam_up := Vec3{v0[1, 0], v0[1, 1], v0[1, 2]}
	shift := right * o.x + cam_up * o.y
	view = look_at(c.position + shift, c.target + shift, up)
	proj[0, 2] = -proj[0, 0] * o.x / c.focus
	proj[1, 2] = -proj[1, 1] * o.y / c.focus
	return
}

// Marks the draws of particle quads (`.Sprites` geometry) in their shading
// materials, for both renderers' sprite paths (which show no reflection).
sprite_materials :: proc "contextless" (scene: ^Scene, geos: ^Geometries, exp: ^Expanded_Draws, materials: []Shading_Material) {
	for g, i in scene.draws.geometry[:len(scene.draws)] {
		if geo, ok := geometry_get_any(geos, exp, g); ok && geo.mode == .Sprites && i < len(materials) {
			materials[i].flags = materials[i].flags + {.Sprite} - {.Reflection, .Shadow_Only}
		}
	}
}

// Whether a frame needs its depth drawn: asked for, depth of field, soft
// particles or probed ones.
needs_depth :: proc "contextless" (scene: ^Scene) -> bool {
	if _, blurred := focus_of(scene.camera, 1); scene.depth || blurred {
		return true
	}
	for m in scene.draws.material[:len(scene.draws)] {
		if m.softness > 0 || m.occlusion_radius > 0 {
			return true
		}
	}
	return false
}

// A depth value (the frame's depth, `camera_project`'s) as distance along
// the camera's axis: what depth of field, haze and soft particles compare.
view_depth :: proc "contextless" (c: Camera, depth: f32) -> f32 {
	near := c.near if c.near > 0 else 0.1
	far := c.far if c.far > near else near * 1e4
	if c.orthographic {
		return far - depth * (far - near)
	}
	return near * far / (near + depth * (far - near))
}

// Where world point `p` falls on a `width x height` frame of camera `c`, as
// both renderers map it: `pixel` from the top left (pixel centres at .5),
// `depth` the depth they test (reversed: 1 at near, 0 at far), and whether it is in
// front of the camera (behind it, `pixel` means nothing). Whether something
// nearer hides it is the frame's depth's to say.
camera_project :: proc "contextless" (c: Camera, width, height: int, p: Vec3) -> (pixel: Vec2, depth: f32, in_front: bool) {
	view, proj := camera_matrices(c, width, height)
	clip := proj * view * Vec4{p.x, p.y, p.z, 1}
	if clip.w <= 0 || (c.orthographic && clip.z > clip.w) {
		return {}, 0, false
	}
	iw := 1 / clip.w
	pixel = {(clip.x * iw * 0.5 + 0.5) * f32(width), (0.5 - clip.y * iw * 0.5) * f32(height)}
	return pixel, clip.z * iw, true
}

// Whether what the frame's depth holds (`depths`: software_depth's or
// read_depth's, `width x height`) hides world point `p` from camera `c`:
// something there is nearer than the point by more than `bias` (world
// units along the camera's axis; for a point a little inside a surface).
// The four texels around the point are read and the farthest kept, so a
// point on a drawn surface (a label pinned to a part) is not hidden by its
// own surface's depth, sampled at pixel centres. Off the frame or behind
// the camera: hidden (not seen).
point_hidden :: proc "contextless" (c: Camera, depths: []f32, width, height: int, p: Vec3, bias: f32 = 0) -> bool {
	pixel, depth, in_front := camera_project(c, width, height, p)
	if !in_front || len(depths) < width * height || pixel.x < 0 || pixel.y < 0 || pixel.x >= f32(width) || pixel.y >= f32(height) {
		return true
	}
	x0 := clamp(int(math.floor(pixel.x - 0.5)), 0, width - 1)
	y0 := clamp(int(math.floor(pixel.y - 0.5)), 0, height - 1)
	x1, y1 := min(x0 + 1, width - 1), min(y0 + 1, height - 1)
	farthest := min(depths[y0 * width + x0], depths[y0 * width + x1], depths[y1 * width + x0], depths[y1 * width + x1])
	point := view_depth(c, depth)
	return view_depth(c, farthest) + bias < point * (1 - 1e-5)
}

// The order to draw in: the draws that can be seen (with geometry, and a
// compiled shader if they ask for one, the bounding sphere at least partly
// in the view), the opaque ones as listed, then the transmissive ones
// (blended or not), then the other blended ones, each of those two
// farthest from the camera first, as three.js orders them. `snapshot` is
// where the frame is kept for the transmissive draws to see through: the
// first transmissive one's place (len(order): none).
draw_order :: proc(scene: ^Scene, geos: ^Geometries, shaders: ^Shaders, view, proj: Mat4, order: ^[dynamic]int, exp: ^Expanded_Draws) -> (snapshot: int) {
	clear(order)
	materials := scene_materials(scene)
	view_proj := proj * view
	seen :: #force_inline proc(scene: ^Scene, shaders: ^Shaders, di: int, m: Material, b: Draw_Bound, view_proj: Mat4) -> bool {
		if m.shader != 0 {
			op, has_op := scene_draw_opened_params(scene, di)
			if !shader_draw_valid(shaders, m.shader, m.params, len(scene.param_bytes), op, has_op) {
				return false
			}
		}
		return draw_seen(b, view_proj)
	}
	for m, i in materials {
		if !blended(m) && !transmissive(m) && seen(scene, shaders, i, m, exp.bounds[i], view_proj) {
			append(order, i)
		}
	}
	snapshot = len(order)
	for m, i in materials {
		if transmissive(m) && seen(scene, shaders, i, m, exp.bounds[i], view_proj) {
			append(order, i)
		}
	}
	first := len(order)
	for m, i in materials {
		if blended(m) && !transmissive(m) && seen(scene, shaders, i, m, exp.bounds[i], view_proj) {
			append(order, i)
		}
	}
	if snapshot == first {
		snapshot = len(order)
	}
	// Each span far to near by the view z of the draw's centre (its
	// model's origin; its instances' bounds' centre), draws at one depth in
	// the order listed: a draw's key above its index, sorted. A span lists
	// its draws by increasing index, so that is the stable sort by depth.
	#assert(size_of(int) == size_of(u64))
	for span in ([2][]int{order[min(snapshot, first):first], order[first:]}) {
		keys := slice.reinterpret([]u64, span)
		for &k in keys {
			c := exp.bounds[k].centre
			k |= depth_key((view * Vec4{c.x, c.y, c.z, 1}).z) << 32
		}
		slice.sort(keys)
		for &k in keys {
			k &= 0xFFFF_FFFF
		}
	}
	return
}

// Whether a material sees the frame behind it (`Material.transmission`,
// the standard material's; not particles').
transmissive :: #force_inline proc "contextless" (m: Material) -> bool {
	return m.transmission > 0 && m.shader == 0 && m.mode != .Sprites && .Basic not_in m.flags && .Toon not_in m.flags && .Shadow_Only not_in m.flags
}

// The scene mirrored in its reflector for a frame (`mirror_view`): the
// view through the mirror (the camera's times the reflection), the eye's
// image, the plane (`dot(plane.xyz, p) + plane.w`, how far a point is in
// front of it; what is behind is left out), the reflection's size and
// levels (a full chain), and its texels per unit of the view's tangent
// (orthographic: per world unit).
Mirror_View :: struct {
	view:          Mat4,
	eye:           Vec3,
	plane:         Vec4,
	width, height: int,
	levels:        int,
	focal:         f32,
}

// The frame's view of the scene in `Scene.reflector`: there when the camera
// is in front of it and a surface that shows it (`.Reflection` in
// `materials`, the frame's shading materials) is in view.
mirror_view :: proc(scene: ^Scene, materials: []Shading_Material, geos: ^Geometries, view, proj: Mat4, width, height: int, exp: ^Expanded_Draws) -> (mv: Mirror_View, ok: bool) {
	n := linalg.normalize0(scene.reflector.normal)
	if n == {} {
		return
	}
	d := linalg.dot(n, scene.reflector.point)
	eye := scene.camera.position
	if linalg.dot(n, eye) - d <= 0 {
		return
	}
	view_proj := proj * view
	shown := false
	for m, i in materials[:len(scene.draws)] {
		if .Reflection in m.flags && draw_seen(exp.bounds[i], view_proj) {
			shown = true
			break
		}
	}
	if !shown {
		return
	}
	// p - 2 n (n.p - d).
	mirror := Mat4 {
		1 - 2 * n.x * n.x, -2 * n.x * n.y, -2 * n.x * n.z, 2 * d * n.x,
		-2 * n.y * n.x, 1 - 2 * n.y * n.y, -2 * n.y * n.z, 2 * d * n.y,
		-2 * n.z * n.x, -2 * n.z * n.y, 1 - 2 * n.z * n.z, 2 * d * n.z,
		0, 0, 0, 1,
	}
	scale := clamp(scene.reflector.scale, 0.1, 1) if scene.reflector.scale > 0 else 0.5
	mv.width = max(int(math.ceil(f32(width) * scale)), 1)
	mv.height = max(int(math.ceil(f32(height) * scale)), 1)
	mv.levels = 1
	for w, h := mv.width, mv.height; w > 1 || h > 1; w, h = max(w >> 1, 1), max(h >> 1, 1) {
		mv.levels += 1
	}
	c := scene.camera
	if c.orthographic {
		mv.focal = f32(mv.height) / max(c.height, 1e-6)
	} else {
		mv.focal = f32(mv.height) * 0.5 / math.tan(clamp(c.fov, 1e-3, 179) * math.RAD_PER_DEG * 0.5)
	}
	mv.view = view * mirror
	mv.eye = eye - 2 * n * (linalg.dot(n, eye) - d)
	mv.plane = {n.x, n.y, n.z, -d}
	return mv, true
}

// The draws the mirror shows, in drawing order through `mirror_view`'s
// view: all but the particles, shadow catchers and surfaces showing it.
mirror_order :: proc(scene: ^Scene, geos: ^Geometries, shaders: ^Shaders, materials: []Shading_Material, view, proj: Mat4, order: ^[dynamic]int, exp: ^Expanded_Draws) {
	draw_order(scene, geos, shaders, view, proj, order, exp)
	kept := 0
	for di in order^ {
		if materials[di].flags & {.Sprite, .Shadow_Only, .Reflection} == {} {
			order[kept] = di
			kept += 1
		}
	}
	resize(order, kept)
}

// Whether a sphere (world centre and radius) is at least partly inside the
// view volume of `view_proj` (-w <= x, y <= w, 0 <= z <= w), tested against
// its six planes.
sphere_visible :: proc "contextless" (view_proj: Mat4, centre: Vec3, radius: f32) -> bool {
	rows := Row_Mat4(view_proj)
	x, y, z, w := rows[0], rows[1], rows[2], rows[3]
	for plane in ([6]Vec4{w + x, w - x, w + y, w - y, z, w - z}) {
		if linalg.dot(plane.xyz, centre) + plane.w < -radius * linalg.length(plane.xyz) {
			return false
		}
	}
	return true
}

// Blended over what is behind: transparent, with opacity under 1 or alpha
// from elsewhere (a colour map's, its vertices', an exact shape's coverage,
// or a transparent custom material).
blended :: proc "contextless" (m: Material) -> bool {
	if m.shader != 0 {
		return .Additive in m.flags || .Transparent in m.flags
	}
	return .Shadow_Only in m.flags || .Additive in m.flags || .Transparent in m.flags && (m.opacity < 1 || m.color_map != 0 || m.alpha_map != 0 || .Vertex_Colors in m.flags || m.mode == .Curves || m.mode == .Sprites)
}

// How a draw's colour meets what is drawn before it: replacing it (its
// depth written), the same where its alpha passes the material's cutoff
// (`.Alpha_Mask`), blended over it, or added to it (three.js's
// AdditiveBlending, `.Additive`); blended and added draws test the depth
// without writing it, in the transparent pass. Both renderers alike. `Cut`
// stands apart from `Opaque` because a shader that may discard costs a
// tile-based GPU its hidden-surface removal, whether or not it ever does.
Blend :: enum u8 {
	Opaque,
	Cut,
	Over,
	Add,
}

// A shading material's (`shading_materials`').
blend_of :: #force_inline proc "contextless" (m: ^Shading_Material) -> Blend {
	if .Additive in m.flags {
		return .Add
	}
	if .Blended in m.flags {
		return .Over
	}
	return .Cut if .Alpha_Mask in m.flags else .Opaque
}

// Whether a draw's colour replaces what is drawn before it, its depth written.
replaces :: #force_inline proc "contextless" (b: Blend) -> bool {
	return b == .Opaque || b == .Cut
}

// ---- shading ----------------------------------------------------------------------------

// The lights in shading form: linear colours times intensity, directions
// normalized. Both renderers shade with these (the GPU gets them packed).
Shading_Light :: struct {
	kind:      Light_Kind,
	color:     Vec3, // linear, times intensity
	// Hemisphere: ground linear times intensity; Spot: unit axis toward the light.
	ground:    Vec3,
	// Directional: the direction toward the light; point/spot: its position.
	vector:    Vec3,
	distance:  f32,
	decay:     f32,
	cos_outer: f32,
	cos_inner: f32,
	// 0: not shadowed; 1..MAX_SHADOWS: shadow slot index + 1.
	shadowed:  u32,
}

MAX_LIGHTS :: 8

shading_lights :: proc(lights: []Light, out: ^[MAX_LIGHTS]Shading_Light) -> int {
	n := 0
	shadow_count: u32 = 0
	for l in lights {
		if n == MAX_LIGHTS {
			break
		}
		shadowed: u32 = 0
		if (l.kind == .Directional || l.kind == .Spot) && l.cast_shadow && shadow_count < MAX_SHADOWS {
			shadow_count += 1
			shadowed = shadow_count
		}
		sl := Shading_Light{
			kind     = l.kind,
			color    = linear(l.color) * l.intensity,
			ground   = linear(l.ground) * l.intensity,
			distance = l.distance,
			decay    = l.decay,
			shadowed = shadowed,
		}
		switch l.kind {
		case .Directional:
			d := l.position - l.target
			sl.vector = linalg.normalize(d) if linalg.length(d) > 1e-9 else Vec3{0, 1, 0}
		case .Point:
			sl.vector = l.position
		case .Spot:
			sl.vector = l.position
			d := l.position - l.target
			sl.ground = linalg.normalize(d) if linalg.length(d) > 1e-9 else Vec3{0, 1, 0}
			angle := clamp(l.angle if l.angle > 0 else math.PI / 3, 1e-4, math.PI / 2)
			penumbra := clamp(l.penumbra, 0, 1)
			sl.cos_outer = math.cos(angle)
			sl.cos_inner = math.cos(angle * (1 - penumbra))
		case .Ambient, .Hemisphere:
		}
		out[n] = sl
		n += 1
	}
	return n
}

// The frame's clear (`Scene.background_color`) as both renderers keep it:
// its light, premultiplied, and its alpha.
background_clear_light :: proc "contextless" (scene: ^Scene) -> Vec4 {
	c := linalg.clamp(scene.background_color, 0, 1)
	return {srgb_to_linear(c.r) * c.a, srgb_to_linear(c.g) * c.a, srgb_to_linear(c.b) * c.a, c.a}
}

// The fog's near, far and density, defaults in place of unset ones.
fog_terms :: #force_inline proc "contextless" (fog: Fog) -> (near, far, density: f32) {
	if fog.far > fog.near {
		near, far = fog.near, fog.far
	} else {
		near, far = 1, 1000
	}
	density = fog.density if fog.density > 0 else 0.00025
	return
}

// The materials in shading form, one per draw: linear colours, the opacity
// that is drawn and the flags both renderers' shading reads. Both build it
// once per frame (the GPU's uniforms are these, packed).
Shading_Material :: struct {
	base:          Vec3, // linear
	emissive:      Vec3, // linear, times intensity
	opacity:       f32, // 1 unless blended or alpha-masked
	alpha_cutoff:  f32,
	softness:      f32, // particles: fade distance before the frame's depth
	metalness:     f32,
	roughness:     f32,
	ao_intensity:  f32,
	flags:         Shading_Flags,
	uv_sets:       u32, // bit per Texture_Slot: 1 when reading uv1
	uv_transforms: [Texture_Slot]Uv_Transform,
	color_map:     Texture_Id,
	normal_map:    Texture_Id,
	roughness_map: Texture_Id,
	emissive_map:  Texture_Id,
	metalness_map: Texture_Id,
	ao_map:        Texture_Id,
	alpha_map:     Texture_Id,
	normal_scale:  Vec2,
	// The layers' maps (0: none, its layer off, or past the textures
	// bound); for the GPU, each map's texture (4 bits a Layer_Map: 0 none,
	// else 1 + its index in layer_textures).
	layer_maps:    [Layer_Map]Texture_Id,
	layer_slots:   u32,
	layer_textures: [LAYER_TEXTURES]Texture_Id,
	shader:        Shader_Id, // 0: the standard material
	params:        Param_Range,
	shader_maps:   [SHADER_MAPS]Texture_Id,
	// Triplanar (`.Triplanar`): repeats per unit and the weights' power.
	projection_scale, projection_sharpness: f32,
	layers:        Shading_Layers,
	env_intensity: f32, // times the scene's
}

// The physical material's terms (`Material.ior`, `.clearcoat`, `.sheen_*`),
// clamped as three.js does; the clear coat and sheen are read when their
// flags are set.
Shading_Layers :: struct {
	f0:                  f32, // a dielectric's reflectance from the ior (0.04 at 1.5)
	// The factors, times their maps at a point (shaders/o3d.frag clamps
	// them as three.js does after the maps: the coat to 1, its roughness
	// from 0.0525).
	clearcoat:           f32,
	clearcoat_roughness: f32,
	sheen_roughness:     f32, // clamped to 0.07 before its map, as three.js
	sheen:               Vec3, // linear
	coat_normal_scale:   Vec2,
	transmission:        f32,
	// In the model's units; at a point, the refracted ray's length in the
	// world's (`refraction`).
	thickness:           f32,
	ior:                 f32,
	// Absorption per world unit (log of the attenuation colour over its
	// distance; 0: none).
	attenuation:         Vec3,
}


// Bit values are the shader's FLAG_* constants (o3d_test checks).
Shading_Flag :: enum u8 {
	Basic,
	Flat_Shading,
	// Lit from both sides: the side is not .Front.
	Two_Sided,
	Blended,
	Receive_Shadow,
	Color_Map,
	Normal_Map,
	Roughness_Map,
	Emissive_Map,
	Metalness_Map,
	Ao_Map,
	Alpha_Mask,
	Toon,
	// An exact shape (`Draw_Mode.Curves`): coverage from its curves, by
	// area when blended, by sample otherwise.
	Curves,
	Alpha_Map,
	Shadow_Only,
	// A particle quad (`.Sprites` geometry): its row's colour and opacity,
	// faded by `softness` against the frame's depth.
	Sprite,
	Additive,
	// The colour map's colour is premultiplied by its alpha.
	Premultiplied,
	Vertex_Colors,
	// Maps projected along three axes (`Material.projection`).
	Triplanar,
	Clearcoat,
	Sheen,
	Transmission,
	// The layers' multiplying maps (`clearcoat_map` .. `thickness_map`) are
	// read: those of the layers on (white without a map).
	Layer_Maps,
	Clearcoat_Normal_Map,
	// Shows the scene mirrored in the reflector (`.Reflector`).
	Reflection,
	// Its instances carry colours or emissives of their own
	// (Instance_Row.tint, .emissive: `instance_tints`).
	Instance_Tint,
}

Shading_Flags :: bit_set[Shading_Flag; u32]

// The physical layers' maps (Material.clearcoat_map ..), as Texture_Slot
// names them, and how many distinct textures a material's may use.
Layer_Map :: enum u8 {
	Clearcoat,
	Clearcoat_Roughness,
	Clearcoat_Normal,
	Sheen_Color,
	Sheen_Roughness,
	Transmission,
	Thickness,
}

LAYER_TEXTURES :: 2

TEXTURE_FLAGS :: Shading_Flags{.Color_Map, .Normal_Map, .Roughness_Map, .Emissive_Map, .Metalness_Map, .Ao_Map, .Alpha_Map, .Layer_Maps, .Clearcoat_Normal_Map}

// A texture slot's UVs moved in o3d's UV space (v = 1 at top): `linear` times
// them plus `offset` (its derivatives by `linear` alone).
Uv_Transform :: struct {
	linear: matrix[2, 2]f32,
	offset: Vec2,
}

// KHR_texture_transform (defined in glTF's top-left UV space, v_gltf =
// 1 - v_o3d) in o3d's.
uv_transform :: proc "contextless" (t: Texture_Transform) -> Uv_Transform {
	sx := t.scale.x if t.scale != {} else 1
	sy := t.scale.y if t.scale != {} else 1
	c, s: f32 = 1, 0
	if t.rotation != 0 {
		c, s = math.cos(t.rotation), math.sin(t.rotation)
	}
	return {
		linear = {
			c * sx, -s * sy,
			s * sx, c * sy,
		},
		offset = {t.offset.x + s * sy, 1 - t.offset.y - c * sy},
	}
}

// From the draws' material column: `scene_materials(scene)`.
shading_materials :: proc(materials: []Material, out: ^[dynamic]Shading_Material, textures: ^Textures = nil) {
	table_grow_non_zero(out, len(materials))
	has_tex :: #force_inline proc "contextless" (t: ^Textures, id: Texture_Id) -> bool {
		_, ok := texture_get(t, id)
		return ok
	}
	for m, i in materials {
		if m.shader != 0 {
			f: Shading_Flags
			if m.side != .Front {
				f += {.Two_Sided}
			}
			if blended(m) {
				f += {.Blended}
			}
			if .Additive in m.flags {
				f += {.Additive}
			}
			out[i] = {
				opacity     = 1,
				flags       = f,
				shader      = m.shader,
				params      = m.params,
				shader_maps = m.shader_maps,
			}
			continue
		}
		f: Shading_Flags
		if .Basic in m.flags {
			f += {.Basic}
		}
		if .Toon in m.flags {
			f += {.Toon}
		}
		if .Flat_Shading in m.flags {
			f += {.Flat_Shading}
		}
		if m.side != .Front {
			f += {.Two_Sided}
		}
		if blended(m) {
			f += {.Blended}
		}
		if .Receive_Shadow in m.flags {
			f += {.Receive_Shadow}
		}
		if .Alpha_Mask in m.flags {
			f += {.Alpha_Mask}
		}
		if m.mode == .Curves && m.shader == 0 {
			f += {.Curves}
		}
		if has_tex(textures, m.color_map) {
			f += {.Color_Map}
			if .Premultiplied_Color_Map in m.flags {
				f += {.Premultiplied}
			}
		}
		if .Vertex_Colors in m.flags && m.shader == 0 {
			f += {.Vertex_Colors}
		}
		if m.projection != .Uv && m.shader == 0 {
			f += {.Triplanar}
		}
		if has_tex(textures, m.normal_map) && .Basic not_in m.flags {
			f += {.Normal_Map}
		}
		if has_tex(textures, m.roughness_map) && .Basic not_in m.flags {
			f += {.Roughness_Map}
		}
		if has_tex(textures, m.emissive_map) {
			f += {.Emissive_Map}
		}
		if has_tex(textures, m.metalness_map) && .Basic not_in m.flags {
			f += {.Metalness_Map}
		}
		if has_tex(textures, m.ao_map) && .Basic not_in m.flags {
			f += {.Ao_Map}
		}
		if has_tex(textures, m.alpha_map) && (.Transparent in m.flags || .Alpha_Mask in m.flags) {
			f += {.Alpha_Map}
		}
		tforms := [Texture_Slot]Texture_Transform{
			.Color               = m.color_transform,
			.Normal              = m.normal_transform,
			.Roughness           = m.roughness_transform,
			.Emissive            = m.emissive_transform,
			.Metalness           = m.metalness_transform,
			.Ao                  = m.ao_transform,
			.Alpha               = m.alpha_transform,
			.Clearcoat           = m.clearcoat_transform,
			.Clearcoat_Roughness = m.clearcoat_roughness_transform,
			.Clearcoat_Normal    = m.clearcoat_normal_transform,
			.Sheen_Color         = m.sheen_color_transform,
			.Sheen_Roughness     = m.sheen_roughness_transform,
			.Transmission        = m.transmission_transform,
			.Thickness           = m.thickness_transform,
		}
		uv_sets: u32
		uv_xforms: [Texture_Slot]Uv_Transform
		for slot in Texture_Slot {
			tf := tforms[slot]
			if tf.tex_coord != 0 {
				uv_sets |= 1 << u32(slot)
			}
			uv_xforms[slot] = uv_transform(tf)
		}
		if .Additive in m.flags {
			f += {.Additive}
		}
		ior := m.ior if m.ior > 0 else 1.5
		r := (ior - 1) / (ior + 1)
		layers := Shading_Layers {
			f0                  = r * r,
			clearcoat           = clamp(m.clearcoat, 0, 1),
			clearcoat_roughness = clamp(m.clearcoat_roughness, 0, 1),
			sheen_roughness     = clamp(m.sheen_roughness, 0.07, 1),
			sheen               = linear(m.sheen_color),
			transmission        = clamp(m.transmission, 0, 1),
			thickness           = max(m.thickness, 0),
			ior                 = ior,
		}
		if m.attenuation_distance > 0 {
			c := linear(m.attenuation_color)
			layers.attenuation = {math.ln(max(c.r, 1e-4)), math.ln(max(c.g, 1e-4)), math.ln(max(c.b, 1e-4))} / m.attenuation_distance
		}
		if .Basic not_in f && .Toon not_in f && m.shader == 0 {
			if layers.clearcoat > 0 {
				f += {.Clearcoat}
			}
			if layers.sheen != {} {
				f += {.Sheen}
			}
			if transmissive(m) {
				f += {.Transmission}
			} else if .Reflector in m.flags {
				f += {.Reflection}
			}
		}
		// The layers' maps, of the layers on, in at most LAYER_TEXTURES
		// distinct textures (the GPU binds that many): a map in another is
		// dropped, on both renderers.
		layer_map :: #force_inline proc(t: ^Textures, id: Texture_Id, on: bool) -> Texture_Id {
			_, ok := texture_get(t, id)
			return id if ok && on else 0
		}
		coat, sheen, trans := .Clearcoat in f, .Sheen in f, .Transmission in f
		maps := [Layer_Map]Texture_Id {
			.Clearcoat           = layer_map(textures, m.clearcoat_map, coat),
			.Clearcoat_Roughness = layer_map(textures, m.clearcoat_roughness_map, coat),
			.Clearcoat_Normal    = layer_map(textures, m.clearcoat_normal_map, coat),
			.Sheen_Color         = layer_map(textures, m.sheen_color_map, sheen),
			.Sheen_Roughness     = layer_map(textures, m.sheen_roughness_map, sheen),
			.Transmission        = layer_map(textures, m.transmission_map, trans),
			.Thickness           = layer_map(textures, m.thickness_map, trans),
		}
		layer_textures: [LAYER_TEXTURES]Texture_Id
		layer_slots: u32
		bound := 0
		for &id, r in maps {
			if id == 0 {
				continue
			}
			k := 0
			for k < bound && layer_textures[k] != id {
				k += 1
			}
			if k == bound {
				if bound == LAYER_TEXTURES {
					id = 0
					continue
				}
				layer_textures[k] = id
				bound += 1
			}
			layer_slots |= u32(k + 1) << (4 * u32(r))
			if r != .Clearcoat_Normal {
				f += {.Layer_Maps}
			}
		}
		if maps[.Clearcoat_Normal] != 0 {
			f += {.Clearcoat_Normal_Map}
		}
		layers.coat_normal_scale = m.clearcoat_normal_scale if m.clearcoat_normal_scale != {} else 1
		if .Shadow_Only in m.flags && m.shader == 0 {
			f = (f - TEXTURE_FLAGS - {.Basic, .Toon, .Alpha_Mask, .Curves, .Vertex_Colors, .Clearcoat, .Sheen, .Transmission, .Reflection}) + {.Shadow_Only, .Receive_Shadow}
		}
		out[i] = {
			base          = linear(m.color),
			emissive      = linear(m.emissive) * m.emissive_intensity if .Shadow_Only not_in f else {},
			opacity       = clamp(m.opacity, 0, 1) if (.Blended in f || .Alpha_Mask in f) else 1,
			alpha_cutoff  = m.alpha_cutoff,
			softness      = m.softness,
			metalness     = m.metalness,
			roughness     = m.roughness,
			ao_intensity  = m.ao_map_intensity,
			flags         = f,
			uv_sets       = uv_sets,
			uv_transforms = uv_xforms,
			color_map     = m.color_map,
			normal_map    = m.normal_map,
			roughness_map = m.roughness_map,
			emissive_map  = m.emissive_map,
			metalness_map = m.metalness_map,
			ao_map        = m.ao_map,
			alpha_map     = m.alpha_map,
			normal_scale  = m.normal_scale if m.normal_scale != {} else 1,
			layer_maps    = maps,
			layer_slots   = layer_slots,
			layer_textures = layer_textures,
			shader        = m.shader,
			params        = m.params,
			shader_maps   = m.shader_maps,
			projection_scale     = m.projection_scale if m.projection_scale > 0 else 1,
			projection_sharpness = m.projection_sharpness if m.projection_sharpness > 0 else 4,
			layers               = layers,
			env_intensity        = m.env_intensity if m.env_intensity > 0 else 1,
		}
	}
}

