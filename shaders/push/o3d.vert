// o3d's vertex stage for its own draws in the push-block form (oksl GLSL,
// Layout.Oplat, shading_push.odin): a mesh's vertex morphed by its active
// targets (GEOMETRY 0), a skinned one's also through its joints (1), or an
// exact shape's or particle's quad corner, which passes its quad on (2); for
// the colour pass (PASS 0), a shadow map's (1), or the frame's depth with
// motion blur (2), which also places it as at the shutter's opening (its
// instance's model, the camera, its morph targets and joints then). Every
// draw is instanced: its instance's row (o3d.Instance_Row) places it, a
// draw without instances its one row.
//
// The vertex is pulled from `verts` (and a skinned one's joints and weights
// from `skin`), both at the draw's geometry's first vertex: gl_VertexID
// counts from there. The prelude (vertex_prelude) defines GEOMETRY, PASS
// and the material's FLAG_s, O3D_COMMON, the structs and the push block.

#if PASS == 0
out vec3 v_world;
out vec3 v_normal;
// Linear, as it is interpolated.
out vec4 v_color;
#ifdef FLAG_INSTANCE_TINT
// The instance's colour (linear) and emissive (linear, in place of the
// material's when w is 1).
flat out vec3 v_tint;
flat out vec4 v_emissive;
#endif
#ifdef FLAG_TRANSMISSION
// The instance's model's axis scales (three.js scales glass's refracted
// ray by them).
flat out vec3 v_scale;
#endif
#ifdef FLAG_TRIPLANAR
// The fragment in the projection's frame (its object's, or the world's),
// that frame's axes in the world (a world normal to the frame's: their
// dots) and its normal matrix (back to the world's).
out vec3 v_local;
flat out vec3 v_frame0;
flat out vec3 v_frame1;
flat out vec3 v_frame2;
flat out vec3 v_back0;
flat out vec3 v_back1;
flat out vec3 v_back2;
#endif
#ifdef CUSTOM_MATERIAL
flat out uint v_instance_id;
flat out vec3 v_instance_color;
#endif
#endif
out vec2 v_uv;
out vec2 v_uv1;
#if PASS == 2
// Clip x, y and w at the shutter's opening.
out vec3 v_opened;
#endif
#if GEOMETRY == 2
flat out uint v_quad;
#endif

#if GEOMETRY == 1
// The vertex's joints (o3d.Skin_Vertex.joints: four u16s in two words).
uvec4 o3d_vertex_joints() {
	uvec2 j = skin[gl_VertexID].joints;
	return uvec4(j.x & 0xFFFFu, j.x >> 16u, j.y & 0xFFFFu, j.y >> 16u);
}

// The frame's joint table (o3d.joint_table): the draw's joints now from
// draw.skin.x, at the shutter's opening from draw.skin.y.
mat4 o3d_skin_matrix(uint base) {
	uvec4 j = o3d_vertex_joints();
	vec4 w = skin[gl_VertexID].weights;
	return joints[base + j.x] * w.x + joints[base + j.y] * w.y + joints[base + j.z] * w.z + joints[base + j.w] * w.w;
}
#endif

#if PASS == 2
// The vertex as at the shutter's opening: its targets then, its joints then.
vec3 o3d_opened_position() {
	vec3 pos = verts[gl_VertexID].position;
#if GEOMETRY != 2
	for (uint k = 0u; k < draw[0].opened_morph_info.x; k++) {
		pos += deltas[draw[0].opened_morph_bases[k >> 2u][k & 3u] + uint(gl_VertexID)].position.xyz * draw[0].opened_morph_weights[k >> 2u][k & 3u];
	}
#endif
#if GEOMETRY == 1
	pos = (o3d_skin_matrix(draw[0].skin.y) * vec4(pos, 1.0)).xyz;
#endif
	return pos;
}

#ifdef CUSTOM_POSITION
void o3d_opened_pose(out vec3 pos, out vec3 norm) {
	pos = verts[gl_VertexID].position;
	norm = verts[gl_VertexID].normal;
#if GEOMETRY != 2
	for (uint k = 0u; k < draw[0].opened_morph_info.x; k++) {
		uint d = draw[0].opened_morph_bases[k >> 2u][k & 3u] + uint(gl_VertexID);
		float w = draw[0].opened_morph_weights[k >> 2u][k & 3u];
		pos += deltas[d].position.xyz * w;
		norm += deltas[d].normal.xyz * w;
	}
#endif
#if GEOMETRY == 1
	mat4 skinned = o3d_skin_matrix(draw[0].skin.y);
	pos = (skinned * vec4(pos, 1.0)).xyz;
	norm = (skinned * vec4(norm, 0.0)).xyz;
#endif
}

mat3 o3d_cofactor_normal(mat4 m) {
	mat3 a = mat3(m);
	mat3 cf = mat3(cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1]));
	float det = dot(a[0], cf[0]);
	return abs(det) > 1e-12 ? cf * (1.0 / det) : a;
}
#endif
#endif

void main() {
	vec3 pos = verts[gl_VertexID].position;
	vec3 norm = verts[gl_VertexID].normal;
#if GEOMETRY != 2
	for (uint k = 0u; k < draw[0].morph_info.x; k++) {
		uint d = draw[0].morph_bases[k >> 2u][k & 3u] + uint(gl_VertexID);
		float w = draw[0].morph_weights[k >> 2u][k & 3u];
		pos += deltas[d].position.xyz * w;
		norm += deltas[d].normal.xyz * w;
	}
#endif
#if GEOMETRY == 1
	mat4 skinned = o3d_skin_matrix(draw[0].skin.x);
	pos = (skinned * vec4(pos, 1.0)).xyz;
	norm = (skinned * vec4(norm, 0.0)).xyz;
#endif
	uint r = draw[0].instance.x + uint(gl_InstanceID);
	mat4 model = mat4(rows[r].model[0], rows[r].model[1], rows[r].model[2], rows[r].model[3]);
#if PASS == 0 || defined(CUSTOM_POSITION)
	mat3 norm_mat = mat3(rows[r].normal[0].xyz, rows[r].normal[1].xyz, rows[r].normal[2].xyz);
	uint c = verts[gl_VertexID].color;
	vec4 color = vec4(uvec4(c, c >> 8u, c >> 16u, c >> 24u) & 255u) / 255.0;
	vec4 vcol = vec4(linear_rgb(color.rgb), color.a);
#endif
#ifdef CUSTOM_POSITION
	Vertex_In vin = Vertex_In(
		pos, norm, verts[gl_VertexID].uv, verts[gl_VertexID].uv1, vcol,
		uint(gl_VertexID), uint(gl_InstanceID), rows[r].tint.rgb,
		model, norm_mat,
		frame[0].view, frame[0].proj, draw[0].view_proj,
		frame[0].eye.xyz, frame[0].camera.z != 0.0
	);
	Vertex_Out vout = position(vin, params[0]);
	pos = vout.position;
	norm = vout.normal;
	vec4 world = model * vec4(pos, 1.0);
	gl_Position = vout.use_clip ? vout.clip_position : draw[0].view_proj * world;
#else
	vec4 world = model * vec4(pos, 1.0);
	gl_Position = draw[0].view_proj * world;
#endif
#if PASS == 0
	v_world = world.xyz;
	v_normal = norm_mat * norm;
	// sRGB bytes and alpha (o3d.Vertex.color), normalized.
	v_color = vcol;
#ifdef CUSTOM_MATERIAL
	v_instance_id = uint(gl_InstanceID);
	v_instance_color = rows[r].tint.rgb;
#endif
#ifdef FLAG_INSTANCE_TINT
	v_tint = rows[r].tint.rgb;
	v_emissive = rows[r].emissive;
#endif
#ifdef FLAG_TRANSMISSION
	v_scale = vec3(length(rows[r].model[0].xyz), length(rows[r].model[1].xyz), length(rows[r].model[2].xyz));
#endif
#ifdef FLAG_TRIPLANAR
	if (draw[0].instance.y != 0u) {
		v_local = pos;
		v_frame0 = rows[r].model[0].xyz;
		v_frame1 = rows[r].model[1].xyz;
		v_frame2 = rows[r].model[2].xyz;
		v_back0 = rows[r].normal[0].xyz;
		v_back1 = rows[r].normal[1].xyz;
		v_back2 = rows[r].normal[2].xyz;
	} else {
		v_local = world.xyz;
		v_frame0 = vec3(1.0, 0.0, 0.0);
		v_frame1 = vec3(0.0, 1.0, 0.0);
		v_frame2 = vec3(0.0, 0.0, 1.0);
		v_back0 = v_frame0;
		v_back1 = v_frame1;
		v_back2 = v_frame2;
	}
#endif
#endif
#if PASS == 2
	mat4 opened = mat4(rows[r].opened[0], rows[r].opened[1], rows[r].opened[2], rows[r].opened[3]);
#ifdef CUSTOM_POSITION
	vec3 opos, onorm;
	o3d_opened_pose(opos, onorm);
	Vertex_In vin_open = Vertex_In(
		opos, onorm, verts[gl_VertexID].uv, verts[gl_VertexID].uv1, vcol,
		uint(gl_VertexID), uint(gl_InstanceID), rows[r].tint.rgb,
		opened, o3d_cofactor_normal(opened),
		frame[0].opened_view, frame[0].opened_proj, draw[0].opened_view_proj,
		frame[0].opened_eye.xyz, frame[0].camera.z != 0.0
	);
	Vertex_Out vo_open = position(vin_open, params_opened[0]);
	vec4 clip_o = vo_open.use_clip ? vo_open.clip_position : draw[0].opened_view_proj * (opened * vec4(vo_open.position, 1.0));
	v_opened = clip_o.xyw;
#else
	v_opened = (draw[0].opened_view_proj * (opened * vec4(o3d_opened_position(), 1.0))).xyw;
#endif
#endif
	v_uv = verts[gl_VertexID].uv;
	v_uv1 = verts[gl_VertexID].uv1;
#if GEOMETRY == 2
	v_quad = uint(gl_VertexID) / 4u;
#endif
}
