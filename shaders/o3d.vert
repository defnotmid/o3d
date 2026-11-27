// o3d's vertex stage for its own draws (oksl GLSL, compiled at load per
// variant, shading.odin): a mesh's vertex morphed by its active targets
// (GEOMETRY 0), a skinned one's also through its joints (1), or an exact
// shape's or particle's quad corner, which passes its quad on (2); for the
// colour pass (PASS 0), a shadow map's (1), or the frame's depth with
// motion blur (2), which also places it as at the shutter's opening (its
// instance's model, the camera, its morph targets and joints then). Every
// draw is instanced: its instance's row (o3d.Instance_Row) places it, a
// draw without instances its one row. The prelude (vertex_prelude)
// defines GEOMETRY, PASS and the material's FLAG_s and declares the
// uniforms (Draw_Block's fields as u_<field>) and O3D_COMMON.

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 uv;
layout(location = 3) in vec2 uv1;
// sRGB bytes and alpha (o3d.Vertex.color), normalized.
layout(location = 4) in vec4 color;
#if GEOMETRY == 1
layout(location = 5) in uvec4 joints;
layout(location = 6) in vec4 weights;
#endif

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

#if GEOMETRY != 2
// o3d.Morph_Delta: the draw's targets' deltas, vertex by vertex (the draw's
// vertices counted from 0: gl_VertexID).
struct Morph_Delta {
	vec4 position;
	vec4 normal;
};

layout(std430) readonly buffer Morph_Deltas {
	Morph_Delta deltas[];
} morphDeltas;
#endif

// The frame's instance rows (o3d.Instance_Row, its matrices by their
// columns): the draw's from u_instance.x, this instance gl_InstanceID past.
struct Instance_Row {
	vec4 m0;
	vec4 m1;
	vec4 m2;
	vec4 m3;
	vec4 n0;
	vec4 n1;
	vec4 n2;
	vec4 o0;
	vec4 o1;
	vec4 o2;
	vec4 o3;
	vec4 tint;
	vec4 emissive;
};

layout(std430) readonly buffer Instance_Rows {
	Instance_Row rows[];
} instanceRows;

#if GEOMETRY == 1
// The frame's joint table (o3d.joint_table): the draw's joints now from
// u_skin.x, at the shutter's opening from u_skin.y.
// A joint's matrix by its columns (o3d.Mat4's layout).
struct Joint {
	vec4 c0;
	vec4 c1;
	vec4 c2;
	vec4 c3;
};

layout(std430) readonly buffer Skin_Joints {
	Joint mats[];
} skinJoints;

mat4 joint_matrix(uint i) {
	Joint j = skinJoints.mats[i];
	return mat4(j.c0, j.c1, j.c2, j.c3);
}

mat4 skin_matrix(uint base) {
	return joint_matrix(base + joints.x) * weights.x + joint_matrix(base + joints.y) * weights.y + joint_matrix(base + joints.z) * weights.z + joint_matrix(base + joints.w) * weights.w;
}
#endif

#if PASS == 2
// The vertex as at the shutter's opening: its targets then, its joints then.
vec3 opened_position() {
	vec3 pos = position;
#if GEOMETRY != 2
	for (uint k = 0u; k < u_opened_morph_info.x; k++) {
		pos += morphDeltas.deltas[u_opened_morph_bases[k >> 2u][k & 3u] + uint(gl_VertexID)].position.xyz * u_opened_morph_weights[k >> 2u][k & 3u];
	}
#endif
#if GEOMETRY == 1
	pos = (skin_matrix(u_skin.y) * vec4(pos, 1.0)).xyz;
#endif
	return pos;
}
#endif

void main() {
	vec3 pos = position;
	vec3 norm = normal;
#if GEOMETRY != 2
	for (uint k = 0u; k < u_morph_info.x; k++) {
		uint base = u_morph_bases[k >> 2u][k & 3u];
		float w = u_morph_weights[k >> 2u][k & 3u];
		Morph_Delta d = morphDeltas.deltas[base + uint(gl_VertexID)];
		pos += d.position.xyz * w;
		norm += d.normal.xyz * w;
	}
#endif
#if GEOMETRY == 1
	mat4 skin = skin_matrix(u_skin.x);
	pos = (skin * vec4(pos, 1.0)).xyz;
	norm = (skin * vec4(norm, 0.0)).xyz;
#endif
	Instance_Row r = instanceRows.rows[u_instance.x + uint(gl_InstanceID)];
	mat4 model = mat4(r.m0, r.m1, r.m2, r.m3);
	vec4 world = model * vec4(pos, 1.0);
	gl_Position = u_view_proj * world;
#if PASS == 0
	v_world = world.xyz;
	v_normal = mat3(r.n0.xyz, r.n1.xyz, r.n2.xyz) * norm;
	v_color = vec4(linear_rgb(color.rgb), color.a);
#ifdef FLAG_INSTANCE_TINT
	v_tint = r.tint.rgb;
	v_emissive = r.emissive;
#endif
#ifdef FLAG_TRANSMISSION
	v_scale = vec3(length(r.m0.xyz), length(r.m1.xyz), length(r.m2.xyz));
#endif
#ifdef FLAG_TRIPLANAR
	if (u_instance.y != 0u) {
		v_local = pos;
		v_frame0 = r.m0.xyz;
		v_frame1 = r.m1.xyz;
		v_frame2 = r.m2.xyz;
		v_back0 = r.n0.xyz;
		v_back1 = r.n1.xyz;
		v_back2 = r.n2.xyz;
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
	mat4 opened = mat4(r.o0, r.o1, r.o2, r.o3);
	v_opened = (u_opened_view_proj * (opened * vec4(opened_position(), 1.0))).xyw;
#endif
	v_uv = uv;
	v_uv1 = uv1;
#if GEOMETRY == 2
	v_quad = uint(gl_VertexID) / 4u;
#endif
}
