// The frame's background where nothing is drawn in the push-block form
// (shading_push.odin's Background pass): its equirectangular map
// (background_map), or its prefiltered radiance when blurred, along each
// pixel's view ray at background.y's level, times background.x, as light
// (background.z: the map is linear, not sRGB-encoded).
layout(location = 0) out vec4 o_light;

void main() {
	vec2 ndc = vec2(gl_FragCoord.x / block[0].frame.x * 2.0 - 1.0, 1.0 - gl_FragCoord.y / block[0].frame.y * 2.0);
	// From the near plane (depth 1, reversed) to the far (0).
	vec4 p0 = block[0].inv_view_proj * vec4(ndc, 1.0, 1.0);
	vec4 p1 = block[0].inv_view_proj * vec4(ndc, 0.0, 1.0);
	vec3 dir = normalize(p1.xyz / p1.w - p0.xyz / p0.w);
	vec3 bg = textureLod(block[0].background_map, block[0].background_sampler, equirect_uv(dir), block[0].background.y).rgb;
	if (block[0].background.z == 0.0) {
		bg = linear_rgb(bg);
	}
	o_light = vec4(bg * block[0].background.x, 1.0);
}
