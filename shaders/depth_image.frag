// The frame's depth as distance in the push-block form (shading_push.odin's
// Depth_Image pass): rgb the distance along the camera's axis
// (o3d.view_depth) and a 1 where something was drawn; rgb params.z and a 0
// where nothing was. params: the camera's near and far, the far for empty
// pixels, 1 when orthographic; frame: the frame's width and height.
layout(location = 0) out vec4 o_depth;

void main() {
	float d = textureLod(depth_map, depth_sampler, gl_FragCoord.xy / frame.xy, 0.0).r;
	if (d <= 0.0) {
		o_depth = vec4(params.zzz, 0.0);
		return;
	}
	float near = params.x;
	float far = params.y;
	float v = params.w != 0.0 ? far - d * (far - near) : near * far / (near + d * (far - near));
	o_depth = vec4(v, v, v, 1.0);
}
