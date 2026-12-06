#version 330
uniform sampler2D buf; // the stale picture
uniform sampler2D flow; // flow in pixels: (x,y)
uniform vec2 texel; // 1/width, 1/height
uniform float strength; 
uniform float max_drag;
in vec2 uv;
out vec4 color;

// this is cv2.remap in two lines
// flow is in pixels and texture coordinates run from 0 to 1, so multiplying by texel converts one to the other
// strength and clamp lines are STRENGTH and MAX_DRAG from CPU version
void main() {
    vec2 f = texture(flow, uv).xy * strength;
    f = clamp(f, -max_drag, max_drag);
    color = texture(buf, uv - f * texel);
}
