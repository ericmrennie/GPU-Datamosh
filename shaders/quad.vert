#version 330
// per vertex inputs
// each of the 4 corners supplies a position and a texture coordinate from the quad array you build in python
// the names have to match the names in your vertex_array call
in vec2 in_pos;
in vec2 in_uv;
// sends a value on to the next stage
out vec2 uv;

void main() {
    // copies the texture coordinate straight through
    uv = in_uv;
    // says where the corner goes
    gl_Position = vec4(in_pos, 0.0, 1.0);
}