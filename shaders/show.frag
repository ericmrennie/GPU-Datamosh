#version 330
// a uniform is a value set from Python that stays the same for every pixel
// sampler2D refers to a texture - it reads from texture unit 0 unless you say otherwise
// which matches tex.use(0) call in your loop
uniform sampler2D tex;
// receives the vertex shader's uv, interpolated
// the name and type must match the vertex shader's out
in vec2 uv;
// the pixel's final color - this is what gets written to the window
out vec4 color;

void main() {
    // looks up the texture at that coordinate and returns the color there
    color = texture(tex, uv);
}