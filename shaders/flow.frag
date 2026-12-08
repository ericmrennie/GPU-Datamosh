#version 330
uniform sampler2D curr_tex;
uniform sampler2D prev_tex;
uniform vec2 texel;
uniform int radius;
uniform float border;
uniform float det_threshold;
in vec2 uv;
out vec4 color;

float gray(sampler2D t, vec2 p) {
    return texture(t, p).r;
}

void main() {
    float sum_xx = 0.0;
    float sum_yy = 0.0;
    float sum_xy = 0.0;
    float sum_xt = 0.0;
    float sum_yt = 0.0;

    // double loop replaces cv2.boxFilter. Each pixel gathers its own neighbors 
    for (int j = -radius; j <= radius; j++) {
        for (int i = -radius; i <= radius; i++) {
            vec2 p = uv + vec2(float(i), float(j)) * texel;

            // same as np.gradient
            // each is a central difference (half of the right neighbor minus the left), and it's 
            // computed at every tap of the window instead of once for the whole image
            float Ix = 0.5 * (gray(curr_tex, p + vec2(texel.x, 0.0)) - gray(curr_tex, p - vec2(texel.x, 0.0)));
            float Iy = 0.5 * (gray(curr_tex, p + vec2(0.0, texel.y)) - gray(curr_tex, p - vec2(0.0, texel.y)));
            // same as curr - prev
            float It = gray(curr_tex, p) - gray(prev_tex, p);

            sum_xx += Ix * Ix;
            sum_yy += Iy * Iy;
            sum_xy += Ix * Iy;
            sum_xt += Ix * It;
            sum_yt += Iy * It;
        }
    }

    // dividing by count is normalize=True (divides the sum of pixels inside the filter window by the total number of pixels in that kernel)
    float count = float((2 * radius + 1) * (2 * radius + 1));
    float a = sum_xx / count;
    float b = sum_xy / count;
    float d = sum_yy / count;
    float xt = sum_xt / count;
    float yt = sum_yt / count;

    float det = a * d - b * b;

    vec2 flow = vec2(0.0);
    // replaces has_texture and safe-denominator trick. a shader can skip the division, so there's no need to substitute a safe-denominator
    if (det > det_threshold) {
        flow = vec2(-d * xt + b * yt,
                    b * xt - a * yt) / det;
    }

    // the four-border blanking lines, expressed in uv units
    vec2 margin = border*texel;
    if (any(lessThan(uv, margin)) || any(greaterThan(uv, 1.0 - margin))) {
        flow = vec2(0.0);
    }

    color = vec4(flow, 0.0, 1.0);
}