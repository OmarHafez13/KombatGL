#version 330 core
in vec2 TexCoords;
out vec4 FragColor;

uniform sampler2D screenTexture;
uniform float time;
uniform float lowHpPulse;      // 0..1 pulsing crimson vignette when fighter HP is critical
uniform float hitFlash;        // 0..1 chromatic aberration + impact punch on heavy blows
uniform float xrayMode;        // 0..1 MK X-Ray Bone-Breaker Finisher screen effect
uniform float finishHimTint;   // 0..1 ominous dark red atmosphere during FINISH HIM!

void main()
{
    vec2 uv = TexCoords;
    vec2 centered = uv - vec2(0.5);
    float dist = length(centered);

    // Chromatic aberration on heavy impacts or X-Ray mode
    float aber = hitFlash * 0.009 + xrayMode * 0.005;
    vec3 col;
    if (aber > 0.0001) {
        float r = texture(screenTexture, uv + centered * aber).r;
        float g = texture(screenTexture, uv).g;
        float b = texture(screenTexture, uv - centered * aber).b;
        col = vec3(r, g, b);
    } else {
        col = texture(screenTexture, uv).rgb;
    }

    // X-Ray Bone-Breaker Finisher Effect: high-contrast dark cyan clinical scan + scanlines
    if (xrayMode > 0.001) {
        float luma = dot(col, vec3(0.299, 0.587, 0.114));
        vec3 xrayCol = pow(vec3(luma), vec3(1.35)) * vec3(0.35, 0.92, 1.25);
        // Keep bright glowing bone/spark highlights super crisp
        xrayCol += max(col - vec3(0.55), vec3(0.0)) * 1.6;
        float scanline = 0.92 + 0.08 * sin(uv.y * 520.0 + time * 25.0);
        xrayCol *= scanline;
        float edgeVig = smoothstep(0.82, 0.25, dist);
        xrayCol *= mix(0.35, 1.15, edgeVig);
        col = mix(col, xrayCol, xrayMode);
    }

    // FINISH HIM! dramatic crimson arena darkening at screen edges
    if (finishHimTint > 0.001) {
        float vig = smoothstep(0.22, 0.78, dist);
        float pulse = 0.65 + 0.35 * sin(time * 7.0);
        col = mix(col, col * vec3(1.15, 0.35, 0.35) + vec3(0.22, 0.01, 0.01) * pulse, vig * finishHimTint * 0.75);
    }

    // Critical Health blood-red edge vignette
    if (lowHpPulse > 0.001) {
        float vig = smoothstep(0.30, 0.80, dist);
        float beat = 0.55 + 0.45 * abs(sin(time * 5.5));
        col = mix(col, vec3(0.75, 0.04, 0.04), vig * lowHpPulse * beat * 0.55);
    }

    // Subtle cinematic edge vignette + brief white impact flash
    col *= (1.0 - 0.18 * dist * dist);
    col += vec3(hitFlash * 0.16);

    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
