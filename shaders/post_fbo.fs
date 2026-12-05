#version 330 core
in vec2 TexCoords;
out vec4 FragColor;

uniform sampler2D screenTexture;
uniform float time;
uniform float lowHpPulse;      // 0..1 pulsing crimson vignette when fighter HP is critical
uniform float hitFlash;        // 0..1 chromatic aberration + radial zoom punch on heavy blows
uniform float xrayMode;        // 0..1 MK X-Ray Bone-Breaker Finisher screen effect
uniform float finishHimTint;   // 0..1 ominous dark red atmosphere during FINISH HIM!
uniform vec2 shockCenter;      // Screen UV (0..1) of latest heavy hit impact
uniform float shockTime;       // 0..1 expanding refractive shockwave progress (<0 = inactive)
uniform vec2 texelSize;        // 1.0 / vec2(width, height) for HDR Bloom kernel

// Narkowicz ACES Filmic HDR Tone Mapping Curve
vec3 acesFilm(vec3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 extractBright(vec3 c)
{
    float lum = max(max(c.r, c.g), c.b);
    float knee = smoothstep(0.78, 1.35, lum);
    return c * knee;
}

void main()
{
    vec2 uv = TexCoords;
    vec2 aspect = vec2(texelSize.y / max(texelSize.x, 1e-5), 1.0);

    // 1. Screen-Space Refractive Impact Shockwave Ring!
    if (shockTime >= 0.0 && shockTime < 1.0) {
        vec2 delta = (uv - shockCenter) * aspect;
        float r = length(delta);
        float waveRadius = shockTime * 0.58;
        float bandWidth = 0.055;
        float distWave = abs(r - waveRadius);
        if (distWave < bandWidth && r > 1e-4) {
            float profile = (1.0 - distWave / bandWidth);
            profile = profile * profile * sin((r - waveRadius) / bandWidth * 3.14159);
            float fade = (1.0 - shockTime) * (1.0 - shockTime);
            uv += normalize(delta) * (profile * 0.022 * fade) / aspect;
        }
    }

    vec2 centered = uv - vec2(0.5);
    float dist = length(centered);

    // 2. Chromatic Aberration + Subtle Impact Radial Zoom Blur on Heavy Blows
    float aber = hitFlash * 0.011 + xrayMode * 0.005;
    vec3 col;
    if (aber > 0.0001) {
        vec2 zoomOff = centered * (hitFlash * 0.014);
        float r = texture(screenTexture, uv + centered * aber - zoomOff * 0.5).r;
        float g = texture(screenTexture, uv - zoomOff).g;
        float b = texture(screenTexture, uv - centered * aber - zoomOff * 1.5).b;
        col = vec3(r, g, b);
    } else {
        col = texture(screenTexture, uv).rgb;
    }

    // 3. 6-Tap Hardware-Bilinear Golden-Angle HDR Bright-Pass Bloom
    vec3 bloom = vec3(0.0);
    const float golden = 2.39996323;
    for (int i = 0; i < 6; i++) {
        float fi = float(i) + 0.5;
        float rad = sqrt(fi / 6.0) * 8.5;
        float ang = fi * golden;
        vec2 off = vec2(cos(ang), sin(ang)) * texelSize * rad;
        bloom += extractBright(texture(screenTexture, clamp(uv + off, 0.001, 0.999)).rgb);
    }
    col += (bloom / 6.0) * 0.52;

    // 4. X-Ray Bone-Breaker Finisher Effect: clinical cyan scan + glowing bone highlights
    if (xrayMode > 0.001) {
        float luma = dot(col, vec3(0.299, 0.587, 0.114));
        vec3 xrayCol = pow(vec3(max(luma, 0.0)), vec3(1.25)) * vec3(0.32, 0.92, 1.32);
        xrayCol += max(col - vec3(0.55), vec3(0.0)) * 1.4;
        float scanline = 0.92 + 0.08 * sin(uv.y * 520.0 + time * 25.0);
        xrayCol *= scanline;
        float edgeVig = smoothstep(0.84, 0.24, dist);
        xrayCol *= mix(0.35, 1.15, edgeVig);
        col = mix(col, xrayCol, xrayMode);
    }

    // 5. FINISH HIM! dramatic crimson arena grading at screen edges
    if (finishHimTint > 0.001) {
        float vig = smoothstep(0.22, 0.78, dist);
        float pulse = 0.65 + 0.35 * sin(time * 7.0);
        col = mix(col, col * vec3(1.18, 0.32, 0.32) + vec3(0.24, 0.01, 0.01) * pulse, vig * finishHimTint * 0.75);
    }

    // 6. Critical Health blood-red heartbeat edge vignette
    if (lowHpPulse > 0.001) {
        float vig = smoothstep(0.30, 0.80, dist);
        float beat = 0.55 + 0.45 * abs(sin(time * 5.5));
        col = mix(col, vec3(0.85, 0.03, 0.03), vig * lowHpPulse * beat * 0.55);
    }

    // 7. Impact Exposure Punch + ACES Filmic HDR Tone Mapping + Cinematic Vignette
    col *= (1.0 + hitFlash * 0.24);
    col = acesFilm(col * 1.08);
    // Slight S-curve contrast polish
    col = mix(col, smoothstep(0.0, 1.0, col), 0.14);
    col *= (1.0 - 0.16 * dist * dist);

    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
