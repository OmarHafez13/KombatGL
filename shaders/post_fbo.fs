#version 330 core
in vec2 TexCoords;
out vec4 FragColor;

uniform sampler2D screenTexture;
uniform sampler2D depthTexture;
uniform float time;
uniform float lowHpPulse;      // 0..1 pulsing crimson vignette when fighter HP is critical
uniform float hitFlash;        // 0..1 chromatic aberration + radial zoom punch on heavy blows
uniform float xrayMode;        // 0..1 MK X-Ray Bone-Breaker Finisher screen effect
uniform float finishHimTint;   // 0..1 ominous dark red atmosphere during FINISH HIM!
uniform vec2 shockCenter;      // Screen UV (0..1) of latest heavy hit impact
uniform float shockTime;       // 0..1 expanding refractive shockwave progress (<0 = inactive)
uniform vec2 texelSize;        // 1.0 / vec2(width, height) for Bloom, SSAO & Bokeh DoF kernels
uniform float dofStrength;     // 0..1 cinematic Depth-of-Field strength (Intro / X-Ray / Char Select)
uniform float focusDist;       // World-space focal plane distance from active camera

// New Next-Gen Post-Process Graphics Passes & Live Pipeline Toggles!
uniform bool enableSSAO;
uniform bool enableGodRays;
uniform bool enablePostHDR;
uniform int postDebugMode;     // 6 = Visualize Raw Screen-Space Ambient Occlusion (SSAO) Map!
uniform vec2 sunScreenPos;     // Screen-space UV of Moon / Dungeon Grate / Torii Aurora / Raijin Halo
uniform vec3 godRayColor;      // Stage-specific volumetric scattering radiance (0 = offscreen)

float linearizeDepth(float d)
{
    float z = d * 2.0 - 1.0;
    const float n = 0.1;
    const float f = 90.0;
    return (2.0 * n * f) / max(f + n - z * (f - n), 1e-4);
}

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

// 10-Tap Golden-Spiral Depth-Buffer Screen-Space Ambient Occlusion (SSAO) with Range Check!
float computeSSAO(vec2 uv)
{
    float rawD = texture(depthTexture, uv).r;
    if (rawD >= 0.9992) {
        return 1.0; // Skybox background has zero contact occlusion
    }
    float centerZ = linearizeDepth(rawD);
    float radPx = clamp(26.0 / max(centerZ, 1.4), 2.5, 16.0);
    float hashAng = fract(sin(dot(uv * 1024.0, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
    const float golden = 2.39996323;

    float occ = 0.0;
    for (int i = 0; i < 10; i++) {
        float fi = float(i) + 0.5;
        float r = sqrt(fi / 10.0) * radPx;
        float ang = fi * golden + hashAng;
        vec2 sUv = clamp(uv + vec2(cos(ang), sin(ang)) * texelSize * r, 0.001, 0.999);
        float sRaw = texture(depthTexture, sUv).r;
        if (sRaw < 0.9992) {
            float sampleZ = linearizeDepth(sRaw);
            float diff = centerZ - sampleZ;
            // Range check prevents foreground fighter silhouettes from casting dark halos onto far pillars!
            float rangeCheck = smoothstep(0.0, 1.0, 0.52 / max(abs(diff), 1e-4));
            occ += ((diff > 0.028) ? 1.0 : 0.0) * rangeCheck;
        }
    }
    return clamp(1.0 - (occ / 10.0) * 0.72, 0.34, 1.0);
}

// 16-Step Radial Screen-Space Volumetric Light Scattering ("God Rays" / Crepuscular Shafts)!
vec3 computeGodRays(vec2 uv, vec2 aspect)
{
    if (!enableGodRays || dot(godRayColor, godRayColor) < 1e-5) {
        return vec3(0.0);
    }
    vec2 toSun = uv - sunScreenPos;
    float sunDist = length(toSun * aspect);
    float radialWindow = smoothstep(1.25, 0.04, sunDist);
    if (radialWindow <= 0.005) {
        return vec3(0.0);
    }

    vec2 deltaUv = toSun * (0.78 / 16.0);
    vec2 marchUv = uv;
    float decay = 1.0;
    vec3 accum = vec3(0.0);

    for (int i = 0; i < 16; i++) {
        marchUv -= deltaUv;
        vec2 cUv = clamp(marchUv, 0.001, 0.999);
        float d = texture(depthTexture, cUv).r;
        vec3 sCol = texture(screenTexture, cUv).rgb;
        // Sky openings (d > 0.9985) and bright HDR halos scatter volumetric beams; 3D fighters occlude them!
        float skyMask = smoothstep(0.9975, 0.9995, d);
        float hdrGlow = smoothstep(1.15, 2.10, max(max(sCol.r, sCol.g), sCol.b)) * 0.45;
        float openMask = max(skyMask, hdrGlow);
        accum += sCol * openMask * decay;
        decay *= 0.925;
    }
    return (accum / 16.0) * godRayColor * radialWindow;
}

void main()
{
    vec2 uv = TexCoords;
    vec2 aspect = vec2(texelSize.y / max(texelSize.x, 1e-5), 1.0);

    // Pure SSAO Debug Mode (#6 on [V] key) for TA / Professor Viva Demonstration!
    if (postDebugMode == 6) {
        float aoVis = computeSSAO(uv);
        FragColor = vec4(vec3(pow(aoVis, 1.25)), 1.0);
        return;
    }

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

    // 2. Chromatic Aberration + Radial Impact Lens Split on Heavy Blows & Arcane Blasts
    float aber = (hitFlash * 0.014 + xrayMode * 0.006) * (0.35 + 1.15 * dist);
    vec3 col;
    if (aber > 0.0001) {
        vec2 zoomOff = centered * (hitFlash * 0.016);
        float r = texture(screenTexture, clamp(uv + centered * aber - zoomOff * 0.5, 0.001, 0.999)).r;
        float g = texture(screenTexture, clamp(uv - zoomOff, 0.001, 0.999)).g;
        float b = texture(screenTexture, clamp(uv - centered * aber - zoomOff * 1.5, 0.001, 0.999)).b;
        col = vec3(r, g, b);
    } else {
        col = texture(screenTexture, uv).rgb;
    }

    // 2b. Hardware Depth-Buffer Bokeh Depth-of-Field (Keeps foreground fighters tack-sharp!)
    const float golden = 2.39996323;
    if (enablePostHDR && dofStrength > 0.01) {
        float linD = linearizeDepth(texture(depthTexture, uv).r);
        float coc = clamp((abs(linD - focusDist) - 2.1) / 14.0, 0.0, 1.0) * dofStrength;
        if (coc > 0.02) {
            vec3 dofAcc = col;
            float wSum = 1.0;
            for (int i = 0; i < 8; i++) {
                float fi = float(i) + 0.5;
                float rad = sqrt(fi / 8.0) * 6.8 * coc;
                float ang = fi * golden + 0.7;
                vec2 sUv = clamp(uv + vec2(cos(ang), sin(ang)) * texelSize * rad, 0.001, 0.999);
                float sD = linearizeDepth(texture(depthTexture, sUv).r);
                float sWeight = smoothstep(focusDist + 1.4, focusDist + 4.5, sD);
                dofAcc += texture(screenTexture, sUv).rgb * sWeight;
                wSum += sWeight;
            }
            col = dofAcc / wSum;
        }
    }

    // 2c. Screen-Space Ambient Occlusion (SSAO) grounding armor crevices, hat brims & flagstones!
    if (enableSSAO) {
        float ao = computeSSAO(uv);
        // Preserve bright HDR emissives (flames, lightning, glowing eyes) from being dimmed by AO
        float emPreserve = clamp(max(max(col.r, col.g), col.b) - 0.95, 0.0, 1.0);
        col *= mix(ao, 1.0, emPreserve);
    }

    // 3. 6-Tap Golden-Angle HDR Bright-Pass Bloom + 16-Step Volumetric Crepuscular God Rays!
    if (enablePostHDR) {
        vec3 bloom = vec3(0.0);
        for (int i = 0; i < 6; i++) {
            float fi = float(i) + 0.5;
            float rad = sqrt(fi / 6.0) * 8.5;
            float ang = fi * golden;
            vec2 off = vec2(cos(ang), sin(ang)) * texelSize * rad;
            bloom += extractBright(texture(screenTexture, clamp(uv + off, 0.001, 0.999)).rgb);
        }
        col += (bloom / 6.0) * 0.52;
    }

    col += computeGodRays(uv, aspect);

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

    // 7. Impact Exposure Punch + ACES Filmic HDR Tone Mapping (or LDR clamp when toggled off!)
    col *= (1.0 + hitFlash * 0.24);
    if (enablePostHDR) {
        col = acesFilm(col * 1.08);
        col = mix(col, smoothstep(0.0, 1.0, col), 0.14);
    } else {
        col = clamp(col, 0.0, 1.0);
    }
    col *= (1.0 - 0.16 * dist * dist);

    FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
