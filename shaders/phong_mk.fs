#version 330 core
in vec3 FragPos;
in vec3 LocalPos;
in vec3 Normal;
in vec2 TexCoord;
in vec4 FragPosLightSpace;

out vec4 FragColor;

struct DirLight {
    vec3 direction;
    vec3 ambient;
    vec3 diffuse;
    vec3 specular;
};

struct PointLight {
    vec3 position;
    vec3 color;
    float intensity;
    float linear;
    float quadratic;
};

#define MAX_POINT_LIGHTS 6

uniform sampler2D diffuseMap;
uniform sampler2D specularMap;
uniform sampler2D normalMap;
uniform sampler2D shadowMap;
uniform samplerCube envSkybox;

uniform bool useTexture;
uniform bool useSpecularMap;
uniform bool useNormalMap;
uniform float normalStrength;

// Live CG Pipeline Toggles & PBR-Lite Environment Mapping
uniform bool enableShadows;
uniform bool enableNormalMaps;
uniform bool enableIBL;
uniform float envReflectivity;

// Per-Fighter Procedural Surface FX: (x=battleDamage, y=frostCoat, z=burnEmbers, w=shockVeins)
uniform vec4 statusFX;
uniform float shaderTime;

uniform vec3 baseColor;
uniform vec3 emissiveColor;
uniform float specStrength;
uniform float shininess;
uniform float alpha;
uniform float wrapLighting;

uniform vec3 rimColor;
uniform float rimStrength;

uniform vec3 viewPos;
uniform DirLight dirLight;
uniform int numPointLights;
uniform PointLight pointLights[MAX_POINT_LIGHTS];

uniform vec3 fogColor;
uniform float fogDensity;
uniform vec3 underLightColor;

// Rendering Pipeline Debug Modes:
// 0 = Full HDR Lit + PCF Shadows + Tangent Normal Map + Cubemap IBL + Battle FX + Fog
// 1 = Unlit Wireframe / Hitboxes
// 2 = World-Space Perturbed Surface Normals (shows normal maps + battle scratches!)
// 3 = Specular + Cubemap IBL Reflections Only
// 4 = Linearized Depth Buffer
// 5 = Real-Time 2048x2048 PCF Shadow Map & Light Occlusion View
uniform int debugMode;

float linearizeDepth(float depth)
{
    const float near = 0.1;
    const float far = 90.0;
    float z = depth * 2.0 - 1.0;
    return (2.0 * near * far) / (far + near - z * (far - near));
}

// Fast 3D procedural value/gyroid noise in object-local space (sticks to moving limbs!)
float surfaceField(vec3 p, float freq)
{
    vec3 q = p * freq;
    return sin(q.x * 1.7 + cos(q.y * 2.3 + q.z * 1.9)) * cos(q.z * 2.1 - sin(q.x * 2.5));
}

// Screen-space derivative Cotangent Frame (TBN) Normal Mapping
vec3 perturbNormal(vec3 N, vec3 worldPos, vec2 uv)
{
    vec3 mapN = texture(normalMap, uv).xyz * 2.0 - 1.0;
    mapN.xy *= normalStrength;

    vec3 dp1 = dFdx(worldPos);
    vec3 dp2 = dFdy(worldPos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);

    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;

    float maxLen2 = max(dot(T, T), dot(B, B));
    if (maxLen2 < 1e-9) {
        return N;
    }
    float invmax = inversesqrt(maxLen2);
    mat3 TBN = mat3(T * invmax, B * invmax, N);
    return normalize(TBN * mapN);
}

// 9-Tap Rotated Poisson-Disk Percentage-Closer Filtering (PCF) Soft Shadow Mapping!
const vec2 POISSON_9[9] = vec2[](
    vec2( 0.000,  0.000),
    vec2(-0.707,  0.707),
    vec2( 0.707,  0.707),
    vec2(-0.707, -0.707),
    vec2( 0.707, -0.707),
    vec2( 0.000,  1.000),
    vec2( 1.000,  0.000),
    vec2( 0.000, -1.000),
    vec2(-1.000,  0.000)
);

float calcDirectionalShadow(vec4 fragPosLightSpace, vec3 norm, vec3 lightDir)
{
    if (!enableShadows) {
        return 0.0;
    }
    vec3 projCoords = fragPosLightSpace.xyz / max(fragPosLightSpace.w, 1e-5);
    projCoords = projCoords * 0.5 + 0.5;
    if (projCoords.z > 0.999 || projCoords.x < 0.0 || projCoords.x > 1.0 || projCoords.y < 0.0 || projCoords.y > 1.0) {
        return 0.0;
    }

    // Slope-scaled depth bias eliminates surface shadow acne while keeping contact tight
    float bias = max(0.0024 * (1.0 - max(dot(norm, lightDir), 0.0)), 0.00065);
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));

    // Per-pixel spatial hash rotation turns 9 samples into silky-smooth soft penumbras
    float hashAng = fract(sin(dot(FragPos.xz, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
    float cs = cos(hashAng);
    float sn = sin(hashAng);
    mat2 rot = mat2(cs, -sn, sn, cs);

    float shadow = 0.0;
    float spread = 1.65;
    for (int i = 0; i < 9; i++) {
        vec2 off = (rot * POISSON_9[i]) * texelSize * spread;
        float pcfDepth = texture(shadowMap, projCoords.xy + off).r;
        shadow += (projCoords.z - bias > pcfDepth) ? 1.0 : 0.0;
    }
    return shadow / 9.0;
}

void main()
{
    if (debugMode == 1) {
        FragColor = vec4(baseColor + emissiveColor, alpha);
        return;
    }

    vec3 norm = normalize(Normal);
    if (enableNormalMaps && useNormalMap && normalStrength > 0.001) {
        norm = perturbNormal(norm, FragPos, TexCoord);
    }

    vec3 albedo = baseColor;
    if (useTexture) {
        albedo *= texture(diffuseMap, TexCoord).rgb;
    }

    float specMask = specStrength;
    if (useSpecularMap) {
        specMask *= texture(specularMap, TexCoord).r;
    }
    float curShininess = max(shininess, 2.0);
    vec3 extraEmissive = vec3(0.0);

    // =========================================================================
    // PROCEDURAL 3D PROGRESSIVE BATTLE DAMAGE & ELEMENTAL SURFACE COATING!
    // =========================================================================
    float dmg = statusFX.x;     // 0..1 progressive combat wear as HP drops
    float frost = statusFX.y;   // 0..1 crystalline cryo-glaze
    float burn = statusFX.z;    // 0..1 smoldering hellfire magma cracks
    float shock = statusFX.w;   // 0..1 high-voltage arcing lightning filaments

    if (dmg > 0.01) {
        float slashWave = abs(sin((LocalPos.x * 16.0 + LocalPos.y * 11.0 - LocalPos.z * 14.0) + 1.6 * surfaceField(LocalPos, 5.5)));
        float slashMask = smoothstep(0.11, 0.015, slashWave) * smoothstep(0.10, 0.65, surfaceField(LocalPos + vec3(1.7), 3.8) * 0.5 + 0.5) * dmg;
        // Perturb normal along armor gouges & darken metallic/scuffed undertones
        norm = normalize(norm + vec3(slashMask * 0.45, -slashMask * 0.35, slashMask * 0.25));
        albedo = mix(albedo, vec3(0.10, 0.09, 0.11), slashMask * 0.72);
        specMask += slashMask * 0.85;

        // Glistening crimson battle-blood splatter patches at heavier damage (>25% lost HP)
        float bloodField = surfaceField(LocalPos * vec3(1.1, 0.9, 1.2) + vec3(3.1, 0.7, 2.4), 6.2) * 0.5 + 0.5;
        float bloodMask = smoothstep(0.84 - 0.24 * dmg, 0.92 - 0.18 * dmg, bloodField) * clamp((dmg - 0.15) * 1.3, 0.0, 1.0);
        albedo = mix(albedo, vec3(0.24, 0.012, 0.018), bloodMask * 0.88);
        specMask = mix(specMask, 2.15, bloodMask);
        curShininess = mix(curShininess, 96.0, bloodMask);
    }

    if (frost > 0.01) {
        float crys = surfaceField(LocalPos, 18.0);
        norm = normalize(norm + vec3(crys, -crys * 0.7, crys * 0.8) * (0.28 * frost));
        albedo = mix(albedo, vec3(0.62, 0.92, 1.0), frost * 0.55);
        specMask += frost * 1.25;
        curShininess = mix(curShininess, 110.0, frost);
        extraEmissive += vec3(0.08, 0.32, 0.48) * frost;
    }

    if (burn > 0.01) {
        float crack = abs(surfaceField(LocalPos + vec3(0.0, -shaderTime * 0.35, 0.0), 11.5));
        float magma = smoothstep(0.16, 0.02, crack) * burn;
        albedo = mix(albedo, vec3(0.05, 0.03, 0.02), burn * 0.38);
        extraEmissive += vec3(2.15, 0.62, 0.06) * magma;
    }

    if (shock > 0.01) {
        float arc = abs(sin(LocalPos.y * 24.0 + surfaceField(LocalPos + vec3(shaderTime * 4.5), 13.0) * 4.2));
        float bolt = smoothstep(0.10, 0.01, arc) * shock;
        extraEmissive += vec3(0.72, 1.75, 2.45) * bolt;
    }

    if (debugMode == 2) {
        FragColor = vec4(norm * 0.5 + 0.5, 1.0);
        return;
    }

    if (debugMode == 4) {
        float d = clamp(linearizeDepth(gl_FragCoord.z) / 45.0, 0.0, 1.0);
        FragColor = vec4(vec3(1.0 - d), 1.0);
        return;
    }

    vec3 lightDir = normalize(-dirLight.direction);
    float shadow = calcDirectionalShadow(FragPosLightSpace, norm, lightDir);

    if (debugMode == 5) {
        float lit = 1.0 - shadow * 0.82;
        vec3 shVis = mix(vec3(0.14, 0.18, 0.34), vec3(0.96, 0.95, 0.90), lit) * (0.55 + 0.45 * max(dot(norm, lightDir), 0.0));
        FragColor = vec4(shVis, 1.0);
        return;
    }

    vec3 viewDir = normalize(viewPos - FragPos);
    float ndv = max(dot(viewDir, norm), 0.0);
    // Schlick Fresnel Reflectance Function: F(v,n) = F0 + (1 - F0)*(1 - N.V)^5
    float schlick = pow(1.0 - ndv, 5.0);
    float fresnelSpec = 1.0 + 0.50 * schlick;

    // Hemisphere Sky-to-Chasm Ambient Shading + 3-Point Under-Chasm Bounce Illumination!
    float upFactor = clamp(norm.y * 0.5 + 0.5, 0.0, 1.0);
    float underBounce = clamp(-norm.y * 0.62 + 0.38, 0.0, 1.0) * clamp(1.35 - FragPos.y * 0.28, 0.18, 1.25);
    vec3 ambientTotal = mix(dirLight.ambient * 0.50, dirLight.ambient * 1.32, upFactor) * albedo
                      + underLightColor * underBounce * albedo;

    // 1. Directional Light (Blinn-Phong + Subsurface Skin Wrap + 9-Tap PCF Soft Shadows!)
    float ndl = dot(norm, lightDir);
    float diff = (wrapLighting > 0.001)
        ? max((ndl + wrapLighting) / (1.0 + wrapLighting), 0.0)
        : max(ndl, 0.0);
    vec3 sssTint = (wrapLighting > 0.001)
        ? vec3(0.14, 0.035, 0.02) * clamp(1.0 - abs(ndl), 0.0, 1.0) * wrapLighting
        : vec3(0.0);
    vec3 halfwayDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(norm, halfwayDir), 0.0), curShininess);

    float dirVis = 1.0 - shadow * 0.78;
    vec3 diffuseTotal = dirLight.diffuse * (diff * albedo + sssTint * albedo) * dirVis;
    vec3 specularTotal = dirLight.specular * spec * specMask * fresnelSpec * dirVis
                       + underLightColor * pow(1.0 - ndv, 3.0) * specMask * (0.34 * underBounce);

    // 2. Dynamic Point Lights (Braziers + Projectiles + L1 Arcane Bolts + Impact Flashes!)
    for (int i = 0; i < numPointLights; i++) {
        vec3 toLight = pointLights[i].position - FragPos;
        float dist = length(toLight);
        vec3 pDir = toLight / max(dist, 0.0001);
        float atten = pointLights[i].intensity /
                      (1.0 + pointLights[i].linear * dist + pointLights[i].quadratic * dist * dist);

        float pNdl = dot(norm, pDir);
        float pDiff = (wrapLighting > 0.001)
            ? max((pNdl + wrapLighting) / (1.0 + wrapLighting), 0.0)
            : max(pNdl, 0.0);
        vec3 pHalf = normalize(pDir + viewDir);
        float pSpec = pow(max(dot(norm, pHalf), 0.0), curShininess);

        diffuseTotal += pointLights[i].color * pDiff * albedo * atten;
        specularTotal += pointLights[i].color * pSpec * specMask * fresnelSpec * atten;
    }

    // 3. Image-Based Environment Cubemap Reflections (IBL) via reflect(-V, N) + Schlick Fresnel!
    vec3 iblRefl = vec3(0.0);
    if (enableIBL && envReflectivity > 0.001) {
        vec3 reflDir = reflect(-viewDir, norm);
        vec3 envSample = texture(envSkybox, reflDir).rgb;
        float fWeight = clamp((0.18 + 0.82 * schlick) * envReflectivity * clamp(specMask * 0.55, 0.0, 1.4), 0.0, 0.68);
        // Tint metallic reflections slightly by surface albedo (conductor Fresnel tint!)
        vec3 metalTint = mix(vec3(1.0), normalize(albedo + vec3(0.15)), 0.45);
        iblRefl = envSample * metalTint * fWeight;
    }

    if (debugMode == 3) {
        FragColor = vec4(vec3(specMask * 0.25) + specularTotal + iblRefl * 1.4, 1.0);
        return;
    }

    // 4. Martial-Arts Backlight / Fresnel Rim Glow
    float rimFactor = pow(1.0 - ndv, 3.0);
    vec3 rim = rimColor * rimFactor * (rimStrength + frost * 0.45);

    vec3 color = ambientTotal + diffuseTotal + specularTotal + iblRefl + rim + emissiveColor + extraEmissive;

    // 5. Atmospheric Chasm Fog
    float camDist = length(viewPos - FragPos);
    float fogFactor = clamp(exp(-pow(camDist * fogDensity, 1.5)), 0.0, 1.0);
    color = mix(fogColor, color, fogFactor);

    FragColor = vec4(color, alpha);
}
