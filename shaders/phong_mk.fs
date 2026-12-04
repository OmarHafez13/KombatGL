#version 330 core
in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;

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
uniform bool useTexture;
uniform bool useSpecularMap;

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

// CS352 Pipeline Debug Modes:
// 0 = Full Lit Blinn-Phong + Specular + Rim + Fog
// 1 = Unlit Flat Color (Wireframe / Hitboxes)
// 2 = World-Space Surface Normals
// 3 = Specular Map & Specular Highlights Only
// 4 = Linearized Depth Buffer
uniform int debugMode;

float linearizeDepth(float depth)
{
    float near = 0.1;
    float far = 90.0;
    float z = depth * 2.0 - 1.0;
    return (2.0 * near * far) / (far + near - z * (far - near));
}

void main()
{
    if (debugMode == 1) {
        FragColor = vec4(baseColor + emissiveColor, alpha);
        return;
    }

    vec3 norm = normalize(Normal);
    if (debugMode == 2) {
        FragColor = vec4(norm * 0.5 + 0.5, 1.0);
        return;
    }

    if (debugMode == 4) {
        float d = clamp(linearizeDepth(gl_FragCoord.z) / 45.0, 0.0, 1.0);
        FragColor = vec4(vec3(1.0 - d), 1.0);
        return;
    }

    vec3 albedo = baseColor;
    if (useTexture) {
        albedo *= texture(diffuseMap, TexCoord).rgb;
    }

    float specMask = specStrength;
    if (useSpecularMap) {
        specMask *= texture(specularMap, TexCoord).r;
    }

    vec3 viewDir = normalize(viewPos - FragPos);

    // 1. Directional Moonlight (Blinn-Phong + Optional Subsurface Skin Wrap)
    vec3 lightDir = normalize(-dirLight.direction);
    float ndl = dot(norm, lightDir);
    float diff = (wrapLighting > 0.001)
        ? max((ndl + wrapLighting) / (1.0 + wrapLighting), 0.0)
        : max(ndl, 0.0);
    vec3 sssTint = (wrapLighting > 0.001)
        ? vec3(0.14, 0.035, 0.02) * clamp(1.0 - abs(ndl), 0.0, 1.0) * wrapLighting
        : vec3(0.0);
    vec3 halfwayDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(norm, halfwayDir), 0.0), max(shininess, 2.0));

    vec3 ambientTotal = dirLight.ambient * albedo;
    vec3 diffuseTotal = dirLight.diffuse * (diff * albedo + sssTint * albedo);
    vec3 specularTotal = dirLight.specular * spec * specMask;

    // 2. Dynamic Point Lights (Flickering Fire Braziers + Flying Projectiles)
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
        float pSpec = pow(max(dot(norm, pHalf), 0.0), max(shininess, 2.0));

        diffuseTotal += pointLights[i].color * pDiff * albedo * atten;
        specularTotal += pointLights[i].color * pSpec * specMask * atten;
    }

    if (debugMode == 3) {
        FragColor = vec4(vec3(specMask * 0.35) + specularTotal, 1.0);
        return;
    }

    // 3. Martial-Arts Backlight / Fresnel Rim Glow
    float rimFactor = pow(1.0 - max(dot(viewDir, norm), 0.0), 3.0);
    vec3 rim = rimColor * rimFactor * rimStrength;

    vec3 color = ambientTotal + diffuseTotal + specularTotal + rim + emissiveColor;

    // 4. Atmospheric Chasm Fog
    float camDist = length(viewPos - FragPos);
    float fogFactor = clamp(exp(-pow(camDist * fogDensity, 1.5)), 0.0, 1.0);
    color = mix(fogColor, color, fogFactor);

    FragColor = vec4(color, alpha);
}
