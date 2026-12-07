#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;

out vec3 FragPos;
out vec3 LocalPos;
out vec3 Normal;
out vec2 TexCoord;
out vec4 FragPosLightSpace;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform mat4 lightSpaceMatrix;
uniform vec2 uvScale;
uniform vec4 clipPlane;

void main()
{
    vec4 worldPos = model * vec4(aPos, 1.0);
    FragPos = vec3(worldPos);
    LocalPos = aPos;
    Normal = mat3(transpose(inverse(model))) * aNormal;
    TexCoord = aTexCoord * uvScale;
    FragPosLightSpace = lightSpaceMatrix * worldPos;
    gl_ClipDistance[0] = dot(worldPos, clipPlane);
    gl_Position = projection * view * worldPos;
}
