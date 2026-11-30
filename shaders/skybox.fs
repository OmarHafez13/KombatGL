#version 330 core
in vec3 TexCoords;
out vec4 FragColor;

uniform samplerCube skybox;
uniform vec3 skyTint;

void main()
{
    vec3 col = texture(skybox, TexCoords).rgb * skyTint;
    FragColor = vec4(col, 1.0);
}
