export const pointVertexShader = `
  attribute vec3 aColor;
  attribute vec3 aMasks;
  attribute float aRadius;

  uniform float uRadiusScale;
  uniform float uFocalPixels;
  uniform float uMaxPointSize;
  uniform vec3 uChannel;

  varying vec3 vColor;

  const vec3 MASK_COLOR = vec3(1.0, 0.125, 0.125);

  void main() {
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * viewPosition;
    float diameter = 2.0 * aRadius * uRadiusScale * uFocalPixels / -viewPosition.z;
    gl_PointSize = clamp(diameter, 2.0, uMaxPointSize);

    // mute scene colors so the mask stands out
    float grey = dot(aColor, vec3(1.0 / 3.0));
    vec3 muted = (0.45 * aColor + 0.55 * grey) * 0.85 + 0.086;
    vColor = dot(aMasks, uChannel) > 0.5
      ? 0.86 * MASK_COLOR + 0.14 * grey
      : muted;
  }
`;

export const pointFragmentShader = `
  varying vec3 vColor;

  void main() {
    vec2 offset = gl_PointCoord - 0.5;
    if (dot(offset, offset) > 0.25) discard;
    gl_FragColor = vec4(vColor, 1.0);
  }
`;

export const fullscreenVertexShader = `
  varying vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// eye-dome lighting
export const shadingFragmentShader = `
  uniform sampler2D uColor;
  uniform sampler2D uDepth;
  uniform vec2 uStep;
  uniform float uNear;
  uniform float uFar;
  uniform vec3 uBackground;

  varying vec2 vUv;

  const float STRENGTH = 16.0;
  const float DARKEST = 0.3;

  float logDepth(vec2 uv) {
    float depth = texture2D(uDepth, uv).r;
    if (depth >= 1.0) depth = 0.999999;
    float linear = uNear * uFar / (uFar - depth * (uFar - uNear));
    return log(linear);
  }

  void main() {
    if (texture2D(uDepth, vUv).r >= 1.0) {
      gl_FragColor = vec4(uBackground, 1.0);
      return;
    }
    float center = logDepth(vUv);
    float response = 0.0;
    for (int x = -1; x <= 1; x++) {
      for (int y = -1; y <= 1; y++) {
        if (x == 0 && y == 0) continue;
        vec2 neighbour = vUv + vec2(float(x), float(y)) * uStep;
        response += max(0.0, center - logDepth(neighbour));
      }
    }
    float shade = max(DARKEST, exp(-STRENGTH * response / 8.0));
    gl_FragColor = vec4(texture2D(uColor, vUv).rgb * shade, 1.0);
  }
`;

export const markerVertexShader = `
  attribute float aIndex;
  attribute float aLabel;

  uniform float uLatest;
  uniform float uPixelScale;
  uniform float uRadiusScale;

  varying float vLabel;

  void main() {
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    // pull toward camera so surface splats do not cover it
    float distance = length(viewPosition.xyz);
    viewPosition.xyz *= max(0.0, 1.0 - uRadiusScale / distance);
    gl_Position = projectionMatrix * viewPosition;
    vLabel = aLabel;
    float size = (aIndex == uLatest ? 18.0 : 13.0) * uPixelScale;
    gl_PointSize = aLabel > 1.5 ? 0.0 : size;
  }
`;

export const markerFragmentShader = `
  varying float vLabel;

  const vec3 POSITIVE = vec3(0.133, 0.773, 0.369);
  const vec3 NEGATIVE = vec3(0.22, 0.518, 1.0);

  void main() {
    vec2 offset = gl_PointCoord - 0.5;
    if (dot(offset, offset) > 0.25) discard;
    gl_FragColor = vec4(vLabel > 0.5 ? POSITIVE : NEGATIVE, 1.0);
  }
`;
