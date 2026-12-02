import {
  BufferAttribute,
  BufferGeometry,
  DepthTexture,
  Mesh,
  NearestFilter,
  OrthographicCamera,
  PerspectiveCamera,
  PlaneGeometry,
  Points,
  Scene,
  ShaderMaterial,
  UnsignedIntType,
  Vector2,
  Vector3,
  WebGLRenderer,
  WebGLRenderTarget,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { ExampleClicks, PointCloud } from "./loadPointCloud";
import {
  fullscreenVertexShader,
  markerFragmentShader,
  markerVertexShader,
  pointFragmentShader,
  pointVertexShader,
  shadingFragmentShader,
} from "./shaders";

// must match the FOV used to generate examples.json
const FOV_DEGREES = 38;
const BACKGROUND: [number, number, number] = [24 / 255, 24 / 255, 27 / 255];
const NUM_CLICKS = 10;
const SHADING_RADIUS_PIXELS = 3;

interface CloudView {
  points: Points<BufferGeometry, ShaderMaterial>;
  masks: BufferAttribute;
  markers: { hdbox3d: Points; easy3d: Points };
  source: PointCloud;
}

function createMarkers(clicks: ExampleClicks, material: ShaderMaterial) {
  const geometry = new BufferGeometry();
  geometry.setAttribute(
    "position",
    new BufferAttribute(new Float32Array(clicks.positions.flat()), 3),
  );
  geometry.setAttribute(
    "aIndex",
    new BufferAttribute(Float32Array.from(clicks.labels.keys()), 1),
  );
  geometry.setAttribute(
    "aLabel",
    new BufferAttribute(Float32Array.from(clicks.labels), 1),
  );
  const markers = new Points(geometry, material);
  markers.frustumCulled = false;
  return markers;
}

export class ComparisonRenderer {
  private readonly renderer: WebGLRenderer;
  private readonly camera = new PerspectiveCamera(FOV_DEGREES, 1.6, 0.1, 100);
  private readonly controls: OrbitControls;
  private readonly target: WebGLRenderTarget;
  private readonly pointMaterial: ShaderMaterial;
  private readonly shadingMaterial: ShaderMaterial;
  private readonly markerMaterial: ShaderMaterial;
  private readonly scene = new Scene();
  private readonly markerScene = new Scene();
  private readonly shadingScene = new Scene();
  private readonly shadingCamera = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly maxPointSize: number;

  private cloud: CloudView | null = null;
  private home = new Vector3();
  private radiusScale = 1;
  private pointScale = 1;
  private width = 1;
  private height = 1;
  private splitX = 0.5;
  private splitY = 0.72;
  private frame: number | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new WebGLRenderer({
      canvas,
      antialias: false,
      alpha: false,
    });
    this.renderer.autoClear = false;
    this.renderer.setPixelRatio(1); // sizes below are physical pixels
    this.maxPointSize = this.renderer
      .getContext()
      .getParameter(this.renderer.getContext().ALIASED_POINT_SIZE_RANGE)[1];

    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.screenSpacePanning = true;
    this.controls.addEventListener("change", this.requestRender);

    this.target = new WebGLRenderTarget(1, 1, {
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      depthTexture: new DepthTexture(1, 1, UnsignedIntType),
    });

    this.pointMaterial = new ShaderMaterial({
      vertexShader: pointVertexShader,
      fragmentShader: pointFragmentShader,
      uniforms: {
        uRadiusScale: { value: 1 },
        uFocalPixels: { value: 1 },
        uMaxPointSize: { value: 1 },
        uChannel: { value: new Vector3(1, 0, 0) },
      },
    });

    this.shadingMaterial = new ShaderMaterial({
      vertexShader: fullscreenVertexShader,
      fragmentShader: shadingFragmentShader,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uColor: { value: this.target.texture },
        uDepth: { value: this.target.depthTexture },
        uStep: { value: new Vector2() },
        uNear: { value: 0.1 },
        uFar: { value: 100 },
        uBackground: { value: new Vector3(...BACKGROUND) },
      },
    });
    const quad = new Mesh(new PlaneGeometry(2, 2), this.shadingMaterial);
    quad.frustumCulled = false;
    this.shadingScene.add(quad);

    this.markerMaterial = new ShaderMaterial({
      vertexShader: markerVertexShader,
      fragmentShader: markerFragmentShader,
      uniforms: {
        uLatest: { value: 0 },
        uPixelScale: { value: 1 },
        uRadiusScale: { value: 1 },
      },
    });
  }

  setCloud(
    source: PointCloud,
    cameraPosition: number[],
    radiusScale: number,
    clicks: { hdbox3d: ExampleClicks; easy3d: ExampleClicks },
  ) {
    this.disposeCloud();

    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new BufferAttribute(source.positions, 3));
    geometry.setAttribute(
      "aColor",
      new BufferAttribute(source.colors, 3, true),
    );
    geometry.setAttribute(
      "aRadius",
      new BufferAttribute(source.radii, 1, true),
    );
    const masks = new BufferAttribute(
      new Uint8Array(source.count * 3),
      3,
      true,
    );
    geometry.setAttribute("aMasks", masks);

    const points = new Points(geometry, this.pointMaterial);
    points.frustumCulled = false;
    this.scene.add(points);
    this.radiusScale = radiusScale;
    this.applyPointSize();

    this.cloud = {
      points,
      masks,
      source,
      markers: {
        hdbox3d: createMarkers(clicks.hdbox3d, this.markerMaterial),
        easy3d: createMarkers(clicks.easy3d, this.markerMaterial),
      },
    };

    // scene is centered on the object
    const distance = Math.hypot(...cameraPosition);
    this.home.fromArray(cameraPosition);
    this.camera.near = distance * 0.02;
    this.camera.far = distance * 12;
    this.controls.minDistance = distance * 0.2;
    this.controls.maxDistance = distance * 4;
    this.resetView();
  }

  setClick(click: number) {
    if (!this.cloud) return;
    const { source, masks, markers } = this.cloud;
    const values = masks.array as Uint8Array;
    const planes = [
      source.masks[click],
      source.masks[NUM_CLICKS + click],
      source.masks[0],
    ];
    planes.forEach((plane, channel) => {
      for (let i = 0; i < source.count; i++) {
        const bit = (plane[i >> 3] >> (i & 7)) & 1;
        values[i * 3 + channel] = bit * 255;
      }
    });
    masks.needsUpdate = true;

    markers.hdbox3d.geometry.setDrawRange(0, click);
    markers.easy3d.geometry.setDrawRange(0, click);
    this.markerMaterial.uniforms.uLatest.value = click - 1;
    this.requestRender();
  }

  setPointScale(scale: number) {
    this.pointScale = scale;
    this.applyPointSize();
    this.requestRender();
  }

  setSplit(x: number, y: number) {
    this.splitX = x;
    this.splitY = y;
    this.requestRender();
  }

  setSize(cssWidth: number, cssHeight: number) {
    // oversample low-DPI screens to reduce splat aliasing
    const scale = Math.min(2, Math.max(window.devicePixelRatio, 1.5));
    this.width = Math.max(1, Math.round(cssWidth * scale));
    this.height = Math.max(1, Math.round(cssHeight * scale));
    this.renderer.setSize(this.width, this.height, false);
    this.target.setSize(this.width, this.height);

    this.camera.aspect = this.width / this.height;
    this.camera.updateProjectionMatrix();
    const focal = this.height / 2 / Math.tan((FOV_DEGREES * Math.PI) / 360);
    this.pointMaterial.uniforms.uFocalPixels.value = focal;
    this.applyPointSize();
    this.shadingMaterial.uniforms.uStep.value.set(
      SHADING_RADIUS_PIXELS * (scale / this.width),
      SHADING_RADIUS_PIXELS * (scale / this.height),
    );
    this.markerMaterial.uniforms.uPixelScale.value = scale;
    this.requestRender();
  }

  resetView() {
    this.controls.reset();
    this.controls.target.set(0, 0, 0);
    this.camera.position.copy(this.home);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.requestRender();
  }

  dispose() {
    if (this.frame !== null) cancelAnimationFrame(this.frame);
    this.disposeCloud();
    this.controls.dispose();
    this.target.depthTexture?.dispose();
    this.target.dispose();
    this.pointMaterial.dispose();
    this.shadingMaterial.dispose();
    this.markerMaterial.dispose();
    this.renderer.dispose();
  }

  private applyPointSize() {
    const radius = this.radiusScale * this.pointScale;
    this.pointMaterial.uniforms.uRadiusScale.value = radius;
    this.markerMaterial.uniforms.uRadiusScale.value = radius;
    this.pointMaterial.uniforms.uMaxPointSize.value = Math.min(
      this.maxPointSize,
      0.06 * this.height * Math.max(1, this.pointScale),
    );
  }

  private disposeCloud() {
    if (!this.cloud) return;
    this.scene.remove(this.cloud.points);
    this.cloud.points.geometry.dispose();
    this.cloud.markers.hdbox3d.geometry.dispose();
    this.cloud.markers.easy3d.geometry.dispose();
    this.cloud = null;
  }

  private readonly requestRender = () => {
    if (this.frame === null) this.frame = requestAnimationFrame(this.tick);
  };

  private readonly tick = () => {
    this.frame = null;
    this.controls.update(); // repeats until damping settles
    this.draw();
  };

  private draw() {
    if (!this.cloud) return;
    const { width, height } = this;
    const x = Math.round(this.splitX * width);
    const top = Math.round(this.splitY * height);
    const { hdbox3d, easy3d } = this.cloud.markers;

    this.drawView([0, height - top, x, top], [1, 0, 0], hdbox3d);
    this.drawView([x, height - top, width - x, top], [0, 1, 0], easy3d);
    this.drawView([0, 0, width, height - top], [0, 0, 1], null);
  }

  private drawView(
    [x, y, width, height]: [number, number, number, number],
    channel: [number, number, number],
    markers: Points | null,
  ) {
    if (width <= 0 || height <= 0) return;
    const { renderer, target, camera } = this;

    target.scissor.set(x, y, width, height);
    target.scissorTest = true;
    this.pointMaterial.uniforms.uChannel.value.set(...channel);
    renderer.setRenderTarget(target);
    renderer.clear();
    renderer.render(this.scene, camera);
    // share depth so the scene can occlude markers
    if (markers) {
      this.markerScene.add(markers);
      renderer.render(this.markerScene, camera);
      this.markerScene.remove(markers);
    }

    renderer.setRenderTarget(null);
    renderer.setViewport(0, 0, this.width, this.height);
    renderer.setScissor(x, y, width, height);
    renderer.setScissorTest(true);
    this.shadingMaterial.uniforms.uNear.value = camera.near;
    this.shadingMaterial.uniforms.uFar.value = camera.far;
    renderer.render(this.shadingScene, this.shadingCamera);
  }
}
