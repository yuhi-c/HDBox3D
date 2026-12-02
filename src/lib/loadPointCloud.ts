export interface ExampleClicks {
  positions: number[][];
  labels: number[];
}

export interface PointCloudMetadata {
  id: string;
  pointCount: number;
  origin: number[];
  extent: number[];
  radiusScale: number;
  pointScale?: number;
}

export interface PointCloud {
  count: number;
  positions: Float32Array;
  colors: Uint8Array;
  radii: Uint8Array;
  // bitsets: GT, HDBox3D clicks 1-10, Easy3D clicks 1-10
  masks: Uint8Array[];
}

const MASK_PLANES = 21;

const cache = new Map<string, Promise<PointCloud>>();

function decode(buffer: ArrayBuffer, meta: PointCloudMetadata): PointCloud {
  const count = meta.pointCount;
  const quantized = new Uint16Array(buffer, 0, count * 3);
  const positions = new Float32Array(count * 3);
  for (let axis = 0; axis < 3; axis++) {
    const scale = meta.extent[axis] / 65535;
    for (let i = 0; i < count; i++) {
      positions[i * 3 + axis] =
        meta.origin[axis] + quantized[axis * count + i] * scale;
    }
  }

  let offset = count * 6;
  const colors = new Uint8Array(count * 3);
  for (let channel = 0; channel < 3; channel++) {
    const plane = new Uint8Array(buffer, offset, count);
    for (let i = 0; i < count; i++) colors[i * 3 + channel] = plane[i];
    offset += count;
  }

  const radii = new Uint8Array(buffer, offset, count);
  offset += count;

  const planeSize = Math.ceil(count / 8);
  const masks = Array.from({ length: MASK_PLANES }, (_, i) => {
    return new Uint8Array(buffer, offset + i * planeSize, planeSize);
  });

  return { count, positions, colors, radii, masks };
}

async function fetchPointCloud(
  url: string,
  meta: PointCloudMetadata,
): Promise<PointCloud> {
  const response = await fetch(url);
  if (!response.ok || !response.body) {
    throw new Error(`Could not load ${url}: ${response.status}`);
  }
  // stored gzipped to work on any static host
  const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
  return decode(await new Response(stream).arrayBuffer(), meta);
}

export function loadPointCloud(
  url: string,
  meta: PointCloudMetadata,
): Promise<PointCloud> {
  let cloud = cache.get(meta.id);
  if (!cloud) {
    cloud = fetchPointCloud(url, meta);
    cloud.catch(() => cache.delete(meta.id));
    cache.set(meta.id, cloud);
  }
  return cloud;
}
