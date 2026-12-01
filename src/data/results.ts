export const CLICKS = [1, 2, 3, 5, 7, 10];

export type MethodId = "hdbox3d" | "fastbox3d" | "easy3d" | "agile3d";

export interface Method {
  id: MethodId;
  name: string;
  color: string;
}

export type CostMethodId = Exclude<MethodId, "agile3d">;
export interface Gflops {
  first: number;
  rest: number;
}

export interface DatasetResults {
  name: string;
  note?: string;
  yDomain: [number, number];
  yStep: number;
  iou: Record<MethodId, number[]>;
  gflops: Record<CostMethodId, Gflops>;
}

export const totalGflops = ({ first, rest }: Gflops) => first + 9 * rest;

export const METHODS: Method[] = [
  { id: "hdbox3d", name: "HDBox3D (ours)", color: "#2a78d6" },
  { id: "fastbox3d", name: "FastBox3D (ours)", color: "#eb6834" },
  { id: "easy3d", name: "Easy3D", color: "#1baf7a" },
  { id: "agile3d", name: "AGILE3D", color: "#eda100" },
];

export const RESULTS: DatasetResults[] = [
  {
    name: "ScanNet",
    yDomain: [60, 90],
    yStep: 5,
    iou: {
      hdbox3d: [71.0, 78.2, 81.8, 84.9, 86.3, 87.4],
      fastbox3d: [69.8, 75.9, 78.7, 80.8, 81.7, 82.5],
      easy3d: [69.4, 75.8, 78.4, 80.5, 81.5, 82.2],
      agile3d: [63.0, 71.1, 75.7, 80.1, 82.1, 83.7],
    },
    gflops: {
      hdbox3d: { first: 33.527, rest: 5.899 },
      fastbox3d: { first: 20.905, rest: 1.8 },
      easy3d: { first: 20.905, rest: 20.744 },
    },
  },
  {
    name: "S3DIS",
    yDomain: [55, 95],
    yStep: 10,
    iou: {
      hdbox3d: [69.6, 79.6, 85.2, 89.7, 91.6, 93.0],
      fastbox3d: [69.2, 78.9, 83.4, 86.6, 87.8, 88.6],
      easy3d: [68.9, 79.0, 83.1, 86.4, 87.5, 88.3],
      agile3d: [59.2, 71.7, 78.3, 84.0, 86.7, 88.6],
    },
    gflops: {
      hdbox3d: { first: 31.381, rest: 7.631 },
      fastbox3d: { first: 15.94, rest: 1.927 },
      easy3d: { first: 15.94, rest: 15.819 },
    },
  },
  {
    name: "KITTI-360",
    note: "with VSA",
    yDomain: [40, 90],
    yStep: 10,
    iou: {
      hdbox3d: [53.7, 63.5, 70.4, 78.4, 82.2, 85.0],
      fastbox3d: [54.0, 65.6, 71.7, 77.6, 80.2, 82.3],
      easy3d: [48.4, 63.2, 69.8, 76.2, 79.3, 81.5],
      agile3d: [44.1, 56.0, 61.3, 66.1, 69.2, 73.7],
    },
    gflops: {
      hdbox3d: { first: 8.413, rest: 3.325 },
      fastbox3d: { first: 3.528, rest: 0.841 },
      easy3d: { first: 3.528, rest: 3.51 },
    },
  },
  {
    name: "ScanNet++",
    yDomain: [45, 85],
    yStep: 10,
    iou: {
      hdbox3d: [59.3, 67.3, 72.3, 77.2, 79.6, 81.5],
      fastbox3d: [57.6, 64.4, 67.8, 71.1, 73.0, 74.7],
      easy3d: [57.6, 63.6, 67.0, 70.4, 72.3, 73.8],
      agile3d: [49.8, 58.4, 63.8, 70.0, 73.2, 75.8],
    },
    gflops: {
      hdbox3d: { first: 72.357, rest: 5.072 },
      fastbox3d: { first: 56.166, rest: 1.353 },
      easy3d: { first: 56.166, rest: 55.714 },
    },
  },
];
