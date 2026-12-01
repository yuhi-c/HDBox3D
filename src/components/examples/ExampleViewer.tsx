import { useEffect, useState } from "react";
import examples from "@/data/examples.json";
import { ImageComparison } from "./ImageComparison";

interface Example {
  id: string;
  title: string;
  dataset: string;
  vsa: boolean;
  iou: { hdbox3d: number[]; easy3d: number[] };
}

const NUM_CLICKS = 10;
const CLICK_IDS = Array.from({ length: NUM_CLICKS }, (_, i) => i + 1);
const ASPECT_RATIO = 1.6;

const exampleUrl = (exampleId: string, file: string) =>
  `${import.meta.env.BASE_URL.replace(/\/$/, "")}/examples/${exampleId}/${file}`;

const viewUrls = (exampleId: string, click: number) => {
  const suffix = String(click).padStart(2, "0");
  return {
    hdbox3d: exampleUrl(exampleId, `hdbox3d_${suffix}.webp`),
    easy3d: exampleUrl(exampleId, `easy3d_${suffix}.webp`),
    groundTruth: exampleUrl(exampleId, "gt.webp"),
  };
};

const hdbox3dName = (example: Example) =>
  example.vsa ? "HDBox3D + VSA" : "HDBox3D";

function formatIoU(value: number) {
  return value.toFixed(3);
}

export function ExampleViewer() {
  const [exampleIndex, setExampleIndex] = useState(0);
  const [click, setClick] = useState(3);
  const example: Example = examples[exampleIndex];

  useEffect(() => {
    for (const c of CLICK_IDS) {
      for (const url of Object.values(viewUrls(example.id, c))) {
        new Image().src = url;
      }
    }
  }, [example.id]);

  return (
    <div className="not-prose flex flex-col gap-4">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {examples.map((item, i) => (
          <button
            key={item.id}
            type="button"
            aria-pressed={i === exampleIndex}
            onClick={() => setExampleIndex(i)}
            className={`overflow-hidden rounded-lg text-left transition ${
              i === exampleIndex
                ? "ring-2 ring-blue-600 ring-offset-2"
                : "opacity-80 hover:opacity-100"
            }`}
          >
            <img
              src={exampleUrl(item.id, "thumbnail.webp")}
              alt={`${item.title} from ${item.dataset}`}
              loading="lazy"
              className="block aspect-[1.6] w-full bg-zinc-900 object-cover"
            />
            <div className="bg-zinc-100 px-2 py-1 text-center text-sm">
              <span className="font-medium">{item.dataset}</span>
            </div>
          </button>
        ))}
      </div>

      <ImageComparison
        images={viewUrls(example.id, click)}
        hdbox3dLabel={`${hdbox3dName(example)} (ours)`}
        alt={`${example.title} from ${example.dataset}: the masks of ${hdbox3dName(example)} and Easy3D after ${click} ${click === 1 ? "click" : "clicks"}, and the ground truth.`}
        aspectRatio={ASPECT_RATIO}
      />

      <div className="flex flex-col items-center gap-2">
        <div className="text-center text-sm text-zinc-600">
          Drag the handle to move the bars between HDBox3D, Easy3D and the
          ground truth
        </div>
        <div
          className="flex flex-wrap justify-center gap-1.5"
          role="group"
          aria-label="Number of clicks"
        >
          {CLICK_IDS.map((c) => (
            <button
              key={c}
              type="button"
              aria-pressed={c === click}
              onClick={() => setClick(c)}
              className={`size-10 rounded-full text-base tabular-nums transition ${
                c === click
                  ? "bg-zinc-800 text-white"
                  : "bg-zinc-100 text-zinc-700 hover:bg-zinc-200"
              }`}
            >
              {c}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap justify-center gap-x-6 gap-y-1 text-sm tabular-nums">
          <span>
            {hdbox3dName(example)} IoU{" "}
            <b>{formatIoU(example.iou.hdbox3d[click - 1])}</b>
          </span>
          <span>
            Easy3D IoU <b>{formatIoU(example.iou.easy3d[click - 1])}</b>
          </span>
        </div>
        <div className="flex flex-wrap justify-center gap-x-5 gap-y-1 text-sm text-zinc-600">
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-full bg-[#ff2020]" /> Predicted /
            true mask
          </span>
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-full bg-[#22c55e]" /> Positive click
          </span>
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-full bg-[#3884ff]" /> Negative click
          </span>
        </div>
      </div>
    </div>
  );
}
