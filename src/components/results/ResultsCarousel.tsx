import { useEffect, useRef, useState } from "react";
import {
  CLICKS,
  METHODS,
  RESULTS,
  totalGflops,
  type CostMethodId,
  type DatasetResults,
  type Gflops,
  type Method,
} from "@/data/results";
import { BarChart } from "./BarChart";
import { LineChart } from "./LineChart";

type Metric = "accuracy" | "cost";

interface CostStat {
  label: string;
  heading: string;
  description: string;
  value: (gflops: Gflops) => number;
  digits: number;
}

const COST_STATS: CostStat[] = [
  {
    label: "1",
    heading: "Click 1",
    description: "GFLOPs of the first click.",
    value: (g) => g.first,
    digits: 3,
  },
  {
    label: "2–10",
    heading: "Clicks 2–10 (avg.)",
    description: "Average GFLOPs per click over clicks 2 to 10.",
    value: (g) => g.rest,
    digits: 3,
  },
  {
    label: "Total",
    heading: "Total",
    description: "Total GFLOPs of all 10 clicks.",
    value: totalGflops,
    digits: 1,
  },
];

const COST_METHODS = METHODS.filter(
  (m): m is Method & { id: CostMethodId } => m.id !== "agile3d",
);

const reversed = <T,>(items: T[]) => [...items].reverse();

function niceScale(max: number): { domain: [number, number]; step: number } {
  const raw = max / 5;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step =
    [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ??
    10 * magnitude;
  return { domain: [0, Math.ceil(max / step) * step], step };
}

function Chart({
  metric,
  stat,
  dataset,
  width,
  animate,
}: {
  metric: Metric;
  stat: CostStat;
  dataset: DatasetResults;
  width: number;
  animate: boolean;
}) {
  if (metric === "accuracy") {
    return (
      <LineChart
        series={METHODS.map((method) => ({
          method,
          values: dataset.iou[method.id],
        }))}
        xs={CLICKS}
        yDomain={dataset.yDomain}
        yStep={dataset.yStep}
        yLabel="Mean IoU (%)"
        ariaLabel={`Mean IoU after each click on ${dataset.name}`}
        tooltipTitle={(click) => `IoU@${click}`}
        format={(value) => value.toFixed(1)}
        width={width}
      />
    );
  }
  const bars = reversed(COST_METHODS).map((method) => ({
    method,
    value: stat.value(dataset.gflops[method.id]),
  }));
  const { domain, step } = niceScale(Math.max(...bars.map((b) => b.value)));
  return (
    <BarChart
      bars={bars}
      yDomain={domain}
      yStep={step}
      yLabel="GFLOPs"
      ariaLabel={`${stat.description.replace(/\.$/, "")} on ${dataset.name}`}
      format={(value) => value.toFixed(stat.digits)}
      width={width}
      animate={animate}
    />
  );
}

function AccuracyTable({ dataset }: { dataset: DatasetResults }) {
  const best = CLICKS.map((_, i) =>
    Math.max(...METHODS.map((m) => dataset.iou[m.id][i])),
  );
  return (
    <table className="mx-auto tabular-nums">
      <thead>
        <tr className="border-b border-zinc-300">
          <th className="px-3 py-1 text-left font-medium">Method</th>
          {CLICKS.map((click) => (
            <th key={click} className="px-3 py-1 text-center font-medium">
              IoU@{click}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {reversed(METHODS).map((method) => (
          <tr key={method.id}>
            <td className="px-3 py-1 whitespace-nowrap">{method.name}</td>
            {dataset.iou[method.id].map((value, i) => (
              <td
                key={CLICKS[i]}
                className={`px-3 py-1 text-center ${
                  value === best[i] ? "font-bold" : ""
                }`}
              >
                {value.toFixed(1)}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function CostTable({ dataset }: { dataset: DatasetResults }) {
  const columns = COST_STATS.map((stat) => ({
    label: stat.heading,
    value: (id: CostMethodId) => stat.value(dataset.gflops[id]),
    digits: stat.digits,
  }));
  const best = columns.map((column) =>
    Math.min(...COST_METHODS.map((m) => column.value(m.id))),
  );
  return (
    <table className="mx-auto tabular-nums">
      <thead>
        <tr className="border-b border-zinc-300">
          <th className="px-3 py-1 text-left font-medium">Method</th>
          {columns.map((column) => (
            <th
              key={column.label}
              className="px-3 py-1 text-center font-medium"
            >
              {column.label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {reversed(COST_METHODS).map((method) => (
          <tr key={method.id}>
            <td className="px-3 py-1 whitespace-nowrap">{method.name}</td>
            {columns.map((column, i) => {
              const value = column.value(method.id);
              return (
                <td
                  key={column.label}
                  className={`px-3 py-1 text-center ${
                    value === best[i] ? "font-bold" : ""
                  }`}
                >
                  {value.toFixed(column.digits)}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function ResultsCarousel({ metric }: { metric: Metric }) {
  const [index, setIndex] = useState(0);
  const [statIndex, setStatIndex] = useState(0);
  const stat = COST_STATS[statIndex];
  const [chartWidth, setChartWidth] = useState(800);
  const [animate, setAnimate] = useState(false);
  const viewportRef = useRef<HTMLDivElement>(null);
  const dataset = RESULTS[index];

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setAnimate(false);
      setChartWidth(entry.contentRect.width);
    });
    observer.observe(viewportRef.current!);
    return () => observer.disconnect();
  }, []);

  return (
    <div className="not-prose">
      <div
        className="flex flex-wrap justify-center gap-1.5"
        role="group"
        aria-label="Dataset"
      >
        {RESULTS.map((results, i) => (
          <button
            key={results.name}
            type="button"
            aria-pressed={i === index}
            onClick={() => setIndex(i)}
            className={`rounded-full px-4 py-1.5 text-base transition ${
              i === index
                ? "bg-zinc-800 text-white"
                : "bg-zinc-100 text-zinc-700 hover:bg-zinc-200"
            }`}
          >
            {results.name}
            {results.note && (
              <span className="ml-1.5 text-sm opacity-70">
                ({results.note})
              </span>
            )}
          </button>
        ))}
      </div>
      <div ref={viewportRef} className="mt-2 overflow-hidden">
        <div
          className="flex transition-transform duration-400 ease-out motion-reduce:transition-none"
          style={{ transform: `translateX(-${index * 100}%)` }}
        >
          {RESULTS.map((results, i) => (
            <div
              key={results.name}
              className="w-full shrink-0"
              inert={i !== index}
            >
              <Chart
                metric={metric}
                stat={stat}
                dataset={results}
                width={chartWidth}
                animate={animate}
              />
            </div>
          ))}
        </div>
      </div>

      {metric === "cost" && (
        <div
          className="mt-2 flex justify-center gap-1.5"
          role="group"
          aria-label="Clicks"
        >
          {COST_STATS.map((s, i) => (
            <button
              key={s.label}
              type="button"
              aria-pressed={i === statIndex}
              onClick={() => {
                setAnimate(true);
                setStatIndex(i);
              }}
              className={`rounded-full border px-3.5 py-1 text-sm transition ${
                i === statIndex
                  ? "border-zinc-800 bg-zinc-800 text-white"
                  : "border-zinc-300 text-zinc-700 hover:bg-zinc-100"
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>
      )}

      {metric === "accuracy" && (
        <div className="mt-2 flex flex-wrap justify-center gap-x-5 gap-y-1 text-sm text-zinc-700">
          {METHODS.map((method) => (
            <span key={method.id} className="flex items-center gap-2">
              <span
                className="size-2.5 rounded-full"
                style={{ background: method.color }}
              />
              {method.name}
            </span>
          ))}
        </div>
      )}

      <details className="mt-4 text-sm">
        <summary className="cursor-pointer text-center text-zinc-600">
          Show the values for {dataset.name}
        </summary>
        <div className="mt-2 overflow-x-auto">
          {metric === "accuracy" ? (
            <AccuracyTable dataset={dataset} />
          ) : (
            <CostTable dataset={dataset} />
          )}
        </div>
      </details>
    </div>
  );
}
