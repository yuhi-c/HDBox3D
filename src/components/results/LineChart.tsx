import { useState } from "react";
import type { Method } from "@/data/results";

const MARGIN = { top: 16, right: 96, bottom: 48, left: 56 };
const END_LABEL_SPACING = 18;

export interface Series {
  method: Method;
  values: number[];
}

interface Props {
  series: Series[];
  // Number of clicks of each point.
  xs: number[];
  yDomain: [number, number];
  yStep: number;
  yLabel: string;
  ariaLabel: string;
  tooltipTitle: (click: number) => string;
  format: (value: number) => string;
  width: number;
}

function placeEndLabels(positions: number[]) {
  const order = positions
    .map((_, i) => i)
    .sort((a, b) => positions[a] - positions[b]);
  const placed = [...positions];
  for (let i = 1; i < order.length; i++) {
    const min = placed[order[i - 1]] + END_LABEL_SPACING;
    placed[order[i]] = Math.max(placed[order[i]], min);
  }
  return placed;
}

export function LineChart({
  series,
  xs,
  yDomain,
  yStep,
  yLabel,
  ariaLabel,
  tooltipTitle,
  format,
  width,
}: Props) {
  const [hovered, setHovered] = useState<number | null>(null);
  const WIDTH = width;
  const HEIGHT = Math.round(Math.min(400, Math.max(280, width * 0.56)));
  const PLOT_WIDTH = WIDTH - MARGIN.left - MARGIN.right;
  const PLOT_HEIGHT = HEIGHT - MARGIN.top - MARGIN.bottom;
  const xScale = (click: number) =>
    MARGIN.left + ((click - xs[0]) / (xs[xs.length - 1] - xs[0])) * PLOT_WIDTH;
  const [low, high] = yDomain;
  const yScale = (value: number) =>
    MARGIN.top + (1 - (value - low) / (high - low)) * PLOT_HEIGHT;

  const ticks: number[] = [];
  for (let tick = low; tick <= high + 1e-9; tick += yStep) ticks.push(tick);

  const endLabels = placeEndLabels(
    series.map((s) => yScale(s.values[xs.length - 1])),
  );

  const hoverAt = (event: React.PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - box.left) / box.width) * WIDTH;
    let nearest = 0;
    xs.forEach((click, i) => {
      if (Math.abs(xScale(click) - x) < Math.abs(xScale(xs[nearest]) - x))
        nearest = i;
    });
    setHovered(nearest);
  };

  const tooltipRows = series
    .map((s) => ({
      ...s.method,
      value: hovered === null ? 0 : s.values[hovered],
    }))
    .sort((a, b) => b.value - a.value);

  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="block h-auto w-full touch-pan-y select-none"
        role="img"
        aria-label={ariaLabel}
        onPointerMove={hoverAt}
        onPointerDown={hoverAt}
        onPointerLeave={() => setHovered(null)}
      >
        {ticks.map((tick) => (
          <g key={tick}>
            <line
              x1={MARGIN.left}
              x2={WIDTH - MARGIN.right}
              y1={yScale(tick)}
              y2={yScale(tick)}
              stroke="#e4e4e7"
            />
            <text
              x={MARGIN.left - 10}
              y={yScale(tick)}
              dy="0.32em"
              textAnchor="end"
              fontSize="13"
              fill="#52525b"
            >
              {Number(tick.toFixed(6))}
            </text>
          </g>
        ))}
        {xs.map((click) => (
          <text
            key={click}
            x={xScale(click)}
            y={HEIGHT - MARGIN.bottom + 22}
            textAnchor="middle"
            fontSize="13"
            fill="#52525b"
          >
            {click}
          </text>
        ))}
        <text
          x={MARGIN.left + PLOT_WIDTH / 2}
          y={HEIGHT - 4}
          textAnchor="middle"
          fontSize="13"
          fill="#52525b"
        >
          Number of clicks
        </text>
        <text
          transform={`translate(14 ${MARGIN.top + PLOT_HEIGHT / 2}) rotate(-90)`}
          textAnchor="middle"
          fontSize="13"
          fill="#52525b"
        >
          {yLabel}
        </text>

        {hovered !== null && (
          <line
            x1={xScale(xs[hovered])}
            x2={xScale(xs[hovered])}
            y1={MARGIN.top}
            y2={HEIGHT - MARGIN.bottom}
            stroke="#a1a1aa"
          />
        )}

        {[...series].reverse().map(({ method, values }) => (
          <g key={method.id}>
            <polyline
              points={xs
                .map((c, i) => `${xScale(c)},${yScale(values[i])}`)
                .join(" ")}
              fill="none"
              stroke={method.color}
              strokeWidth="2"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
            {xs.map((click, i) => (
              <circle
                key={click}
                cx={xScale(click)}
                cy={yScale(values[i])}
                r={hovered === i ? 5.5 : 4}
                fill={method.color}
                stroke="#fff"
                strokeWidth="2"
              />
            ))}
          </g>
        ))}

        {series.map(({ method }, i) => (
          <text
            key={method.id}
            x={WIDTH - MARGIN.right + 10}
            y={endLabels[i]}
            dy="0.32em"
            fontSize="13"
            fontWeight={method.id === "hdbox3d" ? 600 : 400}
            fill="#27272a"
          >
            {method.name.replace(" (ours)", "")}
          </text>
        ))}
      </svg>

      {hovered !== null && (
        <div
          className="pointer-events-none absolute top-2 z-10 rounded-md border border-zinc-200 bg-white px-3 py-2 text-sm shadow-sm"
          style={
            xScale(xs[hovered]) > WIDTH / 2
              ? { right: `${100 - (xScale(xs[hovered]) / WIDTH) * 100 + 2}%` }
              : { left: `${(xScale(xs[hovered]) / WIDTH) * 100 + 2}%` }
          }
        >
          <div className="mb-1 font-medium">{tooltipTitle(xs[hovered])}</div>
          {tooltipRows.map((row) => (
            <div key={row.id} className="flex items-center gap-2">
              <span
                className="size-2.5 rounded-full"
                style={{ background: row.color }}
              />
              <span className="mr-4 flex-1 text-zinc-600">{row.name}</span>
              <span className="tabular-nums">{format(row.value)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
