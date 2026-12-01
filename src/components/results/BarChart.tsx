import type { Method } from "@/data/results";

const MARGIN = { top: 28, right: 16, bottom: 36, left: 56 };
const TRANSITION =
  "transition-all duration-300 ease-out motion-reduce:transition-none";

export interface Bar {
  method: Method;
  value: number;
}

interface Props {
  bars: Bar[];
  yDomain: [number, number];
  yStep: number;
  yLabel: string;
  ariaLabel: string;
  format: (value: number) => string;
  width: number;
  animate: boolean;
}

export function BarChart({
  bars,
  yDomain,
  yStep,
  yLabel,
  ariaLabel,
  format,
  width,
  animate,
}: Props) {
  const WIDTH = width;
  const HEIGHT = Math.round(Math.min(360, Math.max(260, width * 0.48)));
  const PLOT_WIDTH = WIDTH - MARGIN.left - MARGIN.right;
  const PLOT_HEIGHT = HEIGHT - MARGIN.top - MARGIN.bottom;
  const [low, high] = yDomain;
  const yScale = (value: number) =>
    MARGIN.top + (1 - (value - low) / (high - low)) * PLOT_HEIGHT;
  const slot = PLOT_WIDTH / bars.length;
  const barWidth = Math.min(96, slot * 0.56);

  const ticks: number[] = [];
  for (let tick = low; tick <= high + 1e-9; tick += yStep) ticks.push(tick);

  return (
    <svg
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      className="block h-auto w-full select-none"
      role="img"
      aria-label={ariaLabel}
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
      <text
        transform={`translate(14 ${MARGIN.top + PLOT_HEIGHT / 2}) rotate(-90)`}
        textAnchor="middle"
        fontSize="13"
        fill="#52525b"
      >
        {yLabel}
      </text>

      {bars.map(({ method, value }, i) => {
        const center = MARGIN.left + slot * (i + 0.5);
        const top = yScale(value);
        return (
          <g key={method.id}>
            <rect
              x={center - barWidth / 2}
              y={top}
              width={barWidth}
              height={yScale(low) - top}
              rx="3"
              fill={method.color}
              className={animate ? TRANSITION : undefined}
            />
            <text
              style={{ transform: `translate(${center}px, ${top - 8}px)` }}
              textAnchor="middle"
              fontSize="13"
              fill="#27272a"
              className={`tabular-nums ${animate ? TRANSITION : ""}`}
            >
              {format(value)}
            </text>
            <text
              x={center}
              y={HEIGHT - MARGIN.bottom + 22}
              textAnchor="middle"
              fontSize="13"
              fill="#27272a"
            >
              {method.name.replace(" (ours)", "")}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
