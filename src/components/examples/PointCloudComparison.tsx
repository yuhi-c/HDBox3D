import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from "react";
import { ComparisonRenderer } from "@/lib/ComparisonRenderer";
import {
  loadPointCloud,
  type ExampleClicks,
  type PointCloudMetadata,
} from "@/lib/loadPointCloud";

export interface ComparisonExample extends PointCloudMetadata {
  cameraPosition: number[];
  clicks: { hdbox3d: ExampleClicks; easy3d: ExampleClicks };
}

interface Props {
  example: ComparisonExample;
  url: string;
  click: number;
  aspectRatio: number;
  hdbox3dLabel: string;
  pointScale: number;
}

const clamp = (value: number) => Math.min(100, Math.max(0, value));
const KEY_STEP = 2;

function Label({ text, className }: { text: string; className: string }) {
  return (
    <div
      className={`pointer-events-none absolute rounded bg-black/60 px-2 py-1 text-sm text-white ${className}`}
    >
      {text}
    </div>
  );
}

export function PointCloudComparison({
  example,
  url,
  click,
  aspectRatio,
  hdbox3dLabel,
  pointScale,
}: Props) {
  const [x, setX] = useState(50);
  const [y, setY] = useState(72);
  const [status, setStatus] = useState<"loading" | "ready" | "failed">(
    "loading",
  );
  const [unsupported, setUnsupported] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const handleRef = useRef<HTMLButtonElement>(null);
  const rendererRef = useRef<ComparisonRenderer | null>(null);
  const stopDragRef = useRef<(() => void) | null>(null);
  const clickRef = useRef(click);
  clickRef.current = click;
  const pointScaleRef = useRef(pointScale);
  pointScaleRef.current = pointScale;

  const moveBars = (clientX: number, clientY: number) => {
    const box = containerRef.current!.getBoundingClientRect();
    setX(clamp(((clientX - box.left) / box.width) * 100));
    setY(clamp(((clientY - box.top) / box.height) * 100));
  };

  useEffect(() => {
    const container = containerRef.current!;
    let renderer: ComparisonRenderer;
    try {
      renderer = new ComparisonRenderer(canvasRef.current!);
    } catch {
      setUnsupported(true);
      return;
    }
    rendererRef.current = renderer;

    const observer = new ResizeObserver(([entry]) => {
      renderer.setSize(entry.contentRect.width, entry.contentRect.height);
    });
    observer.observe(container);

    // zoom only with ctrl/cmd so plain wheel scrolls the page
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) event.stopPropagation();
    };
    container.addEventListener("wheel", onWheel, {
      capture: true,
      passive: true,
    });

    return () => {
      container.removeEventListener("wheel", onWheel, { capture: true });
      observer.disconnect();
      renderer.dispose();
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    // non-passive so mobile browsers do not scroll and cancel the drag
    const handle = handleRef.current!;
    const onTouch = (event: TouchEvent) => {
      event.preventDefault();
      event.stopPropagation();
      const touch = event.touches[0];
      if (touch) moveBars(touch.clientX, touch.clientY);
    };
    handle.addEventListener("touchstart", onTouch, { passive: false });
    handle.addEventListener("touchmove", onTouch, { passive: false });
    return () => {
      handle.removeEventListener("touchstart", onTouch);
      handle.removeEventListener("touchmove", onTouch);
      stopDragRef.current?.();
    };
  }, []);

  useEffect(() => {
    let stale = false;
    setStatus("loading");
    loadPointCloud(url, example)
      .then((cloud) => {
        if (stale) return;
        rendererRef.current?.setCloud(
          cloud,
          example.cameraPosition,
          example.radiusScale,
          example.clicks,
        );
        rendererRef.current?.setClick(clickRef.current);
        rendererRef.current?.setPointScale(pointScaleRef.current);
        setStatus("ready");
      })
      .catch(() => {
        if (!stale) setStatus("failed");
      });
    return () => {
      stale = true;
    };
  }, [example, url]);

  useEffect(() => {
    rendererRef.current?.setClick(click);
  }, [click]);

  useEffect(() => {
    rendererRef.current?.setPointScale(pointScale);
  }, [pointScale]);

  useEffect(() => {
    rendererRef.current?.setSplit(x / 100, y / 100);
  }, [x, y]);

  const startPointerDrag = (event: PointerEvent<HTMLButtonElement>) => {
    if (event.pointerType === "touch") return;
    event.preventDefault();
    const onMove = (e: globalThis.PointerEvent) =>
      moveBars(e.clientX, e.clientY);
    const stop = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
      stopDragRef.current = null;
    };
    stopDragRef.current?.();
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
    stopDragRef.current = stop;
  };

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    const moves: Record<string, () => void> = {
      ArrowLeft: () => setX((v) => clamp(v - KEY_STEP)),
      ArrowRight: () => setX((v) => clamp(v + KEY_STEP)),
      ArrowUp: () => setY((v) => clamp(v - KEY_STEP)),
      ArrowDown: () => setY((v) => clamp(v + KEY_STEP)),
    };
    if (moves[event.key]) {
      event.preventDefault();
      moves[event.key]();
    }
  };

  const message = unsupported
    ? "This viewer needs WebGL, which is not available in this browser."
    : status === "failed"
      ? "Could not load this scene."
      : status === "loading"
        ? "Loading point cloud…"
        : null;

  return (
    <div
      ref={containerRef}
      className="relative w-full overflow-hidden rounded-lg bg-zinc-900 select-none"
      style={{ aspectRatio }}
    >
      <canvas
        ref={canvasRef}
        aria-label={`3D point cloud of ${example.id} with the predicted masks. Drag to rotate.`}
        className="absolute inset-0 size-full cursor-grab active:cursor-grabbing"
      />

      <div
        className="pointer-events-none absolute top-0 w-0.5 bg-white/70"
        style={{ left: `${x}%`, height: `${y}%` }}
      />
      <div
        className="pointer-events-none absolute inset-x-0 h-0.5 bg-white/70"
        style={{ top: `${y}%` }}
      />

      {y > 8 && x > hdbox3dLabel.length + 4 && (
        <Label text={hdbox3dLabel} className="top-2 left-2" />
      )}
      {y > 8 && x < 82 && <Label text="Easy3D" className="top-2 right-2" />}
      {y < 92 && (
        <Label
          text="Ground truth"
          className="bottom-2 left-1/2 -translate-x-1/2"
        />
      )}

      {message && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-4 text-center text-sm text-zinc-200">
          {message}
        </div>
      )}

      <button
        type="button"
        aria-label="Move the comparison bars by dragging or with the arrow keys"
        ref={handleRef}
        onKeyDown={onKeyDown}
        onPointerDown={startPointerDrag}
        className="absolute flex size-10 -translate-x-1/2 -translate-y-1/2 cursor-move touch-none items-center justify-center rounded-full bg-white text-zinc-800 shadow-lg before:absolute before:-inset-3 before:content-['']"
        style={{ left: `${x}%`, top: `${y}%` }}
      >
        <svg
          viewBox="0 0 24 24"
          className="size-6"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M12 3v18M3 12h18M12 3l-3 3M12 3l3 3M12 21l-3-3M12 21l3-3M3 12l3-3M3 12l3 3M21 12l-3-3M21 12l-3 3" />
        </svg>
      </button>
    </div>
  );
}
