import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from "react";

interface Props {
  images: { hdbox3d: string; easy3d: string; groundTruth: string };
  hdbox3dLabel: string;
  alt: string;
  aspectRatio: number;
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

function View({ src, clipPath }: { src: string; clipPath: string }) {
  return (
    <img
      src={src}
      alt=""
      draggable={false}
      className="absolute inset-0 size-full object-cover"
      style={{ clipPath }}
    />
  );
}

export function ImageComparison({
  images,
  hdbox3dLabel,
  alt,
  aspectRatio,
}: Props) {
  const [x, setX] = useState(50);
  const [y, setY] = useState(72);
  const containerRef = useRef<HTMLDivElement>(null);
  const handleRef = useRef<HTMLButtonElement>(null);
  const stopDragRef = useRef<(() => void) | null>(null);

  const moveBars = (clientX: number, clientY: number) => {
    const box = containerRef.current!.getBoundingClientRect();
    setX(clamp(((clientX - box.left) / box.width) * 100));
    setY(clamp(((clientY - box.top) / box.height) * 100));
  };

  useEffect(() => {
    const handle = handleRef.current!;
    const onTouch = (event: TouchEvent) => {
      event.preventDefault();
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

  return (
    <div
      ref={containerRef}
      className="relative w-full overflow-hidden rounded-lg bg-zinc-900 select-none"
      style={{ aspectRatio }}
    >
      <div role="img" aria-label={alt} className="absolute inset-0">
        <View
          src={images.hdbox3d}
          clipPath={`inset(0 ${100 - x}% ${100 - y}% 0)`}
        />
        <View src={images.easy3d} clipPath={`inset(0 0 ${100 - y}% ${x}%)`} />
        <View src={images.groundTruth} clipPath={`inset(${y}% 0 0 0)`} />
      </div>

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
