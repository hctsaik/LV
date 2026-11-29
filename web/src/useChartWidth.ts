import { useEffect, useRef, useState } from "react";

export function useChartWidth(initialWidth: number) {
  const ref = useRef<SVGSVGElement>(null);
  const [width, setWidth] = useState(initialWidth);
  useEffect(() => {
    if (!ref.current) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width) setWidth(Math.round(entry.contentRect.width));
    });
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  return { ref, width };
}
