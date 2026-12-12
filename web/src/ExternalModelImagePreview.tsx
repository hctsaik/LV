import type { FalsePositiveExternalRun } from "./api";

export default function ExternalModelImagePreview({ sourceUrl, inputUrl, size, detections }: {
  sourceUrl: string;
  inputUrl: string;
  size?: [number, number];
  detections: FalsePositiveExternalRun["prediction"]["detections"];
}) {
  return <div className="fp-ext-result-grid">
    <figure>
      <div className="fp-ext-image-stage" style={{ aspectRatio: size ? `${size[0]} / ${size[1]}` : "4 / 3" }}>
        <img src={sourceUrl} alt="外部模型原始輸入" />
        {detections.map((detection, index) => {
          const [x1, y1, x2, y2] = detection.box;
          return <span key={`${detection.output_index ?? index}-${index}`} className="fp-ext-detection-box" style={{
            left: `${x1 * 100}%`, top: `${y1 * 100}%`, width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%`,
          }}><small>{detection.class} {detection.score.toFixed(3)}</small></span>;
        })}
      </div>
      <figcaption>原始來源上的最終輸出框</figcaption>
    </figure>
    <figure>
      <img className="fp-ext-input-preview" src={inputUrl} alt="送入模型的前處理影像" />
      <figcaption>實際模型輸入預覽</figcaption>
    </figure>
  </div>;
}
