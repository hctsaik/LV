import { useState, type ImgHTMLAttributes } from "react";

export default function AvailableImage({ src, alt, ...props }: ImgHTMLAttributes<HTMLImageElement>) {
  const [failedSource, setFailedSource] = useState<string | undefined>();
  if (src && failedSource === src) return <span role="status">影像已無法讀取。</span>;
  return <img {...props} src={src} alt={alt} onError={(event) => {
    setFailedSource(src);
    props.onError?.(event);
  }} />;
}
