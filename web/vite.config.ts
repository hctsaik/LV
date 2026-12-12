import { defineConfig, loadEnv, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

function nativeAppBuildStamp(): Plugin {
  const epoch = process.env.SOURCE_DATE_EPOCH;
  const time = epoch === undefined ? new Date() : new Date(Number(epoch) * 1000);
  if (epoch !== undefined && (!/^\d+$/.test(epoch) || !Number.isFinite(time.getTime()))) {
    throw new Error("SOURCE_DATE_EPOCH must be a valid Unix timestamp in seconds.");
  }
  const content = time.toISOString();
  return {
    name: "nativeapp-build-stamp",
    transformIndexHtml() {
      return [{ tag: "meta", attrs: { name: "nativeapp-build-at", content }, injectTo: "head" }];
    },
  };
}

export default defineConfig(({ mode, command }) => {
  const env = loadEnv(mode, process.cwd(), "LV_");
  const apiTarget = process.env.LV_WEB_API_TARGET || env.LV_WEB_API_TARGET || "http://127.0.0.1:8765";
  return {
    plugins: [react(), command === "build" && nativeAppBuildStamp()],
    server: {
      host: "127.0.0.1",
      proxy: {
        "/api": { target: apiTarget, changeOrigin: false },
      },
    },
  };
});
