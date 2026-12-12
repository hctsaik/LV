import { defineConfig, loadEnv, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import { execFileSync } from "node:child_process";

function buildInstant() {
  const epoch = process.env.SOURCE_DATE_EPOCH;
  const time = epoch === undefined ? new Date() : new Date(Number(epoch) * 1000);
  if (epoch !== undefined && (!/^\d+$/.test(epoch) || !Number.isFinite(time.getTime()))) {
    throw new Error("SOURCE_DATE_EPOCH must be a valid Unix timestamp in seconds.");
  }
  return time;
}

function nativeAppBuildStamp(time: Date): Plugin {
  return {
    name: "nativeapp-build-stamp",
    transformIndexHtml() {
      return [{ tag: "meta", attrs: { name: "nativeapp-build-at", content: time.toISOString() }, injectTo: "head" }];
    },
  };
}

function buildIdAtTaipeiTime(time: Date) {
  const parts = Object.fromEntries(new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Taipei",
    year: "2-digit", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  }).formatToParts(time).map(({ type, value }) => [type, value]));
  return `${parts.year}${parts.month}${parts.day}_${parts.hour}${parts.minute}`;
}

function gitBuildRevision() {
  try {
    const commit = execFileSync("git", ["rev-parse", "--short=8", "HEAD"], { encoding: "utf8" }).trim();
    const status = execFileSync("git", ["status", "--porcelain", "--untracked-files=normal"], { encoding: "utf8" }).trim();
    return `${commit}${status ? "*" : ""}`;
  } catch {
    return "unknown";
  }
}

export default defineConfig(({ mode, command }) => {
  const env = loadEnv(mode, process.cwd(), "LV_");
  const apiTarget = process.env.LV_WEB_API_TARGET || env.LV_WEB_API_TARGET || "http://127.0.0.1:8765";
  const builtAt = buildInstant();
  const buildId = process.env.LV_BUILD_ID || env.LV_BUILD_ID || buildIdAtTaipeiTime(builtAt);
  if (!/^\d{6}_\d{4}$/.test(buildId)) {
    throw new Error("LV_BUILD_ID must use YYMMDD_HHMM format, for example 261212_1158.");
  }
  const buildRevision = process.env.LV_GIT_COMMIT || env.LV_GIT_COMMIT || gitBuildRevision();
  return {
    plugins: [react(), ...(command === "build" ? [nativeAppBuildStamp(builtAt)] : [])],
    define: {
      __LV_BUILD_ID__: JSON.stringify(buildId),
      __LV_BUILD_REVISION__: JSON.stringify(buildRevision),
    },
    server: {
      host: "127.0.0.1",
      proxy: {
        "/api": { target: apiTarget, changeOrigin: false },
      },
    },
  };
});
