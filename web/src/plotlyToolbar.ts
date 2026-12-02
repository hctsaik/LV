import type { Config } from "plotly.js";
import type { UiLanguage } from "./UiLanguage";

const baseToolbar: Partial<Config> = {
  displaylogo: false,
  responsive: true,
  showSendToCloud: false,
};

export const plotlyToolbar: Record<UiLanguage, Partial<Config>> = {
  en: baseToolbar,
  "zh-Hant": {
    ...baseToolbar,
    locale: "zh-TW",
    locales: { "zh-TW": { dictionary: {
      "Download plot as a PNG": "下載圖表為 PNG",
      "Download plot": "下載圖表",
      Zoom: "框選縮放",
      Pan: "平移",
      "Box Select": "矩形框選",
      "Lasso Select": "套索選取",
      "Zoom in": "放大",
      "Zoom out": "縮小",
      Autoscale: "自動縮放",
      "Reset axes": "重設座標軸",
      "Toggle Spike Lines": "切換座標指示線",
      "Show closest data on hover": "游標停留時顯示最近的資料點",
      "Toggle show closest data on hover": "切換游標停留時的最近資料點",
      "Compare data on hover": "游標停留時比較資料",
      "Orbital rotation": "環繞旋轉",
      "Turntable rotation": "水平旋轉",
      "Reset camera to default": "重設為預設視角",
      "Reset camera to last save": "還原上次儲存的視角",
    } } },
  },
};
