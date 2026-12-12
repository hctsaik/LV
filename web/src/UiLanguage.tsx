import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";

export type UiLanguage = "zh-Hant" | "en";

const preferenceKey = "lv.interfaceLanguage.v2";
const LanguageContext = createContext<{
  language: UiLanguage;
  setLanguage: (language: UiLanguage) => void;
}>({ language: "zh-Hant", setLanguage: () => {} });

function readPreference(): UiLanguage {
  try {
    return window.localStorage.getItem(preferenceKey) === "en" ? "en" : "zh-Hant";
  } catch {
    return "zh-Hant";
  }
}

export function UiLanguageProvider({ children }: { children: ReactNode }) {
  const [language, setLanguage] = useState(readPreference);

  useEffect(() => {
    document.documentElement.lang = language;
    document.title = language === "zh-Hant" ? "VisualLatent · 本機影像分析" : "VisualLatent · Local analysis";
    try {
      window.localStorage.setItem(preferenceKey, language);
    } catch {
      // A host may disable persistent storage while still allowing language changes.
    }
  }, [language]);

  return <LanguageContext.Provider value={{ language, setLanguage }}>{children}</LanguageContext.Provider>;
}

export function useUiLanguage() {
  const { language, setLanguage } = useContext(LanguageContext);
  const t = useCallback((english: string, traditionalChinese: string) =>
    language === "zh-Hant" ? traditionalChinese : english, [language]);
  return { language, setLanguage, t };
}
