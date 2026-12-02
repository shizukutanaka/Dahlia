import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import ja from "./locales/ja.json";
import en from "./locales/en.json";
import es from "./locales/es.json";
import de from "./locales/de.json";
import fr from "./locales/fr.json";
import pt from "./locales/pt.json";
import ko from "./locales/ko.json";
import zhHans from "./locales/zh-Hans.json";

export const LOCALES = ["ja", "en", "es", "de", "fr", "pt", "ko", "zh-Hans"] as const;
export type Locale = (typeof LOCALES)[number];
type Messages = typeof ja;
export type I18nKey = keyof Messages;
type Params = Record<string, string | number>;

export const LOCALE_NAMES: Record<Locale, string> = {
  ja: "日本語",
  en: "English",
  es: "Español",
  de: "Deutsch",
  fr: "Français",
  pt: "Português",
  ko: "한국어",
  "zh-Hans": "简体中文",
};

const dictionaries: Record<Locale, Messages> = {
  ja,
  en,
  es,
  de,
  fr,
  pt,
  ko,
  "zh-Hans": zhHans,
};

const STORAGE_KEY = "dahlia.language";

function saveLocale(locale: Locale): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, locale);
  } catch {
    return;
  }
}

function isLocale(value: string | null): value is Locale {
  return value !== null && (LOCALES as readonly string[]).includes(value);
}

function storedLocale(): Locale {
  try {
    const value = window.localStorage.getItem(STORAGE_KEY);
    if (isLocale(value)) return value;
  } catch {
    return "ja";
  }
  return "ja";
}

function interpolate(template: string, params?: Params): string {
  if (!params) return template;
  return template.replace(/\{([A-Za-z0-9_]+)\}/g, (match, name) =>
    name in params ? String(params[name]) : match,
  );
}

interface I18nValue {
  locale: Locale;
  setLocale: (locale: Locale) => void;
  t: (key: I18nKey, params?: Params) => string;
}

const I18nContext = createContext<I18nValue | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(storedLocale);

  const value = useMemo<I18nValue>(() => {
    const t = (key: I18nKey, params?: Params) =>
      interpolate(dictionaries[locale][key] ?? ja[key], params);
    return {
      locale,
      setLocale: (next) => {
        setLocaleState(next);
        saveLocale(next);
      },
      t,
    };
  }, [locale]);

  useEffect(() => {
    document.documentElement.lang = locale;
    document.title = value.t("app.title");
  }, [locale, value]);

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nValue {
  const value = useContext(I18nContext);
  if (!value) throw new Error("useI18n must be used inside I18nProvider");
  return value;
}
