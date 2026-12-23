"use client";

// Light, Dark or Paper, as a row of icon buttons.

import { useEffect, useState } from "react";
import { THEMES, applyTheme, readTheme, type Theme } from "@/lib/theme";
import { BookIcon, MoonIcon, SunIcon } from "./Icons";

const ICONS: Record<Theme, typeof SunIcon> = {
  light: SunIcon,
  dark: MoonIcon,
  paper: BookIcon,
};

export function ThemeSwitcher() {
  // Unknown until mounted: the server cannot read the saved choice.
  const [theme, setTheme] = useState<Theme | null>(null);

  useEffect(() => setTheme(readTheme()), []);

  function choose(next: Theme) {
    setTheme(next);
    applyTheme(next);
  }

  return (
    <div className="theme-switcher" role="radiogroup" aria-label="Colour theme">
      {THEMES.map(({ value, label }) => {
        const Icon = ICONS[value];
        return (
          <button
            key={value}
            type="button"
            role="radio"
            aria-checked={theme === value}
            className={theme === value ? "active" : ""}
            title={`${label} theme`}
            aria-label={`${label} theme`}
            onClick={() => choose(value)}
          >
            <Icon size={16} />
          </button>
        );
      })}
    </div>
  );
}
