// The colour theme chosen by the user: light, dark or paper.
// The choice is kept in localStorage and applied as <html data-theme="...">.

export type Theme = "light" | "dark" | "paper";

export const THEME_KEY = "papeer-theme";
export const DEFAULT_THEME: Theme = "light";
export const THEMES: { value: Theme; label: string }[] = [
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
  { value: "paper", label: "Paper" },
];

export function readTheme(): Theme {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (THEMES.some((theme) => theme.value === saved)) return saved as Theme;
  } catch {
    // Storage can be blocked; the default theme is used then.
  }
  return DEFAULT_THEME;
}

export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // The theme still applies for this visit.
  }
}

/** Runs in <head> before the page is painted, so the saved theme shows
 *  without a flash of the default one. Kept in step with readTheme above;
 *  an old saved "system" choice falls back to the default. */
export const THEME_SCRIPT = `(function(){try{var c=localStorage.getItem("${THEME_KEY}");}catch(e){}
if(c!=="light"&&c!=="dark"&&c!=="paper"){c="${DEFAULT_THEME}";}
document.documentElement.dataset.theme=c;})();`;
