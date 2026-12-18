import type { Notice } from "@/lib/api";

export function Notices({ items }: { items: Notice[] }) {
  if (!items.length) return null;
  return (
    <div className="notices" aria-live="polite">
      {items.map((item, index) => (
        <p key={index} className={`notice notice-${item.level}`}>
          {item.text}
        </p>
      ))}
    </div>
  );
}
