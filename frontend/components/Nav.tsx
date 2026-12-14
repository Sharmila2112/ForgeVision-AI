"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Overview", icon: "M3 12l9-8 9 8M5 10v10h5v-6h4v6h5V10" },
  { href: "/upload", label: "Inspect", icon: "M12 16V4m0 0l-4 4m4-4l4 4M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3" },
  { href: "/inspections", label: "History", icon: "M12 8v4l3 2M3 12a9 9 0 1018 0 9 9 0 00-18 0" },
  { href: "/models", label: "Model lab", icon: "M9 3v6L4 18a2 2 0 002 3h12a2 2 0 002-3l-5-9V3M8 3h8" },
];

function isActive(pathname: string, href: string) {
  return href === "/" ? pathname === "/" : pathname === href || pathname.startsWith(`${href}/`);
}

export function Nav() {
  const pathname = usePathname();
  return (
    <>
      {/* Desktop sidebar */}
      <aside className="fixed inset-y-0 left-0 z-20 hidden w-60 flex-col border-r border-line bg-panel/95 backdrop-blur lg:flex">
        <Link href="/" className="flex items-center gap-3 border-b border-line px-5 py-5">
          <Logo />
          <span>
            <span className="block text-sm font-semibold tracking-tight text-zinc-100">ForgeVision AI</span>
            <span className="block text-[11px] uppercase tracking-[0.14em] text-zinc-500">Inspection platform</span>
          </span>
        </Link>
        <nav aria-label="Main" className="flex-1 space-y-1 px-3 py-4">
          {links.map((link) => {
            const active = isActive(pathname, link.href);
            return (
              <Link
                key={link.href}
                href={link.href}
                aria-current={active ? "page" : undefined}
                className={`flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors ${
                  active
                    ? "bg-accent/10 text-accent-strong ring-1 ring-inset ring-accent/30"
                    : "text-zinc-400 hover:bg-panel-2 hover:text-zinc-100"
                }`}
              >
                <Icon d={link.icon} />
                {link.label}
              </Link>
            );
          })}
        </nav>
        <p className="border-t border-line px-5 py-4 text-[11px] leading-relaxed text-zinc-500">
          Decision support only. A qualified inspector makes every disposition.
        </p>
      </aside>

      {/* Mobile top bar */}
      <header className="sticky top-0 z-20 border-b border-line bg-panel/95 backdrop-blur lg:hidden">
        <div className="flex items-center justify-between px-4 py-3">
          <Link href="/" className="flex items-center gap-2 text-sm font-semibold">
            <Logo /> ForgeVision AI
          </Link>
        </div>
        <nav aria-label="Main" className="flex gap-1 overflow-x-auto px-2 pb-2">
          {links.map((link) => {
            const active = isActive(pathname, link.href);
            return (
              <Link
                key={link.href}
                href={link.href}
                aria-current={active ? "page" : undefined}
                className={`whitespace-nowrap rounded-md px-3 py-1.5 text-sm ${
                  active ? "bg-accent/10 text-accent-strong" : "text-zinc-400 hover:text-zinc-100"
                }`}
              >
                {link.label}
              </Link>
            );
          })}
        </nav>
      </header>
    </>
  );
}

function Icon({ d }: { d: string }) {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4 shrink-0" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={d} />
    </svg>
  );
}

function Logo() {
  return (
    <span className="grid h-8 w-8 place-items-center rounded-lg bg-accent/15 ring-1 ring-accent/40" aria-hidden="true">
      <svg viewBox="0 0 24 24" className="h-4.5 w-4.5 text-accent" fill="none" stroke="currentColor" strokeWidth={2}>
        <path d="M3 7V5a2 2 0 012-2h2M17 3h2a2 2 0 012 2v2M21 17v2a2 2 0 01-2 2h-2M7 21H5a2 2 0 01-2-2v-2" />
        <circle cx="12" cy="12" r="3.5" />
      </svg>
    </span>
  );
}
