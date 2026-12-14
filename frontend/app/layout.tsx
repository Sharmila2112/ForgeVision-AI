import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "ForgeVision AI",
  description: "Industrial visual inspection with transparent model outputs, visual explanations and evidence-grounded reports.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-base font-sans text-zinc-100 antialiased">{children}</body>
    </html>
  );
}
