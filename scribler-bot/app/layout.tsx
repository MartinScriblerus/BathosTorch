import type { Metadata } from "next";
import { Geist, Geist_Mono, EB_Garamond, Libre_Caslon_Text, Inter, Gentium_Plus } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

const garamond = EB_Garamond({
  subsets: ['latin', 'latin-ext'],
  style: ['normal', 'italic'],
  variable: '--font-garamond',
  display: 'swap',
})

const caslon = Libre_Caslon_Text({
  subsets: ['latin', 'latin-ext'],
  weight: ['400', '700'],
  style: ['normal', 'italic'],
  variable: '--font-caslon',
  display: 'swap',
})

const inter = Inter({
  subsets: ['latin'],
  variable: '--font-inter',
  display: 'swap',
})

// fallback for phonetic / scansion glyphs
const gentium = Gentium_Plus({
  subsets: ['latin', 'latin-ext'],
  weight: ['400', '700'],
  style: ['normal', 'italic'],
  variable: '--font-gentium',
  display: 'swap',
})

export const metadata: Metadata = {
  title: "ScriblerBot",
  description: "Sound and sense search over a Scriblerus Club corpus",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${caslon.variable} ${geistSans.variable} ${geistMono.variable} ${garamond.variable} ${inter.variable} ${gentium.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
