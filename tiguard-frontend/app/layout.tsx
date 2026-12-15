import type { Metadata, Viewport } from 'next'
import localFont from 'next/font/local'
import './globals.css'

const geist = localFont({
  src: '../node_modules/next/dist/next-devtools/server/font/geist-latin.woff2',
  weight: '100 900',
  variable: '--font-geist',
})
const mono = localFont({
  src: '../node_modules/next/dist/next-devtools/server/font/geist-mono-latin.woff2',
  weight: '100 900',
  variable: '--font-mono',
})

export const metadata: Metadata = {
  title: { default: 'TIGuard | AI agent security', template: '%s | TIGuard' },
  description: 'Inspect tool outputs for indirect prompt injection and explore the research behind TIGuard.',
  icons: {
    icon: [
      { url: '/brand/tiguard/tiguard-symbol-small.svg', media: '(prefers-color-scheme: light)' },
      { url: '/brand/tiguard/tiguard-symbol-on-dark.svg', media: '(prefers-color-scheme: dark)' },
    ],
    apple: '/brand/tiguard/apple-touch-icon.png',
  },
  manifest: '/site.webmanifest',
}

export const viewport: Viewport = { themeColor: '#16202A', colorScheme: 'dark' }

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={geist.variable + ' ' + mono.variable}>
      <body>{children}</body>
    </html>
  )
}
