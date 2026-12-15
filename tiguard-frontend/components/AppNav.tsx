'use client'

import Image from 'next/image'
import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { useEffect, useState } from 'react'
import { ArrowUpRight, Menu, X } from 'lucide-react'
import type { Service } from './ResearchShell'

const links = [
  { href: '/', label: 'Overview' },
  { href: '/dashboard', label: 'Workbench' },
  { href: '/detection', label: 'Method' },
  { href: '/analytics', label: 'Evidence' },
]

export default function AppNav({ state }: { state: Service }) {
  const pathname = usePathname()
  const [open, setOpen] = useState(false)
  useEffect(() => {
    const close = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false)
    }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [])

  return (
    <header className="site-nav">
      <div className="wrap nav-inner">
        <Link href="/" className="brand" aria-label="TIGuard home" onClick={() => setOpen(false)}>
          <Image src="/brand/tiguard/tiguard-logo-horizontal-dark.svg" width={162} height={48} alt="TIGuard" priority />
        </Link>
        <nav id="nav" className={open ? 'links open' : 'links'} aria-label="Main navigation">
          {links.map(link => (
            <Link key={link.href} href={link.href} onClick={() => setOpen(false)}
              aria-current={pathname === link.href ? 'page' : undefined}>{link.label}</Link>
          ))}
        </nav>
        <div className="actions">
          <span className="status" data-state={state} role="status">
            <i />{state === 'ready' ? 'API online' : state === 'checking' ? 'Checking API' :
              state === 'loading' ? 'Model unavailable' : 'API offline'}
          </span>
          <a className="docs" href={(process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000') + '/docs'}
            target="_blank" rel="noreferrer">API docs <ArrowUpRight size={16}/></a>
          <button className="menu" aria-label={open ? 'Close menu' : 'Open menu'} aria-expanded={open}
            aria-controls="nav" onClick={() => setOpen(!open)}>{open ? <X/> : <Menu/>}</button>
        </div>
      </div>
    </header>
  )
}
