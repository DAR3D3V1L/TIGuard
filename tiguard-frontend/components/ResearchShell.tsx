'use client'

import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import Image from 'next/image'
import Link from 'next/link'
import { ArrowUp } from 'lucide-react'
import { APIError, checkHealth, checkReady } from '@/lib/api'
import AppNav from './AppNav'

export type Service = 'checking' | 'ready' | 'loading' | 'offline'
const ServiceContext = createContext<Service>('checking')
export const useService = () => useContext(ServiceContext)

export default function ResearchShell({ children }: { children: ReactNode }) {
  const [state, setState] = useState<Service>('checking')
  useEffect(() => {
    let active = true
    async function refresh() {
      try {
        const [, model] = await Promise.all([checkHealth(), checkReady()])
        if (active) setState(model.ready ? 'ready' : 'loading')
      } catch (error) {
        if (active) setState(error instanceof APIError && error.status === 503 ? 'loading' : 'offline')
      }
    }
    void refresh()
    const interval = setInterval(refresh, 15000)
    return () => { active = false; clearInterval(interval) }
  }, [])

  return (
    <ServiceContext.Provider value={state}>
      <a className="skip" href="#top">Skip to content</a>
      <AppNav state={state} />
      {children}
      <footer>
        <div className="wrap foot">
          <Link className="brand" href="/" aria-label="TIGuard home">
            <Image src="/brand/tiguard/tiguard-logo-horizontal-dark.svg" width={135} height={40} alt="TIGuard" />
          </Link>
          <span>AI security research prototype</span>
          <a href="#top">Back to top <ArrowUp size={15}/></a>
        </div>
      </footer>
    </ServiceContext.Provider>
  )
}
