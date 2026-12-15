import Image from 'next/image'
import Link from 'next/link'
import { ArrowRight, ArrowUpRight, BookOpen, Bot, Braces, ChevronRight, Fingerprint, Network, ShieldCheck } from 'lucide-react'
import ResearchShell from '@/components/ResearchShell'

const stages = [
  { name: 'Tool output', detail: 'Untrusted text', icon: Braces, anchor: 'input' },
  { name: 'Embedding', detail: 'MiniLM · 384 dimensions', icon: Fingerprint, anchor: 'encoding' },
  { name: 'Classification', detail: 'Random Forest E1', icon: Network, anchor: 'classification' },
  { name: 'Policy check', detail: 'Allow, review or block', icon: ShieldCheck, anchor: 'policy' },
  { name: 'AI agent', detail: 'Allowed content', icon: Bot, anchor: 'delivery' },
]

export default function Home() {
  return (
    <ResearchShell>
      <main id="top">
        <section className="hero">
          <div className="wrap hero-inner">
            <div className="hero-art">
              <Image src="/brand/tiguard/shield.png" width={1536} height={1024} alt=""
                priority sizes="(max-width: 760px) 100vw, 58vw" />
            </div>
            <div className="hero-copy">
              <div className="kicker">AI agent security</div>
              <h1>Detect indirect<br/><em>prompt injection.</em></h1>
              <p>TIGuard scans tool outputs for hidden instructions before they reach your AI agent’s context.</p>
              <div className="buttons">
                <Link className="primary" href="/dashboard">Open workbench <ArrowRight size={19}/></Link>
                <Link className="secondary" href="/detection"><BookOpen size={18}/> Explore method</Link>
              </div>
            </div>
          </div>
        </section>
        <div className="wrap">
          <section className="pipeline panel">
            <div className="section-title">
              <h2>Detection pipeline</h2>
              <Link className="text-link" href="/detection">View details <ArrowUpRight size={15}/></Link>
            </div>
            <ol className="flow">
              {stages.map(({ name, icon: Icon, detail, anchor }) =>
                <li key={name}>
                  <Link href={'/detection#' + anchor}>
                    <span className="node"><Icon size={26} strokeWidth={1.7}/></span>
                    <strong>{name}</strong>
                    <span>{detail}</span>
                  </Link>
                  <span className="connector"><ChevronRight size={15}/></span>
                </li>)}
            </ol>
          </section>
          <section className="study">
            <div>
              <div className="kicker">Research findings</div>
              <h2>How well does it transfer?</h2>
              <p>RF E1 detected 11 of 72 injections in a separate tool-output benchmark. Explore where the classifier missed instructions and how the data affects interpretation.</p>
              <Link className="text-link" href="/analytics">Review the evidence <ArrowRight size={17}/></Link>
            </div>
            <div className="bars">
              <h3>Attack recall <small>RF E1 · 0.60 cutoff</small></h3>
              {[['Historical InjecAgent', 96.4], ['External holdout', 15.3]].map(([name, score]) =>
                <div key={name}><div className="bar-caption">{name}<b>{score}%</b></div>
                  <div className="track"><i style={{width: score + '%'}}/></div></div>)}
            </div>
          </section>
        </div>
      </main>
    </ResearchShell>
  )
}
