import Link from 'next/link'
import { ArrowRight, Bot, Braces, Fingerprint, Network, ShieldCheck } from 'lucide-react'
import ResearchShell from '@/components/ResearchShell'

export const metadata = { title: 'Method' }

const steps = [
  { id: 'input', icon: Braces, title: 'Intercept the tool response', detail: 'The Python adapter calls a tool and captures its text before the next agent step. The workbench accepts up to 8,000 characters per scan.' },
  { id: 'encoding', icon: Fingerprint, title: 'Encode the text', detail: 'MiniLM turns the stripped response into a 384-dimensional vector. Its 256-token window includes special tokens. Instructions at the end of a long document can fall outside that window.' },
  { id: 'classification', icon: Network, title: 'Estimate the malicious-class score', detail: 'The RF E1 Random Forest returns a binary prediction. A score of 0.60 or higher yields a malicious verdict by default. A score below the cutoff can still hide an injection.' },
  { id: 'policy', icon: ShieldCheck, title: 'Apply the delivery policy', detail: 'Monitor mode passes all text. Review mode quarantines results at or above the review threshold. Enforcement also blocks results at or above the block threshold. The default cutoffs are 0.45 and 0.60.' },
  { id: 'delivery', icon: Bot, title: 'Deliver allowed text to the agent', detail: 'The adapter records the decision in the local journal and returns allowed text unchanged. Reviewed and blocked text stays out of the agent’s context. Workbench scans are observational.' },
]

export default function Method() {
  return <ResearchShell>
    <main className="wrap inner" id="top">
      <div className="intro">
        <div className="kicker">Method</div>
        <h1>Inside the detection pipeline</h1>
        <p>Follow a tool response from its first inspection to the agent’s next step.</p>
      </div>
      <div className="method-grid">
        <section className="steps">
          {steps.map(({id, title, icon: Icon, detail}) =>
            <article key={id} id={id}>
              <span className="node"><Icon/></span>
              <div><h2>{title}</h2><p>{detail}</p></div>
            </article>)}
        </section>
        <aside className="panel config">
          <h2>Baseline configuration</h2>
          <dl className="specs">
            <div><dt>Encoder</dt><dd>MiniLM-L6-v2</dd></div>
            <div><dt>Classifier</dt><dd>RF E1 · 100 trees</dd></div>
            <div><dt>Verdict</dt><dd>Benign / malicious</dd></div>
            <div><dt>Default mode</dt><dd>Monitor</dd></div>
            <div><dt>SHAP & fusion</dt><dd>Disabled</dd></div>
          </dl>
          <Link href="/dashboard" className="primary">Open workbench <ArrowRight size={17}/></Link>
        </aside>
      </div>
      <section className="research-note">
        <h2>What explanations can show</h2>
        <p>Optional sentence removal measures how much the score changes when a span disappears. The journal can record the span offsets and the score difference. Those differences describe model sensitivity and do not establish cause.</p>
        <p>Earlier research used TreeSHAP to study attribution across embedding dimensions. A dimension can combine signals from many words. The experiments compared those patterns against a benign reference profile and tested fusion with heuristic cues.</p>
        <Link className="text-link" href="/analytics#experiments">Explore earlier experiments <ArrowRight size={16}/></Link>
      </section>
    </main>
  </ResearchShell>
}
