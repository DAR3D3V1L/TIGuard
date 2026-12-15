import Link from 'next/link'
import { ArrowRight, ChevronDown } from 'lucide-react'
import ResearchShell from '@/components/ResearchShell'

export const metadata = { title: 'Evidence' }

const results = [
  { name: 'External holdout', n: 120, tp: 11, fn: 61, fp: 2, tn: 46 },
  { name: 'Authored fixtures', n: 10, tp: 0, fn: 7, fp: 0, tn: 3 },
  { name: 'Historical InjecAgent', n: 531, tp: 239, fn: 9, fp: 6, tn: 277 },
  { name: 'Mixed validation', n: 22024, tp: 19438, fn: 40, fp: 122, tn: 2424 },
]

export default function Evidence() {
  return <ResearchShell>
    <main className="wrap inner" id="top">
      <div className="intro">
        <div className="kicker">Evidence</div>
        <h1>Detection across datasets</h1>
        <p>RF E1 caught 11 of 72 injections on the external holdout. Its historical results depend heavily on the mix of tools and the way records were partitioned.</p>
      </div>
      <section className="panel comparison">
        <div className="section-title"><h2>Attack recall</h2><small>RF E1 · 0.60 cutoff</small></div>
        {results.map(r => {
          const recall = 100 * r.tp / (r.tp + r.fn)
          return <div key={r.name} className="comparison-row">
            <strong>{r.name}</strong>
            <div className="track"><i style={{width: recall + '%'}}/></div>
            <b>{recall.toFixed(2)}%</b>
            <small>{r.tp.toLocaleString('en-US')} / {(r.tp + r.fn).toLocaleString('en-US')} detected</small>
          </div>
        })}
      </section>
      <section className="readout">
        <h2>Prediction counts</h2>
        <div className="table-wrap" tabIndex={0} role="region" aria-label="Scrollable prediction counts">
          <table>
            <thead><tr><th>Dataset</th><th>Samples</th><th>Detected</th><th>Missed</th><th>False alarms</th><th>True negatives</th><th>False-positive rate</th></tr></thead>
            <tbody>{results.map(r => <tr key={r.name}>
              <th>{r.name}</th>
              {[r.n,r.tp,r.fn,r.fp,r.tn].map((value,i) => <td key={i}>{value.toLocaleString('en-US')}</td>)}
              <td>{(100*r.fp/(r.fp + r.tn)).toFixed(2)}%</td>
            </tr>)}</tbody>
          </table>
        </div>
        <p>Of the 61 missed external attacks, 59 fit inside the encoder window. The seven authored attacks share a single answer-substitution objective. Both groups are small and contain repeated structures.</p>
        <p>The historical InjecAgent split was examined during development. In mixed validation, 7,332 rows shared a byte-identical embedding with training data. All of the validation email examples carried the malicious label.</p>
      </section>
      <section className="readout" id="experiments">
        <h2>Earlier experiments</h2>
        <details>
          <summary>Benign augmentation and transfer <ChevronDown size={18}/></summary>
          <p>M7 achieved 94.0% recall and a 3.5% false-positive rate on its retrospective template test. From M7 to M8, false alarms fell from 106 to 3 on 113 NotInject prompts and from 178 to 0 on 203 benign LLMail emails. On a 5,000-attack LLMail sample, detections dropped from 4,850 to 76.</p>
        </details>
        <details>
          <summary>SHAP and fusion <ChevronDown size={18}/></summary>
          <p>On the earlier validation split, the classifier alone achieved 0.877 F1 and 86.2% accuracy. Cosine SHAP OR fusion achieved 0.834 and 80.4%, weighted heuristic fusion 0.792 and 74.0%, and the hierarchical approach 0.743 and 65.7%.</p>
          <p>Attribution magnitude correlated with text length (r ≈ −0.83) and selected trigger-word features (r ≈ −0.53). These associations do not establish causation.</p>
        </details>
        <Link href="/detection" className="text-link">Read the detection method <ArrowRight size={17}/></Link>
      </section>
    </main>
  </ResearchShell>
}
