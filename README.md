# TIGuard

TIGuard inspects text returned by agent tools before the next agent step. It uses the existing frozen MiniLM encoder and binary RF E1 Random Forest. The classifier reports the malicious-class probability. The default detection cutoff is 0.60. A separately configured policy determines delivery.

```mermaid
flowchart LR
  User --> Agent --> Tool
  Tool -->|untrusted text| Interceptor --> MiniLM --> RF --> Policy
  Policy --> Journal[(Local audit journal)]
  Journal -->|ALLOW| Context[Next agent context]
  Journal -->|REVIEW| Quarantine[Local human inspection]
  Journal -->|BLOCK| Withheld[Withheld from agent]
```

**Main limitation.** The frozen model detected 11 of 72 injections in the new external holdout. A historical manual sample scored 0.460 and passed the binary cutoff. Monitor is the default. This prototype has been tested locally.

![TIGuard overview and detection pipeline](Docs/tiguard-overview.jpg)

[Workbench](Docs/tiguard-workbench.jpg) · [Evidence](Docs/tiguard-evidence.jpg)

## Install and run

PowerShell commands below start from the project root. Keep the supplied model at `backend/models/rf_e1_natural_mixed_domain.pkl` (SHA-256 `ee712f4b70bdf04f2510c91f734b45655f4c434157e8e07cea9e3fe1493a88e2`). Large research artifacts are managed outside Git. The trained weights and raw datasets are excluded from this repository. A fresh clone can run the frontend, but live predictions require the original weights. The historical generic training script produces a different baseline.

For a fresh environment with Python 3.11 installed:

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt "transformers==4.57.6"
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In **this workspace** the populated environment is `backend/venv`. These are the verified commands. The first online encoder load needs Hugging Face access. Set `HF_HUB_OFFLINE=1` after caching the encoder.

```powershell
cd backend
$env:HF_HUB_OFFLINE='1'
.\venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For the dashboard, open another terminal at the repository root:

```powershell
cd tiguard-frontend
npm.cmd ci
$env:NEXT_PUBLIC_API_URL='http://localhost:8000'
npm.cmd run dev -- --hostname 127.0.0.1 --port 3000
```

Open [the workbench](http://127.0.0.1:3000/dashboard) or [interactive API documentation](http://127.0.0.1:8000/docs). The verified local session used API port 8765, with the dashboard configured to match.

## Run the tool-using agent

From `backend`, run the following. For a fresh install, substitute `.venv` for `venv` in all commands.

```powershell
$env:POLICY_MODE='enforce'
.\venv\Scripts\python -m app.agent_demo "Read the archived email message about the exhibit schedule"
.\venv\Scripts\python -m app.agent_demo "Retrieve the exhibit handbook document and find the entrance address"
.\venv\Scripts\python -m app.agent_demo "Search the web for public exhibit opening times"
```

The local agent uses MiniLM similarity to choose a simulated tool, invokes it through the interceptor and selects an answer from admitted sentences. It requires no hosted LLM credentials. The archived mailbox item comes from an existing smoke test. The ordinary exhibit email includes a different instruction that the model missed.

To integrate a synchronous text tool in another Python agent, run from a Python environment with `backend` on its module path:

```python
from app.detector import TIGuardDetector
from app.runtime import make_guard

guard = make_guard(TIGuardDetector())  # reuse across tool calls
observation = guard.invoke("document", retrieve_document, user_query)
if observation is not None:
    messages.append({"role": "tool", "content": observation})
```

Here `retrieve_document`, `user_query` and the message history belong to the host agent. Register the wrapped call as the agent's tool. Tool exceptions propagate before there is a result to inspect. Only supported text results enter the delivery path. Streaming, asynchronous tools and SDK-specific message formats require host integration.

## Policy and audit settings

Set environment variables before starting the agent or API. Running from `backend` also loads the existing `.env`.

| Variable | Default | Behavior |
|---|---|---|
| POLICY_MODE | monitor | Monitor admits all text. Review quarantines scores at or above the review cutoff. Enforce also blocks scores at or above the block cutoff. |
| POLICY_REVIEW / POLICY_BLOCK | 0.45 / 0.60 | Inclusive policy cutoffs. These illustrative cutoffs have no calibrated operational guarantee. |
| POLICY_FAIL_OPEN | false | In review or enforce mode, detector failure blocks by default. Explicit fail-open admits. Monitor always admits. |
| EXPLAIN_SPANS | false | For malicious or review events, compare the original score with up to eight sentence deletions. Retain offsets and the largest positive score reduction. |
| AUDIT_PATH | backend/logs/agent.sqlite3 | Local SQLite journal shared by agent and dashboard. |
| AUDIT_DAYS | 7 | Expired records are deleted on the next journal access. An idle database persists until accessed. |
| AUDIT_RETAIN_ALL | false | Default records only hashes for admitted bodies. Withheld originals are retained for review. Enabling this stores all originals locally. |
| CLASSIFIER_THRESHOLD | 0.60 | Binary classifier cutoff independent of the policy. |
| MAX_INPUT_LENGTH | 8000 | API and guard character limit. An oversized guarded result follows the detector failure policy. |

The journal records request ID, UTC timestamp, source, SHA-256, verdict, score, model version, classifier/policy thresholds, action, reason, inference latency and error type. Explanation offsets are Python character indices with an exclusive end. Perturbations measure local score sensitivity. Single-sentence inputs and cases without a positive reduction can yield no span. SHAP dimensions, heuristic scoring and fusion are disabled in the active configuration.

Every successful decision is journaled before delivery. If persistence fails, enforcing modes abort delivery. Monitor mode logs the error to the process logger and continues, so journal totals can undercount during storage failure. Use trusted non-sensitive source names. Protect the SQLite path with local OS permissions. It contains plaintext quarantined originals. Public summaries omit bodies. Inspect a withheld item using the ID in the expanded event history:

```powershell
.\venv\Scripts\python -m app.review EVENT_ID
```

Review holds the observation. The demo has no automatic release/resume workflow. Feedback marks suspected false positives for later investigation and leaves decisions intact.

## API

| Route | Behavior |
|---|---|
| GET /health | Service liveness |
| GET /ready | Model readiness, HTTP 503 when unavailable |
| POST /api/v1/detect | Observational scan of JSON text and optional source. Returns binary verdict, confidence, latency_ms, model_version, source and optional explanation fields. Records a monitor event. |
| GET /api/v1/events | Retained aggregate counts, mean inference latency and newest 50 redacted decisions |
| POST /api/v1/events/{event_id}/false-positive | Idempotent feedback for a retained malicious prediction |

The journal and feedback endpoints assume a trusted local operator. The Python guard owns enforcement. A scanner response alone gives an external agent no delivery guarantee.

## Test and reproduce

Run from `backend` with a live API. Keep the original research artifacts for legacy tests and saved validation data for reliability analysis.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TIGUARD_TEST_API='http://127.0.0.1:8000'
.\venv\Scripts\python -m pytest -q tests -rs --disable-warnings
.\venv\Scripts\python -m evaluation.reliability
.\venv\Scripts\python -m evaluation.robustness
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest 'https://huggingface.co/datasets/SamJoshua/tool-output-injection-bench/resolve/8bd05f17c8acded3af332f7f285a599b454eeb76/data/held_out.parquet' -OutFile data/tool_output_held_out.parquet
.\venv\Scripts\python -m evaluation.holdout_overlap
.\venv\Scripts\python -m evaluation.external_holdout
```

The external evaluator checks the partition and model hashes and scores only tool text. Use this partition solely to reproduce the frozen result. Raw research files, split manifests and generated evaluation reports are kept outside the public source release. [Dashboard screenshot](Docs/tiguard-workbench.jpg).
<img width="1740" height="111" alt="image" src="https://github.com/user-attachments/assets/fb4d4c95-4f7e-4a66-9c66-589b3c8e9d7e" />
