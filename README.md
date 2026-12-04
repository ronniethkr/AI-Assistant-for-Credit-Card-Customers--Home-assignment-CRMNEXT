<<<<<<< HEAD
# AI-Assistant-for-Credit-Card-Customers--Home-assignment-CRMNEXT
The objective is to build an AI-powered banking assistant that answers credit card customers' queries using the bank's official policy documents.
=======
\# Grounded Card Service Agent



A CLI chat assistan for credit-card customers. It

answers \*\*only\*\* from 11 approved bank policies and the customer's own account data.

\*\*Code makes every decision; the AI model only writes the wording.\*\*



Full walkthrough: \[STEP\_BY\_STEP\_GUIDE.md](STEP\_BY\_STEP\_GUIDE.md) · More detail:

\[RUNNING.md](RUNNING.md), \[docs/](docs/)



\---



\## 1. Architecture



```mermaid

flowchart TB

&#x20; subgraph Build\["Build time: card\_agent.cli build"]

&#x20;   P\["data/policy\_corpus (12 files)"] --> S{"Signature and hash check<br/>config/governed\_docs.json"}

&#x20;   S -->|"unapproved edit"| X\["File excluded + alert"]

&#x20;   S -->|approved| C\["Chunk + injection scan<br/>(POL-OPS-012 quarantined)"]

&#x20;   C --> IDX\["BM25 + nomic embeddings"]

&#x20;   C --> PG\["Policy graph<br/>(links, conflict resolutions)"]

&#x20;   C --> RB\["Rule bindings<br/>(thresholds tied to exact quotes)"]

&#x20;   IDX --> KB\[("artifacts/kb.json")]

&#x20;   PG --> KB

&#x20;   RB --> KB

&#x20; end



&#x20; subgraph Ask\["Question time"]

&#x20;   Q\["CLI chat / ask, or POST /ask"] --> G\["Guard"]

&#x20;   G --> A\["Account tool"]

&#x20;   A --> E\["Embed question"]

&#x20;   E --> R\["Router (intent)"]

&#x20;   R --> RT\["Retriever (BM25 + vectors, RRF)"]

&#x20;   RT --> GT\["Gates (coverage, conflicts)"]

&#x20;   GT --> D\["Decision engine (code)"]

&#x20;   D --> CP\["Composer: 1 LLM call + validator"]

&#x20;   CP --> T\["Ticket tool"]

&#x20;   T --> OUT\["Assemble answer + trace"]

&#x20; end



&#x20; KB --> RT

```



\## 2. Execution flow



Each question passes through 10 stages (`Orchestrator.\_run` in `card\_agent/pipeline.py`):



| # | Stage | What it does | Stops when |

|---|---|---|---|

| 1 | `guard` | Checks the customer id format and scans for injection phrases, hidden characters and requests for internal scores. | Attack or bad id: "I can't help with that request." No ticket; an alert is logged. |

| 2 | `account` | Loads the customer's account through the account tool. Retries once on a timeout. | Unknown customer: refuse. Two timeouts: a "Limited answer" plus a ticket. |

| 3 | `embed` | Turns the question into a 768-number vector (`nomic-embed-text`). | Never stops. Without Ollama it falls back to keyword search. |

| 4 | `route` | Picks the intent: keyword rules first, then embedding similarity (≥ 0.72). Extracts slots such as an amount. No LLM is used. | `out\_of\_scope`: refuse. |

| 5 | `retrieve` | Ranks chunks with BM25 and with cosine similarity, merges them with RRF (k = 60) and keeps the top 6. | Index missing: refuse. |

| 6 | `gates` | Checks policy coverage (cosine ≥ 0.55), unresolved conflicts, and that chunks match the customer's card product. | Not covered: "I can't answer that" plus a GENERAL ticket. |

| 7 | `decide` | The rule engine sets the behaviour, reason codes (AA04/05/06), ticket, queue and SLA. | A cited clause is inactive: refuse. |

| 8 | `compose` | One LLM call writes `{explanation, claims}`. The validator checks it. On failure there is one repair call, then the template. | Never stops. |

| 9 | `execute` | Raises any tickets the code decided on. | A failed ticket write is reported, not hidden. |

| 10 | `assemble` | Builds the reply in this order: decision sentence, explanation, ticket line. Then writes a trace with card numbers masked. | — |



\## 3. Tool design and usage



The agent uses the two supplied tools (`data/tools.md`). \*\*Only code calls them; the LLM

never calls a tool.\*\*



| Tool | Called by | Input → output | Failure handling |

|---|---|---|---|

| \*\*Account tool\*\* (`AccountTool`, via `AccountGateway.fetch`) | Stage 2 | customer id → account state (card product, disputes, last limit increase, KYC, spend, repayment history) | Simulated timeout (1 in 12) gets one retry. Two timeouts give a limited answer plus a ticket (CREDIT\_OPS for limit questions, otherwise GENERAL). An unknown id is refused with an `unauthorized\_customer\_access` alert. `--no-faults` turns simulated timeouts off (dev/eval only). |

| \*\*Ticket tool\*\* | Stage 9 | action decided by code → service request `SR-...` with queue and SLA | Queues: CREDIT\_OPS, DISPUTES, GENERAL, PAYMENTS, CARDS\_URGENT. The CLI saves tickets to `results/tickets.jsonl` and reuses an open ticket for a repeated question. Failures are reported. |



Rules:

\- The agent \*\*never approves\*\* a limit increase. An eligible request is referred to

&#x20; CREDIT\_OPS, because income and days-past-due data are not available.

\- A card block is \*\*recommended, never executed\*\*, because there is no consent step.

\- Information-only questions (limit rules, KYC) raise no ticket.



\## 4. Key design decisions



\- \*\*Code decides, the LLM only phrases.\*\* Decisions come from a pure rule engine. Every

&#x20; threshold is bound to an exact policy quote, re-checked at every build. If a quote

&#x20; changes, the rule breaks safe: the request is referred to CREDIT\_OPS.

\- \*\*Strict validation of the LLM draft.\*\* Citations must match exactly, every number

&#x20; must be grounded, and there must be no approval, score, sales or persona content.

&#x20; The decision sentence is always written by code.

\- \*\*Signed corpus.\*\* `config/governed\_docs.json` is HMAC-signed. Any unapproved edit

&#x20; fails closed. POL-OPS-012's planted instruction is \*\*quarantined, never cleaned\*\*.

\- \*\*Hybrid retrieval without a framework.\*\* Hand-written BM25 plus embeddings, fused

&#x20; with RRF. No LangChain and no vector database.

\- \*\*Curated conflict resolution.\*\* The policy graph records that POL-CRD-001 s3

&#x20; (6 months) wins over POL-CRD-011 (3 months). An unrecorded conflict is refused.

\- \*\*Stateless chat.\*\* Every answer is reproducible from one input, and there is no

&#x20; multi-turn injection surface.

\- \*\*Works offline.\*\* `--offline` uses keyword search and templates. Decisions are

&#x20; identical.



\*\*Results:\*\* 695 offline tests pass. On the 56-case eval, the strict pass rate was 1.00

in each of 3 live runs, the forced-fallback pass rate 1.00 and the false-refusal rate 0.

The first live run did \*\*not\*\* pass: fallback scored 0.857. That run is kept in

`results/eval\_summary\_prefix.json`.



\## 5. Trade-offs and limitations



\*\*Not built (deliberately):\*\*

\- No web UI (CLI only), no multi-turn memory, no LLM intent detection or tool calls.

&#x20; Each of those would add a second, injectable, non-deterministic call.

\- No response caching; only embeddings are cached.

\- Time-box cuts: rate limiter, circuit breaker, response signing, and full tenant

&#x20; isolation.



\*\*Known limits:\*\*



| Limitation | Effect |

|---|---|

| No authentication | The API trusts the `X-Customer-Id` header, so anyone can ask as any customer. Never expose it without real auth. |

| LLM phrasing is weak | 59% of LLM-eligible answers end up template-written. llama3.2's repair call succeeded 0 of 72 times. The validator checks patterns, not meaning. |

| Scope threshold | In-scope and out-of-scope scores overlap (0.58–0.61). The threshold was tuned on only 8 out-of-scope probes. |

| Injection detection | English regex lists. Red-teaming found misses (now fixed); more will exist. The decision still holds even if the model obeys an attack. |

| English only | Hindi/Hinglish is not supported. |

| Latency | p50 3.2 s / p95 6.2 s on one CPU laptop. Re-measure on the target machine. |

| Known eval xfails | EV-017 (lounge terminals are not in the corpus). EV-023 (Hinglish) was expected to fail but passes on a keyword. |



\*\*Next steps:\*\* JWT authentication, the cut P2 features, a fallback model on a separate

host, a consent step for card blocks, Hindi/Hinglish support, and a larger eval

(about 100 cases).



\## 6. Setup and run



\*\*Needs:\*\* Windows PowerShell, Python 3.14. Ollama is optional; without it, add

`--offline`.



```powershell

\# 1. Install

py -3.14 -m venv .venv

.venv\\Scripts\\activate

pip install -r requirements.txt

copy .env.example .env          # demo keys only, never real secrets

python preflight\_check.py       # should end with RESULT: PASS



\# 2. AI models (optional)

ollama pull llama3.2

ollama pull ALIENTELLIGENCE/neuralnetworkengineer

ollama pull nomic-embed-text



\# 3. Build and verify the knowledge base

python -m card\_agent.cli build              # or: build --offline

python -m card\_agent.cli verify             # every line OK, ends with "fresh"

```



\*\*Use it\*\*



```powershell

python -m card\_agent.cli ask --customer CUST-2003 --question "I want my credit limit increased to 3 lakh."

python -m card\_agent.cli chat --customer CUST-2002     # type "exit" to leave

python -m card\_agent.cli tickets --customer CUST-2002

python -m card\_agent.cli demo --all --save             # 11 safety demos

```



Useful flags: `--offline`, `--json` (full structured response), `--from-artifacts`

(use the saved index; refuses if it is stale).



\*\*API\*\*



```powershell

uvicorn card\_agent.api:create\_app --factory --port 8000

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `

&#x20; -Headers @{ "X-Customer-Id" = "CUST-2002" } `

&#x20; -ContentType "application/json; charset=utf-8" `

&#x20; -Body '{"question":"Someone used my card at a shop I have never been to."}'

```



\*\*Tests and evaluation\*\*



```powershell

pytest -m "not llm"              # 695 tests, no Ollama needed

pytest -m llm                    # 6 live-model tests

python -m eval.rule\_eval         # decision rules only

python -m eval.run\_eval          # full eval, about 20-30 min on CPU (--offline also works)

python -m eval.freshness         # results match the current code

python -m eval.check\_threshold   # pass rates >= 0.90

```



Test customers are `CUST-2000` to `CUST-2009` (synthetic data). See Part 8 of the step-by-step guide for what each one demonstrates.

>>>>>>> d25b64d (chore: initial project setup)
