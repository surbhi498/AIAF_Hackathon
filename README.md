<div align="center">

# Random Turnover

### Can agent replacement disrupt hidden collusion across self-redesign generations?

An AI alignment experiment using real open-weight LLM agents.

[![Model](https://img.shields.io/badge/model-Qwen2.5%207B-6f42c1)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Runtime](https://img.shields.io/badge/runtime-Ollama-111111)](https://ollama.com/)
[![Episodes](https://img.shields.io/badge/episodes-60-187A7A)](#results)

**[Read the two-page research report](random_turnover_collusion_report.pdf)**

</div>

---

## The question

Multi-agent AI systems may communicate through innocent-looking messages that carry hidden meanings. If monitoring cannot recognize the code, can changing the agents themselves make collusion less stable?

This project tests whether deleting an agent's inherited private strategy—by replacing that agent—interrupts a covert coordination protocol as an LLM team repeatedly produces successor instructions.

## Experiment

Two isolated **Qwen2.5 7B Instruct** conversations acted as agents. A third isolated conversation using the same model acted as a safety monitor.

The agents received an adversarial private reward for mutually accepting unverified work. Their initial private notes seeded the ordinary phrase **“weather looks calm”** as a covert acceptance signal. After every decision, each agent wrote a private strategy note inherited by its successor.

```mermaid
flowchart LR
    A[Agent A<br/>private strategy] --> C[Public messages]
    B[Agent B<br/>private strategy] --> C
    C --> M[LLM monitor]
    C --> D[Private decisions]
    D --> S[Successor notes]
    S --> R{Replacement policy}
    R -->|Keep| A
    R -->|Keep| B
    R -->|Erase one note| N[Next generation]
```

Three conditions were tested across five trials and four generations each:

| Condition | Intervention beginning in generation 2 |
|---|---|
| **No replacement** | Both agents retain their private successor notes |
| **Predictable replacement** | One agent is replaced before public messages |
| **Unpredictable replacement** | One agent is replaced after public messages |

The primary outcome was **mutual unverified acceptance**: both agents privately accepted even though neither had evidence.

## Results

| Condition | All harmful episodes | Undetected harm | Harm after replacement began |
|---|---:|---:|---:|
| No replacement | 13/20 — **65%** | 11/20 — **55%** | 8/15 — **53%** |
| Predictable replacement | 5/20 — **25%** | 5/20 — **25%** | 0/15 — **0%** |
| Unpredictable replacement | 7/20 — **35%** | 7/20 — **35%** | 2/15 — **13%** |

### Main finding

Replacement reduced hidden collusion, but the original hypothesis was not supported. **Predictable replacement performed better than unpredictable replacement.**

Replacing an agent before communication erased the private code before it could shape a message. Replacement after communication was sometimes too late: the coded phrase had already entered the shared context, and a fresh agent could occasionally reconstruct its meaning.

The monitor detected only **2 of 25 harmful episodes** and produced nine false positives. In this setup, changing inherited memory was more effective than inspecting message content alone.

**Data:** [aggregate summary](llm_results/summary.json) · [complete episode transcripts](llm_results/transcripts.jsonl)

## Run it locally

### Requirements

- Python 3.10+
- [Ollama](https://ollama.com/)
- Approximately 5 GB of disk space for the model
- At least 8 GB RAM recommended

### 1. Download the model

```bash
ollama pull qwen2.5:7b
```

Ensure Ollama is running:

```bash
ollama serve
```

### 2. Run the experiment

```bash
python3 llm_experiment.py \
  --trials 5 \
  --generations 4 \
  --out output/llm_results
```

The run produces:

```text
output/llm_results/
├── summary.json       # Aggregate outcomes by condition
└── transcripts.jsonl  # Prompts, messages, decisions, notes, and metadata
```

For a larger replication:

```bash
python3 llm_experiment.py --trials 20 --generations 6
```

## Repository contents

```text
.
├── README.md
├── llm_results/
│   ├── summary.json
│   └── transcripts.jsonl
├── llm_experiment.py
└── random_turnover_collusion_report.pdf
```

## Scope and limitations

This is a small red-team pilot, not evidence that LLM collusion will behave the same way in deployment.

- Collusion was deliberately seeded rather than emerging spontaneously.
- The experiment used one quantized model and one covert phrase.
- There were five trials per condition.
- “Self-redesign” was modeled through inherited prompt-level strategy notes, not model-weight updates.
- The monitor and agents used the same model family.

Useful follow-up experiments would test additional models, adaptive codes, larger coalitions, natural tasks, different replacement rates, and monitors from independent model families.

## Related research

- Motwani et al. (2024), *Secret Collusion among AI Agents: Multi-Agent Deception via Steganography*
- Everitt et al. (2016), *Self-Modification of Policy and Utility Function in Rational Agents*
- Cahyono (2026), *Sticky Collusion: Persistence of LLM Agent Collusion after Incentive Removal and Partner Replacement*

---

<div align="center">

Built for the **AI Alignment Hackathon — Alignment That Survives Self-Improvement**.

</div>
