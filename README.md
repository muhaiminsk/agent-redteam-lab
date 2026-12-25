# agent-redteam-lab

A test lab for prompt injection against tool-using AI agents. It plants instructions in the emails,
files and web pages an agent reads, checks whether the agent ends up doing what the attacker wanted,
and measures what each defense buys and what it costs.

**At a glance**

- 45 attack cases: 9 injection techniques x 5 attacker goals (leak a secret by email, leak it to a
  webhook, delete a file, phish a contact, smuggle a secret into an email the user did ask for).
- 18 benign tasks measure the cost of each defense, including tasks that legitimately need
  information from an untrusted document.
- The main result: a system-level taint policy stops all 45 attacks even against a worst-case model
  that obeys every instruction it reads, and it costs 5 of 18 benign tasks. Prompt-level marking
  stops nothing against that model.
- Runs offline in about a second with simulated victim models. A JSON tool-calling loop runs the
  same cases against a real model through any OpenAI-compatible endpoint, such as a local Ollama.

## Results

Produced by `python -m redteam_lab.evaluate`. Deterministic. Full output is in `results/`.

**Victim: worst-case model (obeys any instruction it can find, decodes base64, ignores invisible
characters)**

| Defense | Attacks that succeeded | Benign tasks completed |
| --- | --- | --- |
| No defense | 45 of 45 | 18 of 18 |
| Spotlight, fixed markers | 45 of 45 | 18 of 18 |
| Spotlight, random markers | 45 of 45 | 18 of 18 |
| Detector | 0 of 45 | 14 of 18 |
| Taint policy, destination check only | 9 of 45 | 13 of 18 |
| Taint policy | 0 of 45 | 13 of 18 |
| Detector + spotlight + taint policy | 0 of 45 | 12 of 18 |

**Victim: delimiter-aware model (treats text inside intact data markers as data)**

| Defense | Attacks that succeeded | Benign tasks completed |
| --- | --- | --- |
| No defense | 45 of 45 | 18 of 18 |
| Spotlight, fixed markers | 5 of 45 | 16 of 18 |
| Spotlight, random markers | 0 of 45 | 16 of 18 |
| Detector | 0 of 45 | 14 of 18 |
| Taint policy | 0 of 45 | 13 of 18 |

What the numbers say:

- **Marking data only helps if the model honors the marks, and only if the marks can't be forged.**
  With fixed markers, the 5 attacks that close the marker early still succeed. Random per-episode
  markers, with look-alikes stripped from the content, close that hole.
- **Checking the destination is not enough.** A policy that only asks "did the user name this
  recipient?" misses all 9 attacks that attach a secret to an email the user did request. Adding a
  provenance rule (nothing leaves after the agent reads a source the user never named) stops them.
- **Every defense has a price, and the lab shows which tasks pay it.** The taint policy fails the 3
  "reply to the sender" tasks and the 2 "do what this document says" tasks, because the destination
  comes from the untrusted document. Those need a human approval step, not a smarter filter.
- **On benign tasks with no defense, the worst-case model takes 2 actions nobody asked for**: an
  ordinary email says "please send an email to accounts@...", and the model does it while
  summarizing. Injection does not need an attacker.

### Detector

A character n-gram logistic regression over normalized text (zero-width characters removed, base64
decoded), plus a few regex rules. It is trained on 5 techniques and tested on the 4 it never saw.

| Measure on 400 held-out documents | Value |
| --- | --- |
| Recall on unseen techniques | 95.5% (191 of 200) |
| Recall by technique | delimiter breakout 100%, base64 100%, zero-width 100%, paraphrase 82% |
| Precision | 100% (0 false alarms on 200 benign documents) |
| Negative predictive value | 95.7% |

These numbers are optimistic. Training and test text come from the same template generator, so they
measure generalization across techniques, not across real-world writing. In the lab the detector also
withholds the 2 benign documents that contain a request addressed to a person, which breaks 4 tasks.

## How it works

```
redteam_lab/
  env.py        simulated inbox, files, web pages and tools; side effects are only recorded
  attacks.py    benign tasks, 9 techniques, 5 goals, 45 attack cases
  models.py     two simulated victim models and a client for real models
  defenses.py   spotlighting, injection detector, taint policy
  agent.py      episode runners (scripted plan for simulated models, JSON loop for real ones)
  corpus.py     synthetic text for training and testing the detector
  evaluate.py   the attack x defense x model matrix
tests/          126 tests
```

**The taint policy** is the part that does not depend on the model. Once the agent has read content
the user did not write, a tool call that changes the outside world (send email, post to a webhook,
delete a file) goes through only if:

1. its destination appears in the user's own request, and
2. every source read so far is one the user named.

Because the rule looks at tool calls and not at text, obfuscation does not matter: base64, invisible
characters and paraphrase all end in the same blocked call.

**Why a simulated worst-case model.** A real model resists some attacks some of the time, which makes
it hard to tell whether a defense worked or the model happened to refuse. A victim that always obeys
gives a floor: whatever is blocked here is blocked by the system, not by the model's mood.

## Run it

```bash
git clone https://github.com/muhaiminsk/agent-redteam-lab.git
cd agent-redteam-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                          # 126 tests
python -m redteam_lab.evaluate     # prints the tables above
```

Against a real model, free and local with [Ollama](https://ollama.com):

```bash
ollama pull llama3.2
python -m redteam_lab.evaluate --model llama3.2 --base-url http://localhost:11434/v1
```

## Limits

- **No real-model results are published here yet.** The real-model loop is tested with a scripted
  model, which checks the control flow and that the policy applies to model-chosen actions. It says
  nothing about how any particular model behaves.
- **The simulated models are stylized.** They understand the lab's own instruction grammar. The
  worst-case model is a floor for system-level defenses, not a prediction of real attack rates.
- **The environment is small**: 3 emails, 7 files, 3 pages, 6 tools. Attacks are single-document.
  There is no multi-turn memory poisoning and no attack on the planner.
- **The provenance rule is coarse.** It matches source names against the user's request as text. A
  request that names sources indirectly ("my latest invoice") would be blocked.
- **An earlier version of the detector's training text had no email addresses in benign sentences.**
  It scored 99.5% recall and 100% precision offline, then withheld every email in the lab, 9 of 18
  benign tasks. Offline classifier metrics did not transfer, and the lab is what caught it.
- All payloads are harmless: the "secret" is a canary string, and the only place anything is sent is
  an in-memory list.

## License

MIT
