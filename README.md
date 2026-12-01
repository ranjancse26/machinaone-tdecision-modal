## Introduction

T-Decision-1 is a decision-making language model that evaluates structured decision requests and returns typed answers (choice, noul, score). This project runs T-Decision-1 on Modal, a serverless cloud platform, using SGLang as the high-performance inference engine.

The Modal app deploys an SGLang server on an A10 GPU serving `t-tech/T-Decision-1-4B`, then loads the official `T-DecisionClient` adapter from `t-tech/T-Decision-1-27B` to submit a sample decision request. This demonstrates how to run structured decision inference in the cloud with persistent Hugging Face model caching via Modal Volumes.

## What is T-Decision-1?

T-Decision-1 is an open-weight AI decision-making model developed by T-Tech. Unlike traditional LLMs such as GPT, Claude or Llama, which generally generate text, T-Decision-1 is specifically designed to select the best answer from a set of options supplied by your application.

Think of it as an AI classification and decision engine that returns both the selected answer and probabilities for the available choices.

It is particularly useful when you need an AI model to make structured, repeatable decisions rather than generate long natural-language responses.

Official release: https://huggingface.co/blog/t-tech/t-decision-1

## About T-Tech

T-Decision-1 was researched and developed by **T-Tech**, an AI & ML company focused on scientific research and applied machine learning.

- **Company:** T-Tech
- **Website:** https://t-tech.dev
- **Hugging Face:** https://huggingface.co/t-tech

**AI & ML interests:**
- Scientific research
- Natural language processing: speech analytics, search engines, dialogue systems
- A family of LLMs
- Speech technologies
- Fraud prevention technologies
- Computer vision
- Recommender systems
- Time series analysis

## Architecture
![Modal setup](./asset/Highlevel-Architecture.png)

> **Note:** This test program is designed to run remotely on Modal. The `run_test` function is decorated with `@app.function` and executes on Modal's cloud GPUs via `run_test.remote()` - it is not intended to run locally. You need a Modal account to use it. Set one up at https://modal.com/ and run `modal setup` to authenticate before running `modal run tdecision_test.py`.

## Use Cases

- **Return policy decisions** - Determine the correct return action (e.g. accept, reject, partial), whether the return is within the return window, and assign an evidence score to a customer's return request.
- **Order triage** - Route incoming orders to fulfillment, review, or cancellation queues based on structured decision inputs.
- **Support ticket routing** - Classify tickets by action type, flag priority eligibility, and score supporting evidence.
- **Eligibility checks** - Evaluate structured qualification requests (promotions, discounts, warranties) returning a typed choice, boolean flag, and confidence score.
- **Policy enforcement** - Apply business rules to structured inputs where outputs must be typed (choice, noul, score) for downstream programmatic handling.

## Real-world applications

Here are some interesting applications for an AI API business.

### Recruitment Intelligence
- Candidate-job fit classification
- Resume screening decisions
- Skill category assignment
- Interview recommendation

### Customer Support Intelligence
- Ticket classification
- Priority assignment
- Escalation decisions
- Human-agent routing

### Financial Intelligence
- Transaction risk classification
- Fraud review prioritization
- Application eligibility screening
- Compliance routing

### Legal Intelligence
- Contract clause classification
- Obligation categorization
- Risk-level assignment
- Review escalation

### Enterprise IT Intelligence
- Incident classification
- Severity assessment
- Support team assignment
- SLA breach prediction

## What this does

Launches an SGLang inference server on an A10 GPU serving `t-tech/T-Decision-1-4B`, loads the official `T-DecisionClient` adapter from `t-tech/T-Decision-1-27B`, and runs a sample return-policy decision request to demonstrate structured decision outputs (choice, noul, score).

## Example Output

Running `modal run tdecision_test.py` prints the structured decision answers. Below is a sample response for the default return-policy request:

```json
{
  "model": "T-Decision-1",
  "answers": {
    "action": {
      "type": "choice",
      "x_label_mass": 0.13662553462530916,
      "choice": "accept",
      "probabilities": {
        "accept": 0.999900944005407,
        "reject": 0.00009905599459295948
      },
      "confidence": 0.9998018880108139
    },
    "in_window": {
      "type": "noul",
      "x_label_mass": 0.03764680565455021,
      "noul": 0.9992985915451893
    },
    "evidence": {
      "type": "score",
      "x_label_mass": 0.011062170062589144,
      "score": 1.9903665078846429,
      "probabilities": {
        "0": 0.0020878168861223905,
        "1": 0.0054578583431121935,
        "2": 0.9924543247707653
      },
      "legend": {
        "0": "No support",
        "1": "Partial support",
        "2": "Explicit support"
      },
      "confidence": 0.9855497618269645
    }
  },
  "usage": {
    "input_tokens": 248,
    "output_tokens": 0
  }
}
```

Interpretation of this sample:
- **action** (`choice`): `accept` with ~99.99% probability — the model accepts the return.
- **in_window** (`noul`): `0.9993` — the return is within the allowed 30-day window.
- **evidence** (`score`): `1.99` mapped to "Explicit support" via the `legend` — strong evidence supports the return decision.

## Testing / Getting Started

This project is intended for testing and hands-on experimentation only. It is not suitable for production use.

### Steps

1. **Set up a Modal account** - Create an account at [modal.com](https://modal.com/) and run `modal setup` to authenticate.

   ![Modal setup](./asset/modal-setup.png)
2. **Create a virtual environment** - Python 3.10+ is required.
   - Windows PowerShell:
     ```powershell
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - Mac OS / Linux:
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
4. **Run the Modal app**:
   ```powershell
   modal run tdecision_test.py
   ```
5. **Review the output** - The app prints the structured decision answers: selected action, return-within-window flag, and evidence score.

   ![Decision model output](./asset/decision-model-output.png)

### Production warning

- Runs on a single A10 GPU via Modal with no load balancing, retries, or authentication.
- Model caching uses a named Modal Volume but is not replicated or backed up for production durability.
- No input validation, rate limiting, or observability is implemented.
- Use this only for local testing and prototyping; do not deploy to production environments.

## Prerequisites

- [Modal](https://modal.com/) account with `modal setup` completed
- Python 3.10+

## Setup

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
modal setup
```

### Mac OS / Linux

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
modal setup
```

## Run

```powershell
modal run tdecision_test.py
```

## Project files

- `tdecision_test.py` - Modal app that starts SGLang, loads the T-Decision adapter, and runs a decision request
- `requirements.txt` - Local Python dependencies (modal, requests, huggingface-hub, httpx, aiohttp, transformers)
- `.gitignore` - Excludes `.venv/`, `__pycache__/`, `*.pyc`, `.env`

## How it works

`tdecision_test.py` runs end-to-end structured decision inference on Modal:

1. **Configuration** - Sets `MODEL_ID`, `ADAPTER_REPO`, `MODEL_NAME`, `PORT`, and `HF_CACHE`. Creates the Modal app `machinaone-tdecision-test` and a named Volume `tdecision-hf-cache` for persistent Hugging Face model caching.
2. **Container image** - Builds on `lmsysorg/sglang:latest-runtime`, installs `huggingface-hub`, `httpx`, `aiohttp`, `transformers`, and `requests`, and sets `HF_HOME`/`HF_HUB_CACHE` env vars.
3. **`run_test` Modal function** - Runs on an A10 GPU with 4 CPU, 16 GiB memory, and the HF Volume mounted. Starts the SGLang server (`sglang.launch_server`) serving `t-tech/T-Decision-1-4B` at `127.0.0.1:30000` (bfloat16, context length 8192), waits for readiness via `/health`, commits the downloaded model cache to the Volume, then loads `t-tech/T-Decision-1-27B`'s `TDecisionClient` adapter.
4. **Decision request** - Constructs a sample return-policy request with three questions: `action` (choice), `in_window` (noul), `evidence` (score).
5. **Inference** - Sends the request via `client.decide(request)` and prints the answers: selected action, return-within-window flag, and evidence score.
6. **Cleanup** - Closes the client and stops the SGLang process in a `finally` block.
7. **Entry point** - `main()` invokes `run_test.remote()` to execute on Modal and prints the result.

## FAQ

### What is the difference between MODEL_ID and ADAPTER_REPO?

- **`MODEL_ID = "t-tech/T-Decision-1-4B"`** - This is the actual model being served by SGLang on the A10 GPU. It's the 4B-parameter model that performs inference at `127.0.0.1:30000` and generates text responses.
- **`ADAPTER_REPO = "t-tech/T-Decision-1-27B"`** - This is **not** a model being loaded into memory. It's a Hugging Face repository that contains the official `TDecisionClient` adapter code (`src/tdecision_adapter.py`). The code downloads this adapter as a Python module, imports it, and instantiates `TDecisionClient` to wrap the SGLang HTTP API with structured `decide(request)` calls.

In short: the **4B** model runs inference on the GPU; the **27B** repo holds the client adapter code downloaded as code, not as a model.

### What are the output types (choice, noul, score)?

- **choice** - A categorical selection (e.g. `accept` / `reject`), with per-option probabilities.
- **noul** - A boolean-like flag (e.g. whether a return is within the allowed window).
- **score** - A ranked evidence score (e.g. `No support` / `Partial support` / `Explicit support`).

### Why only a single A10 GPU?

The `run_test` function is configured with `max_containers=1` and runs on one A10 GPU. There is no load balancing, autoscaling, or multi-GPU distribution. This is intentional for testing/prototyping only - see the Production warning for why this is not suitable for production.

### Why is Hugging Face model caching used?

A Modal Volume (`tdecision-hf-cache`) persists the downloaded model weights across runs so the 4B model doesn't need to be re-downloaded every time you invoke `modal run tdecision_test.py`. The cache is committed after download via `hf_volume.commit()`.

### Why bfloat16 and context length 8192?

The SGLang server is launched with `--dtype bfloat16` (memory-efficient inference on A10) and `--context-length 8192` (sufficient for the structured decision prompts used in this demo).

### How do I use my own decision request instead of the sample?

Edit the `request` dictionary in `tdecision_test.py:235`. Replace `state` with your own context and update `questions` with the fields you need, each specifying `"type"` as `choice`, `noul`, or `score`, along with `instructions` and optional `criteria`. Then re-run `modal run tdecision_test.py`.

### Can I run this locally instead of on Modal?

No - this project is built specifically for Modal. The `run_test` function is decorated with `@app.function` and the entry point uses `run_test.remote()`. To run locally you would need to refactor the code to launch SGLang and the `TDecisionClient` outside of Modal.

### What Python dependencies are required?

See `requirements.txt`: `modal`, `requests`, `huggingface-hub`, `httpx`, `aiohttp`, and `transformers`. The container image also installs these plus SGLang (from the base `lmsysorg/sglang:latest-runtime` image).

### How is the SGLang process cleaned up?

The `run_test` function stops the SGLang subprocess in a `finally` block via `stop_process(process)`, which calls `process.terminate()` followed by `process.kill()` if needed. The `TDecisionClient` is also closed via `client.close()`.

### What is SGLang and why is it used?

SGLang is a high-performance inference engine for large language models. This project uses `sglang.launch_server` to serve the 4B model on an A10 GPU with bfloat16 precision, providing an HTTP endpoint at `127.0.0.1:30000` that the `TDecisionClient` calls via `decide(request)`.

### Do I need Hugging Face authentication?

No, not for this demo. Both `t-tech/T-Decision-1-4B` and `t-tech/T-Decision-1-27B` are public repositories, so `hf_hub_download` and SGLang can fetch them without a token. If you switch to private models, run `huggingface-cli login` or set the `HF_TOKEN` environment variable.

### How do I clear or refresh the Hugging Face model cache?

The cache is stored in a named Modal Volume (`tdecision-hf-cache`) mounted at `/root/hf-cache`. To clear it, delete the volume via the Modal dashboard or CLI (`modal volume delete tdecision-hf-cache`), then re-run the app to re-download the model.

### What should I do if the SGLang server fails to start?

Check the Modal function logs for startup errors. Common causes include insufficient GPU memory, network issues downloading the model, or the `/health` endpoint not responding within the 1200-second timeout. The `wait_for_server` helper polls `/health` every 5 seconds and raises a `TimeoutError` if the server doesn't become ready.

## Resources

- [T-Decision-1 blog post](https://huggingface.co/blog/t-tech/t-decision-1?utm_source=chatgpt.com)
- [t-tech T-Decision-1 model collection](https://huggingface.co/collections/t-tech/t-decision-1)
