
import importlib.util
import logging
import subprocess
import sys
import time
from pathlib import Path

import modal

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

MODEL_ID = "t-tech/T-Decision-1-4B"
ADAPTER_REPO = "t-tech/T-Decision-1-27B"
ADAPTER_REVISION = "main"

MODEL_NAME = "T-Decision-1"
PORT = 30000

HF_CACHE = "/root/hf-cache"

# ---------------------------------------------------------
# Modal application
# ---------------------------------------------------------

app = modal.App("machinaone-tdecision-test")

hf_volume = modal.Volume.from_name(
    "tdecision-hf-cache",
    create_if_missing=True,
)

# ---------------------------------------------------------
# Container image
# ---------------------------------------------------------

image = (
    modal.Image.from_registry(
        "lmsysorg/sglang:v0.5.22-runtime"
    )
    .entrypoint([])
    .pip_install(
        "huggingface-hub==0.26.4",
        "httpx==0.28.0",
        "aiohttp==3.11.9",
        "transformers==4.51.3",
        "requests==2.32.4",
    )
    .env({
        "HF_HOME": HF_CACHE,
        "HF_HUB_CACHE": f"{HF_CACHE}/hub",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def wait_for_server(process, timeout=1200):

    import requests

    health_url = f"http://127.0.0.1:{PORT}/health"

    deadline = time.time() + timeout

    logging.info("Waiting for SGLang to become ready...")

    while time.time() < deadline:

        exit_code = process.poll()

        if exit_code is not None:
            raise RuntimeError(
                f"SGLang exited unexpectedly: {exit_code}"
            )

        try:
            response = requests.get(
                health_url,
                timeout=5,
            )

            if response.status_code == 200:
                logging.info("SGLang is ready")
                return

        except requests.RequestException:
            pass

        time.sleep(5)

    raise TimeoutError("SGLang startup timeout")


def load_decision_client():

    from huggingface_hub import hf_hub_download

    adapter_path = hf_hub_download(
        repo_id=ADAPTER_REPO,
        filename="src/tdecision_adapter.py",
        revision=ADAPTER_REVISION,
    )

    spec = importlib.util.spec_from_file_location(
        "tdecision_adapter",
        adapter_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load T-Decision adapter")

    module = importlib.util.module_from_spec(spec)
    sys.modules["tdecision_adapter"] = module
    spec.loader.exec_module(module)

    return module.TDecisionClient


def stop_process(process):

    if process is None:
        return

    if process.poll() is None:
        logging.info("Stopping SGLang")

        process.terminate()

        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def display_result(result):

    answers = result.get("answers") if isinstance(result, dict) else None

    if not isinstance(answers, dict):
        raise ValueError(
            f"Unexpected result shape: missing 'answers' dict: {result!r}"
        )

    action = answers.get("action")
    if not isinstance(action, dict):
        raise ValueError(
            f"Unexpected result shape: missing 'action' dict: {answers!r}"
        )

    selected = action.get("choice")
    probabilities = action.get("probabilities", {})
    if not isinstance(probabilities, dict):
        probabilities = {}
    selected_prob = probabilities.get(selected) if selected else None

    in_window = answers.get("in_window")
    within_window = in_window.get("noul") if isinstance(in_window, dict) else None

    evidence = answers.get("evidence")
    score = evidence.get("score") if isinstance(evidence, dict) else None

    print("\n" + "=" * 60)
    print("T-DECISION-1 RESULT")
    print("=" * 60)

    print(result)

    print("\nSelected action:", selected)
    print("Selected probability:", selected_prob)
    print("Return within window:", within_window)
    print("Evidence score:", score)

    print("\nTEST COMPLETED SUCCESSFULLY")


# ---------------------------------------------------------
# GPU test function
# ---------------------------------------------------------

@app.function(
    image=image,
    gpu="A10",
    cpu=4,
    memory=16384,
    volumes={
        HF_CACHE: hf_volume,
    },
    timeout=1800,
    max_containers=1,
    enable_memory_snapshot=False,
)
def run_test():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    process = None
    client = None

    try:

        logging.info("Starting T-Decision-1 test")
        logging.info("Model: %s", MODEL_ID)

        # ---------------------------------------------
        # Start SGLang
        # ---------------------------------------------

        command = [
            sys.executable,
            "-m",
            "sglang.launch_server",

            "--model-path",
            MODEL_ID,

            "--served-model-name",
            MODEL_NAME,

            "--host",
            "127.0.0.1",

            "--port",
            str(PORT),

            "--dtype",
            "bfloat16",

            "--context-length",
            "8192",

            "--mem-fraction-static",
            "0.80",

            "--disable-radix-cache",

            "--chunked-prefill-size",
            "-1",
        ]

        logging.info("Launching SGLang")

        process = subprocess.Popen(command)

        # ---------------------------------------------
        # Wait for model readiness
        # ---------------------------------------------

        wait_for_server(process)

        # Persist downloaded model files
        logging.info("Committing Hugging Face cache")
        hf_volume.commit()

        # ---------------------------------------------
        # Load official T-Decision adapter
        # ---------------------------------------------

        TDecisionClient = load_decision_client()

        client = TDecisionClient(
            url=f"http://127.0.0.1:{PORT}",
            backend="sglang",
        )

        # ---------------------------------------------
        # Sample decision request
        # ---------------------------------------------

        request = {
            "state": (
                "A customer returned an unopened item "
                "after 12 days. Returns are allowed "
                "for 30 days."
            ),

            "questions": {
                "action": {
                    "type": "choice",

                    "instructions": (
                        "Which action follows the return policy?"
                    ),

                    "criteria": {
                        "accept": "Accept the return",
                        "reject": "Reject the return",
                    },
                },

                "in_window": {
                    "type": "noul",

                    "instructions": (
                        "Is the return within the allowed "
                        "30-day return window?"
                    ),
                },

                "evidence": {
                    "type": "score",

                    "instructions": (
                        "How clearly does the context "
                        "support the return decision?"
                    ),

                    "criteria": [
                        "No support",
                        "Partial support",
                        "Explicit support",
                    ],
                },
            },
        }

        # ---------------------------------------------
        # Run inference
        # ---------------------------------------------

        logging.info("Sending decision request")

        result = client.decide(request)

        # ---------------------------------------------
        # Display result
        # ---------------------------------------------

        display_result(result)

        return result

    finally:

        if client is not None:
            client.close()

        stop_process(process)


# ---------------------------------------------------------
# Local entry point
# ---------------------------------------------------------

@app.local_entrypoint()
def main():

    print("Starting T-Decision-1 4B on Modal...")
    result = run_test.remote()

    print("\nRemote test completed.")
    print(result)
