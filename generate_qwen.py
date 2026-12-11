import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
OPTIONS = {
    "num_ctx": 32768,
    "num_predict": 24576,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
}


def main():
    parser = argparse.ArgumentParser(description="Generate Qwen policies for one replay setup.")
    parser.add_argument("setup", choices=("pooled", "nodes"))
    setup = parser.parse_args().setup
    prompt = (ROOT / "prompts" / f"{setup}.md").read_text(encoding="utf-8-sig")
    attempts = ROOT / "experiments" / setup / "generated/qwen"
    for seed in range(1, 6):
        output = attempts / f"{seed:02}" / "response.txt"
        if output.exists():
            print(f"Skipping {seed:02}: response.txt already exists.", flush=True)
            continue

        payload = {
            "model": "qwen3:14b",
            "messages": [{"role": "user", "content": prompt}],
            "think": True,
            "stream": False,
            "options": {**OPTIONS, "seed": seed},
        }
        request = Request(
            "http://localhost:11434/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        print(f"Generating attempt {seed:02} ...", flush=True)
        with urlopen(request) as response:
            result = json.load(response)

        answer = result["message"]["content"]
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="") as destination:
            destination.write(answer)
        print(f"Saved {output.relative_to(ROOT)}", flush=True)
        if result.get("done_reason") == "length":
            print("Output limit reached; keep this attempt.", flush=True)
        if not answer.strip():
            print("No final answer; the empty response still counts as an attempt.", flush=True)


if __name__ == "__main__":
    main()
