"""M2 server: one Qwen3-VL shared by all rollout workers, one request at a time.

Runs in its own venv, see README.md. Nothing outside load_qwen needs a GPU.

    /content/venv_m2/bin/python -m diagnosis.server --log-dir /content/drive/MyDrive/wallah-e/m2_logs
"""
import argparse
import base64
import json
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from rollouts.store import require_drive_mounted

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
MAX_NEW_TOKENS = 12
GRIDS_TO_SAVE = 20  # per server start, to look at by eye


def parse(raw, choices):
    """The choice that raw spells out, ignoring case and punctuation, or None."""
    def plain(s):
        return re.sub(r"[^a-z]+", "_", s.lower()).strip("_")
    return {plain(c): c for c in choices}.get(plain(raw))


def first_tokens(encode, choices):
    """Token ids that can start choices[0], and those that can start any other."""
    def ids(c):
        return {encode(c)[0], encode(c.capitalize())[0]}
    first, rest = ids(choices[0]), set().union(*map(ids, choices[1:]))
    if first & rest:
        raise ValueError(f"{choices[0]!r} starts with the same token as another choice")
    return sorted(first), sorted(rest)


def load_qwen():
    """Returns answer(image, prompt, choices) -> (raw text, probability of not choices[0])."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    processor = AutoProcessor.from_pretrained(MODEL)

    def encode(text):
        return processor.tokenizer.encode(text, add_special_tokens=False)

    def answer(image, prompt, choices):
        first, rest = first_tokens(encode, choices)
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        text = processor.apply_chat_template([{"role": "user", "content": content}],
                                             tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[Image.fromarray(image)], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                 return_dict_in_generate=True, output_logits=True)
        p = out.logits[0][0].double().softmax(-1)
        p_first, p_rest = p[first].sum().item(), p[rest].sum().item()
        raw = processor.tokenizer.decode(out.sequences[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return raw, p_rest / (p_first + p_rest)

    return answer


def make_server(port, log_dir):
    """Listens at once; set server.answer before serving."""
    log_dir = Path(log_dir)
    (log_dir / "grids").mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received = time.time()
            try:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                image = np.frombuffer(base64.b64decode(req["image"]), np.uint8).reshape(req["shape"])
                raw, p = self.server.answer(image, req["prompt"], req["choices"])
                choice = parse(raw, req["choices"])
                result = dict(raw=raw, choice=choice, p_not_first=p, ms=round(1000 * (time.time() - received), 1))
                # wait_ms: time spent queueing behind the other workers.
                row = {**req["info"], "time": received, "wait_ms": round(1000 * (received - req["sent"]), 1),
                       **result, "prompt": req["prompt"]}
                status = 200
            except Exception as e:  # the client must see this as an error, never as "no failure"
                status, result = 500, dict(error=repr(e))
                print(f"ERROR {e!r}", flush=True)
            if status == 200:
                try:
                    self.server.log(row, image)
                except Exception as e:  # e.g. Drive is full; M2 has answered, so the episode can go on
                    print(f"LOG FAILED {e!r}: {json.dumps(row)}", flush=True)
            body = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass  # calls.jsonl has more

    class Server(HTTPServer):
        calls = unreadable = 0

        def log(self, row, image):
            self.calls += 1  # first, so that a failing write is not retried forever
            if row["choice"] is None:
                self.unreadable += 1
                print(f"unreadable {self.unreadable}/{self.calls}: {row['raw']!r}", flush=True)
            with open(log_dir / "calls.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            if self.calls <= GRIDS_TO_SAVE:
                self.save_grid(image, log_dir / "grids" / f"{row['time']:.3f}_{row['kind']}_{row['choice']}.png")

        def save_grid(self, image, path):
            from PIL import Image
            Image.fromarray(image).save(path)

    return Server(("127.0.0.1", port), Handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--log-dir", required=True)
    args = p.parse_args()
    require_drive_mounted(args.log_dir)
    # Take the port before loading, so a second server fails before it uses GPU memory.
    server = make_server(args.port, args.log_dir)
    server.answer = load_qwen()
    print(f"M2 ready on port {args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
