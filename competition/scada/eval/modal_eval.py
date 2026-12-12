"""How the reported numbers were measured: eval_scada_jev.py on one Modal RTX PRO 6000 with the public Halo 1.3.0 image, for the
base model and for the adapter, several seeds. Each run writes its JSON (the files of competition/scada/results/).
    modal deploy competition/scada/eval/modal_eval.py
    modal.Function.from_name('halo-scada-eval', 'evaluate').spawn([(name, model, data, seed), ...])"""
import hashlib
import os
import subprocess
import time

import modal

app = modal.App("halo-scada-eval")
HERE = os.path.dirname(os.path.abspath(__file__))
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"})
    .add_local_file(os.path.join(HERE, "eval_scada_jev.py"), "/opt/scada/eval_scada_jev.py")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="RTX-PRO-6000", volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600)
def evaluate(jobs: list) -> dict:
    res = {}
    for name, model, data, seed in jobs:
        t0 = time.time()
        p = subprocess.run(["python", "/opt/scada/eval_scada_jev.py", "--data", data, "--model", model, "--seed", str(seed),
                            "--out", f"/mnt/halo/logs/{name}.json", "--answers", f"/mnt/halo/logs/{name}_answers.jsonl"], capture_output=True, text=True)
        volume.commit()
        res[name] = {"code": p.returncode, "seconds": round(time.time() - t0),
                     "script_sha256": hashlib.sha256(open("/opt/scada/eval_scada_jev.py", "rb").read()).hexdigest(),
                     "output": p.stdout[-1500:] if p.returncode == 0 else p.stderr[-2500:]}
    return res
