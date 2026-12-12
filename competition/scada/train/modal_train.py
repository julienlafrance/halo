"""How the submitted adapter was trained: the Halo recipe on one Modal RTX PRO 6000, with the public Halo 1.3.0 image (its own Halo
code, SDPA attention), then the eval on the development rows. The data and the checkpoints live on a Modal Volume.
    modal deploy competition/scada/train/modal_train.py
    modal.Function.from_name('halo-scada-train', 'train').spawn(seed=2, data='/mnt/halo/data/train.jsonl', max_steps=2000)"""
import glob
import os
import subprocess
import time

import modal
import yaml

app = modal.App("halo-scada-train")
HERE = os.path.dirname(os.path.abspath(__file__))
RECIPE = os.path.join(HERE, "../../../examples/sft/qwen3_5/qwen3.5-4b-scada-jev-lora.yaml")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1",
          "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp",
          "HALO_DATA_ROOT": "/mnt/halo", "HALO_IN_CONTAINER": "1", "HALO_SCRATCH": "/mnt/halo"})
    .add_local_file(RECIPE, "/opt/scada/recipe.yaml")
    .add_local_file(os.path.join(HERE, "../eval/eval_scada_jev.py"), "/opt/scada/eval_scada_jev.py")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="RTX-PRO-6000", volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=8 * 3600)
def train(seed: int, data: str, max_steps: int = 2000, dev: str = "") -> dict:
    for d in ("hf", "tmp", "checkpoints", "logs"):
        os.makedirs(f"/mnt/halo/{d}", exist_ok=True)
    out = f"/mnt/halo/checkpoints/scada-g{seed}-{max_steps}steps"
    cfg = yaml.safe_load(open("/opt/scada/recipe.yaml"))
    cfg.update(dataset=[data], output_dir=out, seed=seed, max_steps=max_steps, save_strategy="steps", save_steps=1000, save_total_limit=10)
    path = f"/mnt/halo/tmp/scada-g{seed}.yaml"
    yaml.safe_dump(cfg, open(path, "w"))
    t0 = time.time()
    p = subprocess.run(["python", "scripts/training/sft.py", path, "--attn_implementation=sdpa"], cwd="/workspace", capture_output=True, text=True)
    open(f"/mnt/halo/logs/scada-g{seed}.log", "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    volume.commit()
    res = {"code": p.returncode, "seconds": round(time.time() - t0), "output": out}
    if p.returncode:
        return res | {"error": p.stderr[-3000:]}
    res["adapter"] = sorted(glob.glob(f"{out}/checkpoint-*"), key=lambda x: int(x.rsplit("-", 1)[1]))[-1]
    if dev:
        q = subprocess.run(["python", "/opt/scada/eval_scada_jev.py", "--data", dev, "--model", res["adapter"], "--out", f"/mnt/halo/logs/eval_dev_g{seed}.json"],
                           capture_output=True, text=True)
        volume.commit()
        res["eval_dev"] = q.stdout[-2000:] if q.returncode == 0 else q.stderr[-2000:]
    return res
