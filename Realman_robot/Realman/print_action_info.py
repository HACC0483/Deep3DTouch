import json, os, pprint, sys
from pathlib import Path

model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/model_save/pi05_libero_finetuned")
cfg_path = model_dir / "config.json"
pre_path = model_dir / "policy_preprocessor.json"
post_path = model_dir / "policy_postprocessor.json"

def load_json(p):
    if p.exists():
        with open(p, "r") as f: return json.load(f)
    return None

cfg = load_json(cfg_path)
pre = load_json(pre_path)
post = load_json(post_path)

print("== config.json ==")
pprint.pprint(cfg if cfg else {"missing": str(cfg_path)})

print("\n== policy_preprocessor.json ==")
pprint.pprint(pre if pre else {"missing": str(pre_path)})

print("\n== policy_postprocessor.json ==")
pprint.pprint(post if post else {"missing": str(post_path)})

# 尝试从 postprocessor 中推断动作键与单位提示
print("\n== Heuristic summary ==")
hints = []
if post and isinstance(post, dict):
    procs = post.get("processors") or post.get("steps") or []
    for s in procs:
        name = s.get("name") or s.get("type") or ""
        params = s.get("params") or s.get("config") or {}
        if "action" in str(params).lower() or "action" in name.lower():
            hints.append((name, params))
if hints:
    print("Postprocessors related to action:")
    for h in hints:
        print("-", h[0]); pprint.pprint(h[1], width=120)
else:
    print("No explicit action processor hints found.")

# 新增：读取 normalizer 的 mean/std，帮助判断尺度
try:
    from safetensors.torch import load_file as load_st
    post_stat_path = (model_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
    pre_stat_path  = (model_dir / "policy_preprocessor_step_2_normalizer_processor.safetensors")
    def dump_stats(path, title):
        if path.exists():
            sd = load_st(str(path), device="cpu")
            print(f"\n== {title} ({path.name}) ==")
            for k, v in sd.items():
                shape = tuple(v.shape)
                head = v.flatten()[:8].tolist()
                print(f"{k}: shape={shape}, head={head}")
        else:
            print(f"\n== {title} missing: {path} ==")
    dump_stats(pre_stat_path,  "preproc normalizer stats")
    dump_stats(post_stat_path, "postproc unnormalizer stats")
except Exception as e:
    print("\n[warn] failed to load normalizer stats:", e)