import os
import subprocess

VQ_PTH = "output/vq/2025-10-29-18-50-51_vq_272/net_last.pth"
TRANS_PTH = "output/t2m/2025-10-30-19-32-35_trans_name/net_last.pth"

OUT_DIR = "./output/gait_motions"

# IMPORTANT: your generate.py hardcodes pred_pose_all to (b, 196, 272)
# So never request more than 196 frames.
MAX_LEN = 196
LENGTH = 196  # safe default

PROMPTS = [
    "the person walks forward.",
    "the person walks quickly forward.",
    "the person jogs forward.",
    "the person walks forward and turns around.",
    "the person walks forward, stops, then walks again."
]

os.makedirs(OUT_DIR, exist_ok=True)

for i, text in enumerate(PROMPTS):
    print(f"\n=== Generating motion {i}: '{text}' (length={LENGTH}) ===")

    cmd = [
        "python", "generate.py",
        "--resume-pth", VQ_PTH,
        "--resume-trans", TRANS_PTH,
        "--text", text,
        "--length", str(min(LENGTH, MAX_LEN)),
    ]
    subprocess.run(cmd, check=True)

    # MMM naming matches your generate.py:
    # file_name = '_'.join(text.split(' '))+'_'+str(length)
    file_name = "_".join(text.split(" ")) + "_" + str(min(LENGTH, MAX_LEN))
    src = f"./output/{file_name}_272.npy"

    sanitized = text.replace(" ", "_").replace(".", "").replace(",", "")
    dst = f"{OUT_DIR}/base_motion_{i:02d}_{sanitized}.npy"

    if os.path.exists(src):
        os.rename(src, dst)
        print(f"Saved → {dst}")
    else:
        print(f"WARNING: expected output not found:\n  {src}")

print("\n✅ Done. Base gait motions generated.")
