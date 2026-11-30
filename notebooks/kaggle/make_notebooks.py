"""Generate the Kaggle notebooks of the findit2 synthesis pipeline (edit here, then re-run).

    python notebooks/kaggle/make_notebooks.py

Design rule: every pipeline script runs inside a pinned Python 3.10 venv under /tmp
(scripts/setup_kaggle_venv.sh, scripts/setup_anytext.sh). The Kaggle kernel's own Python
(3.13 / numpy 2 / Pillow 13 as of 11/2026, changes without notice) only clones the repo and
displays images, so Kaggle image updates cannot break the pipeline.
Code cells are labelled "# NB<n>-<k>" so errors can be reported by label.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def build(n, cells, gpu):
    out, k = [], 0
    for kind, src in cells:
        if kind == "md":
            out.append(md(src))
            continue
        k += 1
        body = f"# NB{n}-{k}\n" + src.strip("\n")
        out.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                    "source": body.splitlines(keepends=True)})
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": True}}
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": out}


CLONE = r'''
# Clone the repo into /tmp (NOT /kaggle/working: notebook output must not contain the repo or a token)
import os, subprocess
REPO, BRANCH, DEST = "ductdadamn/DIFDL", "feat/data", "/tmp/DIFDL"
token = None
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")   # only needed if the repo is private
except Exception:
    pass
public_url = f"https://github.com/{REPO}.git"
url = f"https://x-access-token:{token}@github.com/{REPO}.git" if token else public_url
if not os.path.exists(DEST):
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, url, DEST], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("git clone failed: " + r.stderr.replace(token or "<no-token>", "***"))
    subprocess.run(["git", "-C", DEST, "remote", "set-url", "origin", public_url], check=True)
else:
    subprocess.run(["git", "-C", DEST, "pull", "-q"], check=False)
print(subprocess.run(["git", "-C", DEST, "log", "-1", "--oneline"], capture_output=True, text=True).stdout)
%cd /tmp/DIFDL
'''

FIND_PREP = r'''
# Locate the output of notebook 01 (Add Input -> Your Work -> 01_prep_findit2)
from pathlib import Path
hits = sorted(Path("/kaggle/input").rglob("manifest_{gen}.jsonl"))
assert len(hits) == 1, f"expected exactly one manifest_{gen}.jsonl under /kaggle/input, got {{hits}}"
MAN = str(hits[0]); OUT = "/kaggle/working/data_synth"
print("manifest:", MAN)
'''

SHOW = r'''
from IPython.display import Image, display
import json
display(Image(filename=f"{{OUT}}/qa/{gen}_contact_sheet.png", width=900))
print(json.dumps(json.load(open(f"{{OUT}}/qa/{gen}_report.json"))["hard_failure_counts"], indent=2))
'''

FONT = r'''
# AnyText only needs *a* TTF at font/Arial_Unicode.ttf; DejaVuSans (bundled with matplotlib) covers Latin + digits
import matplotlib, shutil
from pathlib import Path
src = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
dst = Path("/tmp/DIFDL/third_party/AnyText/font/Arial_Unicode.ttf"); dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(src, dst); print("font ->", dst)
os.environ["MODELSCOPE_CACHE"] = "/tmp/ms"; os.environ["HF_HOME"] = "/tmp/hf"
PY = "/tmp/DIFDL/.venv_anytext/bin/python"
'''

# ------------------------------------------------------------------ 00 doctor (GPU)
NB0 = build(0, [
    ("md", '''
# 00 — Doctor: kiểm tra Kaggle làm được gì TRƯỚC khi chạy 01/02/03
**Settings:** Accelerator = **GPU T4**, Internet = On, Add Input = dataset findit2.
Mỗi cell in `[PASS]/[FAIL] ...` và một dòng `SUMMARY`; một check lỗi không chặn các check khác.
**Gửi lại:** chỉ cần các dòng `SUMMARY` + `FAIL` (cell cuối gom sẵn). Kết quả cũng lưu ở `/kaggle/working/doctor/*.json`.
Thời gian: ~25–40 phút (dựng 4 venv). Venv nằm trong `/tmp`, nên chỉ dùng lại được trong cùng session.
'''),
    ("code", CLONE),
    ("md", "## 1. Phần cứng, ổ đĩa, mạng tới từng nguồn tải, dataset (Python của Kaggle)"),
    ("code", '''
!python scripts/kaggle_doctor.py --stage env
'''),
    ("md", "## 2. Venv OCR (paddle) + chạy OCR trên 1 hóa đơn thật"),
    ("code", '''
os.environ["PADDLE_PDX_CACHE_HOME"] = "/tmp/paddlex"
!bash scripts/setup_kaggle_venv.sh ocr
!/tmp/venv_ocr/bin/python scripts/kaggle_doctor.py --stage ocr
'''),
    ("md", "## 3. Venv LaMa + inpaint 1 hóa đơn trên GPU"),
    ("code", '''
os.environ["TORCH_HOME"] = "/tmp/torch"
!bash scripts/setup_kaggle_venv.sh lama
!/tmp/venv_lama/bin/python scripts/kaggle_doctor.py --stage lama
'''),
    ("md", "## 4. Env AnyText (~10–15 phút) + tải trọng số (~7.5GB) + kiểm tra"),
    ("code", '''
!bash scripts/setup_anytext.sh 2>&1 | tail -n 5
'''),
    ("code", FONT),
    ("code", """
# Weights + ms_wrapper.py (~7.5GB): ModelScope (retry/back-off) -> HuggingFace mirror fallback. Skipped if a
# complete copy is already in /tmp/anytext_model or under /kaggle/input (e.g. a private Dataset of the model dir).
!bash scripts/download_anytext_model.sh /tmp/anytext_model
"""),
    ("code", '''
!{PY} scripts/kaggle_doctor.py --stage anytext
'''),
    ("md", "## 5. Load AnyText và thử sửa 1 ảnh — kiểm tra luôn chiều `draw_pos` (inside >> outside)"),
    ("code", '''
!{PY} scripts/kaggle_doctor.py --stage anytext --full
'''),
    ("md", '''
## 5b. AnyText từ bản model trong `/kaggle/input` (thư mục chỉ đọc)
Cần Add Input notebook/dataset chứa `anytext_model/` (bản đã Save Version). Cell này load model **từ `/kaggle/input`**
và sửa 1 ảnh: `model dir writable?` phải báo READ-ONLY, và cả 3 check sau đều PASS ⇒ notebook 03 dùng được bản input.
Không có input → cell tự bỏ qua.
'''),
    ("code", '''
import glob
if glob.glob("/kaggle/input/**/ms_wrapper.py", recursive=True):
    !{PY} scripts/kaggle_doctor.py --stage anytext --full --model input --label _input
else:
    print("no AnyText model under /kaggle/input -> skip (Add Input the saved anytext_model notebook to run this test)")
'''),
    ("md", """
## 5c. Venv SD-1.5 Inpainting + tải model ghim (~2 GB fp16) + sửa 1 mảnh
Kiểm tra: UNet 9 kênh (bản inpainting), ngoài mask **bit-exact** sau khi ghép (feather vào trong), tốc độ s/ảnh để ước ETA.
"""),
    ("code", '''
os.environ["HF_HOME"] = "/tmp/hf"
!bash scripts/setup_kaggle_venv.sh sd15
!/tmp/venv_sd15/bin/python scripts/kaggle_doctor.py --stage sd15
'''),
    ("md", "## 6. Tóm tắt để gửi lại"),
    ("code", '''
import json, glob
for f in sorted(glob.glob("/kaggle/working/doctor/*.json")):
    res = json.load(open(f)); fails = [r for r in res if not r["ok"]]
    print(f"{f.split('/')[-1]}: {len(res) - len(fails)} PASS / {len(fails)} FAIL")
    for r in fails:
        print("   FAIL", r["check"], "->", r["detail"][:500])
'''),
], gpu=True)

# ------------------------------------------------------------------ 01 prep (GPU, CPU fallback)
NB1 = build(1, [
    ("md", '''
# 01 — Chia split & chọn vùng sửa trên findit2 (GPU T4 cho OCR)
**Settings:** Accelerator = **GPU T4**, Internet = On, Add Input = dataset findit2.
OCR chạy GPU (`paddlepaddle-gpu 3.0.0`); nếu không có GPU hoặc bản GPU lỗi thì NB1-2 tự cài bản CPU (chậm hơn nhiều, vẫn đúng kết quả).
Mọi script chạy trong venv Python 3.10 ghim phiên bản (`/tmp/venv_ocr`) → không phụ thuộc Python/numpy của Kaggle.
Output (`/kaggle/working/data_synth`): `splits/`, `ocr_cache/`, `manifest_*.jsonl`, `selection_stats.json`.
Bị ngắt → *Run All* lại (OCR cache được dùng lại). Xong → **Save Version (Save & Run All)**.
'''),
    ("code", CLONE),
    ("code", '''
# Pinned OCR venv: paddlepaddle-gpu 3.0.0 if a GPU is visible (else CPU build) + paddleocr 3.0.x
# (~5-10 min first time: the GPU wheel + CUDA libs are ~3 GB). Last lines must show device=gpu.
!bash scripts/setup_kaggle_venv.sh ocr
PY = "/tmp/venv_ocr/bin/python"
os.environ["PADDLE_PDX_CACHE_HOME"] = "/tmp/paddlex"
'''),
    ("md", "## 1. Chia split theo ID hóa đơn (ID trùng giữa các split → giữ ở split sớm nhất, in `[CONFLICT]`)"),
    ("code", '''
!{PY} scripts/split_findit2_ids.py --findit2-root auto --tsroie-root auto --out /kaggle/working/data_synth/splits
'''),
    ("md", "## 2. Smoke test OCR trên 2 hóa đơn (in số dòng, thời gian, chiều cao chữ trung vị)"),
    ("code", '''
!{PY} scripts/select_edit_regions.py --findit2-root auto --splits-dir /kaggle/working/data_synth/splits --ocr-test 2
'''),
    ("md", "## 3. OCR toàn bộ (~825 hóa đơn) & chọn vùng sửa — in `s/receipt` + ETA mỗi 25 hóa đơn; hóa đơn đã có trong `ocr_cache/` được bỏ qua"),
    ("code", '''
!{PY} scripts/select_edit_regions.py --findit2-root auto \\
    --splits-dir /kaggle/working/data_synth/splits --ocr-cache /kaggle/working/data_synth/ocr_cache \\
    --ocr-source paddle --out /kaggle/working/data_synth
'''),
    ("code", '''
!head -c 600 /kaggle/working/data_synth/manifest_anytext.jsonl; echo; wc -l /kaggle/working/data_synth/manifest_*.jsonl
'''),
], gpu=True)

# ------------------------------------------------------------------ 02 LaMa (GPU)
NB2 = build(2, [
    ("md", '''
# 02 — Sinh LaMa Removal (Seen AI) trên findit2 (GPU T4)
**Settings:** Accelerator = GPU T4, Internet = On. Add Input: dataset findit2 + output notebook **01_prep_findit2**.
Venv ghim `/tmp/venv_lama` (torch 2.3.0+cu121, simple-lama 0.1.2) — giống env chính của dự án.
Output: `/kaggle/working/data_synth/lama/{train,val,test}/{images,masks,pristine}/` + `qa/`. Chạy lại được (bỏ qua mẫu đã có).
'''),
    ("code", CLONE),
    ("code", '''
# Pinned LaMa venv (~3-5 min first time: downloads torch cu121)
!bash scripts/setup_kaggle_venv.sh lama
PY = "/tmp/venv_lama/bin/python"
os.environ["TORCH_HOME"] = "/tmp/torch"   # big-lama.pt (~200MB) is downloaded here on first use
'''),
    ("code", FIND_PREP.format(gen="lama")),
    ("md", "## Smoke test 10 mẫu → QA → xem contact sheet"),
    ("code", '''
!{PY} scripts/gen_lama_findit2.py --findit2-root auto --manifest {MAN} --out {OUT} --limit 10
!{PY} scripts/qa_synth.py --gen lama --out {OUT} --manifest {MAN} --sheet-n 10
'''),
    ("code", SHOW.format(gen="lama")),
    ("md", "## Chạy đủ (~1.400 mẫu) → QA cuối"),
    ("code", '''
!{PY} scripts/gen_lama_findit2.py --findit2-root auto --manifest {MAN} --out {OUT}
!cp {MAN} {OUT}/
!{PY} scripts/qa_synth.py --gen lama --out {OUT} --manifest {MAN}
'''),
    ("code", SHOW.format(gen="lama")),
], gpu=True)

# ------------------------------------------------------------------ 03 AnyText (GPU)
NB3 = build(3, [
    ("md", '''
# 03 — Sinh AnyText Replacement + Insertion (Unseen Test Set 2) (GPU T4)
**Settings:** Accelerator = GPU T4, Internet = On. Add Input: dataset findit2 + output notebook **01_prep_findit2**.
Venv ghim `/tmp/DIFDL/.venv_anytext` (theo `environment.yaml` của AnyText: torch 2.0.1, modelscope 1.10); trọng số (~7.5GB) tải vào `/tmp/anytext_model`.
Output: `/kaggle/working/data_synth/anytext/test/{images,masks,pristine,raw}/` + `qa/`.
'''),
    ("code", CLONE),
    ("md", "## 1. Dựng env AnyText (~10–15 phút)"),
    ("code", '''
!bash scripts/setup_anytext.sh 2>&1 | tail -n 5
'''),
    ("code", FONT),
    ("code", """
# Weights + ms_wrapper.py (~7.5GB): ModelScope (retry/back-off) -> HuggingFace mirror fallback. Skipped if a
# complete copy is already in /tmp/anytext_model or under /kaggle/input (e.g. a private Dataset of the model dir).
!bash scripts/download_anytext_model.sh /tmp/anytext_model
"""),
    ("code", FIND_PREP.format(gen="anytext")),
    ("md", '''
## 2. Smoke test 5 mẫu
Kiểm tra bằng mắt: chữ mới phải nằm **đúng trong box đỏ** và đọc được giống `new_text`.
Nếu chữ ở sai chỗ / cả mảnh bị vẽ lại → xóa `{OUT}/anytext` và chạy lại với `--draw-pos-format file`.
'''),
    ("code", '''
!{PY} scripts/gen_anytext_findit2.py --anytext-dir third_party/AnyText \\
    --findit2-root auto --manifest {MAN} --out {OUT} --limit 5
!{PY} scripts/qa_synth.py --gen anytext --out {OUT} --manifest {MAN} --sheet-n 5
'''),
    ("code", SHOW.format(gen="anytext")),
    ("code", '''
import json
for e in [json.loads(l) for l in open(MAN)][:5]:
    print(e["id"], e["op"], repr(e["orig_text"]), "->", repr(e["new_text"]))
'''),
    ("md", "## 3. Chạy đủ (~250 mẫu, 40–60 phút) → QA cuối"),
    ("code", '''
!{PY} scripts/gen_anytext_findit2.py --anytext-dir third_party/AnyText \\
    --findit2-root auto --manifest {MAN} --out {OUT}
!cp {MAN} {OUT}/
!rm -rf {OUT}/anytext/_tmp
!{PY} scripts/qa_synth.py --gen anytext --out {OUT} --manifest {MAN}
'''),
    ("code", SHOW.format(gen="anytext")),
], gpu=True)

# ------------------------------------------------------------------ 04 SD-1.5 Inpainting Removal (GPU)
NB4 = build(4, [
    ("md", '''
# 04 — Sinh SD-1.5 Inpainting Removal (Seen AI, 500/100/200) (GPU T4)
**Settings:** Accelerator = **GPU T4**, Internet = On.
**Add Input:** dataset findit2 + output **nb01-prep** (bắt buộc) + **nb02-lama** (để kiểm tra cặp) + **nb03-anytext** (cho hình "SD viết chữ").
- **Train 500:** vùng **mới**, khác các dòng LaMa/AnyText đã dùng (seed 123, tối đa 2 mảnh/hóa đơn). **Không** chạy lại nb01.
- **Val 100 / Test 200:** **cùng crop + mask** với LaMa (`pair_id`), so sánh CNN và Diffusion trên đúng cùng một vùng.
- Prompt nền giấy trắng + negative cấm chữ; ghép **feather vào trong mask** → ngoài mask giữ nguyên ảnh gốc 100% (nhãn đúng).
- QA mực trong mask: thử lại tối đa 2 seed; vẫn bẩn → giữ bản ít mực nhất + gắn cờ (`qa/sd15_ink.jsonl`).
Venv ghim `/tmp/venv_sd15` (torch 2.3.0, diffusers 0.29); model `stable-diffusion-v1-5/stable-diffusion-inpainting` ghim commit.
Output: `/kaggle/working/data_synth/sd15/{train,val,test}/{images,masks,pristine,raw}/` + `sd15_textdemo/` + `qa/`.
'''),
    ("code", CLONE),
    ("code", '''
!bash scripts/setup_kaggle_venv.sh sd15
PY = "/tmp/venv_sd15/bin/python"
os.environ["HF_HOME"] = "/tmp/hf"
'''),
    ("md", "## 1. Chọn vùng SD-1.5 từ output nb01 (CPU, ~1 phút) — in thống kê + kiểm tra bất biến"),
    ("code", '''
from pathlib import Path
import glob
OUT = "/kaggle/working/data_synth"
PREP = [str(p.parent) for p in Path("/kaggle/input").rglob("manifest_lama.jsonl") if (p.parent / "ocr_cache").is_dir()]
assert len(PREP) == 1, f"Add Input the nb01-prep output (need exactly one), got {PREP}"
PREP = PREP[0]
LAMA = sorted({str(Path(p).parents[3]) for p in glob.glob("/kaggle/input/**/lama/test/masks/*.png", recursive=True)})
PAIR = f"--pair-root {LAMA[0]}" if len(LAMA) == 1 else ""
print("nb01:", PREP, "| LaMa output for pair check:", LAMA or "NOT FOUND (pair check skipped)")
!{PY} scripts/select_sd15_regions.py --findit2-root auto --prep {PREP} --out {OUT}
MAN = f"{OUT}/manifest_sd15.jsonl"
'''),
    ("md", '''
## 2. Pilot: quét `strength` trên cùng 10 mẫu test (~8 phút) → chọn 1 giá trị
Pilot ngày 29/11 (KAGGLE_RUN_LOG #14): ở `strength=1.0`, SD **viết lại chữ** lấy từ ngữ cảnh ("1.00 SR" → "5.00 SR") thay vì xóa.
Cách sửa: tô trước vùng GT bằng màu + hạt giấy xung quanh, sau đó SD khử nhiễu từ mức `strength` (<1). Toàn bộ vùng vẫn do SD-1.5 sinh lại và giải mã qua VAE.
Mỗi `strength` ghi ra một thư mục riêng (`/kaggle/working/sweep`), **không** lẫn vào dataset.
Đọc bảng: cột nào vùng GT là **giấy trơn**, cùng tông với giấy xung quanh, **không có chữ hay số mới**, và ít `FLAG` nhất thì chọn.
'''),
    ("code", '''
SWEEP = [1.0, 0.85, 0.7, 0.55]
for s in SWEEP:
    !{PY} scripts/gen_sd15_findit2.py --findit2-root auto --manifest {MAN} --out /kaggle/working/sweep/s{s} --split test --limit 10 --strength {s}
RUNS = " ".join(f"--run s{s}=/kaggle/working/sweep/s{s}" for s in SWEEP)
!{PY} scripts/sd15_sweep_sheet.py {RUNS} --out /kaggle/working/sweep/sweep_sheet.png
from IPython.display import Image, display
display(Image(filename="/kaggle/working/sweep/sweep_sheet.png", width=1000))
'''),
    ("md", '''
## 3. Chạy đủ với `STRENGTH` đã chọn (800 mẫu, ~45–70 phút) → QA cuối (tỷ lệ gắn cờ → Limitations)
**Sửa `STRENGTH` theo kết quả ô trên** (Claude/Mỹ chốt). `gen_params.json` khóa cấu hình: nếu `OUT` còn ảnh sinh từ một cấu hình khác thì script **dừng**, không trộn.
'''),
    ("code", '''
STRENGTH = 0.55  # <- chốt từ sweep 29/11: flag 1/10, không còn số bịa (KAGGLE_RUN_LOG #14)
# Lưu bảng sweep vào qa/ rồi xóa ảnh sweep khỏi /kaggle/working: nếu để lại thì output có 5 thư mục sd15/test,
# NB5 (--src auto) sẽ dừng vì thấy nhiều bản, và ảnh pilot cũng không được lẫn vào dataset.
import shutil
from pathlib import Path
sw, keep = Path("/kaggle/working/sweep"), Path(OUT) / "qa" / "sweep"
if sw.is_dir():
    keep.mkdir(parents=True, exist_ok=True)
    if (sw / "sweep_sheet.png").exists():
        shutil.copy(sw / "sweep_sheet.png", keep)
    for q in sw.glob("s*/qa/sd15_ink.jsonl"):
        shutil.copy(q, keep / f"{q.parents[1].name}_ink.jsonl")
    shutil.rmtree(sw)
    print("[sweep] kept sheet + QA in", keep, "| removed", sw)
!{PY} scripts/gen_sd15_findit2.py --findit2-root auto --manifest {MAN} --out {OUT} --strength {STRENGTH}
!{PY} scripts/qa_synth.py --gen sd15 --out {OUT} --manifest {MAN} {PAIR}
'''),
    ("code", SHOW.format(gen="sd15")),
    ("md", '''
## 4. Hình minh họa: SD-1.5 bị ép VIẾT chữ (10 mẫu, không thuộc dataset)
Cùng crop/hộp với AnyText replacement → cột: gốc | SD-1.5 | AnyText. Dùng cho Ch.3/Ch.4 (*Generator Training Domain*).
'''),
    ("code", '''
!{PY} scripts/gen_sd15_findit2.py --findit2-root auto --out {OUT} --textdemo 10 \
    --anytext-manifest {PREP}/manifest_anytext.jsonl --anytext-out /kaggle/input
from IPython.display import Image, display
display(Image(filename=f"{OUT}/sd15_textdemo/textdemo_sheet.png", width=800))
'''),
], gpu=True)

# ------------------------------------------------------------------ 05 JPEG stress (CPU)
NB5 = build(5, [
    ("md", """
# 05 — Stress Test JPEG QF 70 / 50 (Test Set 3, CSV #10) — CPU, ~2 phút
**Settings:** Accelerator = **None** (CPU), Internet = On.
**Add Input** (Your Work → Notebooks): **nb02-lama**, **nb03-anytext**, **nb04-sd15**, **nb06-tsroie**, **nb07-textdiffuser**.
Không cần findit2, không cần dataset T-SROIE gốc (nb06-tsroie đã có `tsroie/test`).
T-SROIE vốn đã là JPEG → bản QF70/50 của nó là **nén lần 2** (manifest ghi ở `sources`), báo kết quả riêng.
Mỗi bộ `<gen>/test` được nén **1 lần** từ PNG ra file `.jpg` thật (Pillow 10.3 ghim, 4:2:0). `pristine/` cũng được nén
(để AUC/FPR không phân biệt được giả/thật chỉ nhờ định dạng). Mask giữ PNG, chép nguyên.
Output: `/kaggle/working/data_synth_stress/<gen>/test_qf{70,50}/{images,pristine,masks}/` + `stress_manifest.json`.
Script tự kiểm tra từng file: đúng JPEG, bảng lượng tử khớp QF, 4:2:0. Xong → **Save Version**.
"""),
    ("code", CLONE),
    ("code", """
!bash scripts/setup_kaggle_venv.sh jpeg
PY = "/tmp/venv_jpeg/bin/python"
"""),
    ("code", """
# --require: dừng hẳn nếu thiếu một bộ (đã từng lặng lẽ [skip] sd15 rồi vẫn Save Version thiếu - KAGGLE_RUN_LOG #15)
!{PY} scripts/make_jpeg_stress.py --src auto --out /kaggle/working/data_synth_stress --require lama sd15 anytext tsroie textdiffuser
"""),
    ("code", """
# Xem 1 mẫu mỗi bộ: ảnh nguồn (PNG, T-SROIE là JPG) | QF70 | QF50 (phóng to 2x một góc 128px để thấy block 8x8)
import json, matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
OUT = Path("/kaggle/working/data_synth_stress")
man = json.load(open(OUT / "stress_manifest.json")); print(json.dumps(man["sets"], indent=1))
gens = sorted({k.split("/")[0] for k in man["sets"]})
fig, ax = plt.subplots(len(gens), 3, figsize=(9, 3 * len(gens)), squeeze=False)
for r, g in enumerate(gens):
    jp = sorted((OUT / g / "test_qf70" / "images").glob("*.jpg"))[0]
    src = next(Path("/kaggle/input").rglob(f"{g}/test/images/{jp.stem}.*"))
    for c, (t, f) in enumerate([(src.suffix[1:].upper(), src), ("QF70", jp), ("QF50", OUT / g / "test_qf50" / "images" / jp.name)]):
        ax[r][c].imshow(Image.open(f).convert("RGB").crop((192, 192, 320, 320)).resize((256, 256), Image.NEAREST))
        ax[r][c].set_title(f"{g} {t}"); ax[r][c].axis("off")
plt.tight_layout(); plt.show()
"""),
], gpu=False)

# ------------------------------------------------------------------ 06 T-SROIE (CPU)
NB6 = build(6, [
    ("md", """
# 06 — T-SROIE: chia split theo ID findit2 + kiểm tra từng cặp ảnh/mask — CPU, ~2 phút
**Settings:** Accelerator = **None** (CPU), Internet = On.
**Add Input:** (1) dataset **findit2**, (2) dataset private **T-SROIE** (thư mục có `images/*.jpg` + `masks/*.png`,
tên dataset/thư mục phải chứa chữ `sroie`), (3) notebook **nb01-prep** (để đối chiếu danh sách findit2 sạch).
Output (`/kaggle/working/data_synth`): `splits/tsroie_{train,val,test}.txt` (998/255/326, không trùng ID hóa đơn với
findit2 split khác), `tsroie/{train,val,test}/{images,masks}/` (chép **nguyên byte**, không nén lại),
`qa/tsroie_report.json`, `qa/tsroie_contact_sheet.png`. Xong → **Save Version**, rồi Add Input `nb06-tsroie` vào notebook 05.
"""),
    ("code", CLONE),
    ("code", """
!bash scripts/setup_kaggle_venv.sh jpeg
PY = "/tmp/venv_jpeg/bin/python"
"""),
    ("code", """
# --require-tsroie: dừng nếu không thấy T-SROIE hoặc số ảnh mỗi split khác 998/255/326; ảnh không có ID findit2 cũng là lỗi
!{PY} scripts/split_findit2_ids.py --findit2-root auto --tsroie-root auto --require-tsroie --out /kaggle/working/data_synth/splits
"""),
    ("code", """
# Kiểm tra từng cặp (JPEG đọc được, mask có và cùng kích thước, ước lượng QF nguồn), so findit2_clean_*.txt với nb01, chép sang tsroie/<split>/
!{PY} scripts/prepare_tsroie.py --tsroie-root auto --splits-dir /kaggle/working/data_synth/splits --ref-splits auto --out /kaggle/working/data_synth
"""),
    ("code", """
from IPython.display import Image, display
import json
display(Image(filename="/kaggle/working/data_synth/qa/tsroie_contact_sheet.png", width=400))
r = json.load(open("/kaggle/working/data_synth/qa/tsroie_report.json"))
print(json.dumps({k: r[k] for k in ("splits", "copied", "source_qf", "subsampling", "image_size", "mask_values",
                                    "mask_fraction", "warnings", "n_failures")}, indent=1))
"""),
], gpu=False)

# ------------------------------------------------------------------ 07 TextDiffuser-2 (GPU)
NB7 = build(7, [
    ("md", '''
# 07 — TextDiffuser-2 Text Inpainting (Unseen Test Set 2, 250 mẫu **ghép cặp với AnyText**) (GPU T4)
**Settings:** Accelerator = **GPU T4**, Internet = On.
**Add Input:** dataset findit2 + **nb01-prep** (`manifest_anytext.jsonl`) + **nb03-anytext** (kiểm tra cặp + OCR so sánh).
- Mỗi mẫu dùng **cùng crop, cùng hộp, cùng chữ mới** với 1 mẫu AnyText (175 replacement + 75 insertion, `pair_id`) → so sánh 2 generator trên đúng cùng vùng.
- Model `JingyeChen22/textdiffuser2-full-ft-inpainting` (ghim commit) + VAE/tokenizer SD-1.5; chạy bằng diffusers 0.29 trong venv `sd15`, **không** cần fork `diffusers_td2` (fork chỉ đổi `conv_in` thành 9 kênh).
- Ghép biên mềm 3px **ra ngoài** như AnyText (tập chỉ dùng để test). GT = hình chữ nhật TD-2 thực sự vẽ lại (lưới 4px, luôn chứa GT AnyText).
- OCR đọc lại chữ trong hộp (TD-2 **và** AnyText) → tỷ lệ viết đúng, báo trong Ch.3 / Limitations.
Output: `/kaggle/working/data_synth/{manifest_textdiffuser.jsonl, textdiffuser/test/{images,masks,pristine,raw}/, qa/}`.
'''),
    ("code", CLONE),
    ("code", '''
!bash scripts/setup_kaggle_venv.sh sd15
PY = "/tmp/venv_sd15/bin/python"
os.environ["HF_HOME"] = "/tmp/hf"
'''),
    ("md", "## 1. Doctor TD-2: tải model (~4 GB, ghim commit), nạp chặt (0 key lệch), 1 lần sửa thử — phải 0 FAIL"),
    ("code", '''
!{PY} scripts/kaggle_doctor.py --stage td2
from IPython.display import Image, display
display(Image(filename="/kaggle/working/doctor/td2_edit.png", width=900))
'''),
    ("md", "## 2. Tìm input (nb01 manifest, nb03 AnyText output)"),
    ("code", '''
from pathlib import Path
OUT = "/kaggle/working/data_synth"
PREP = [p for p in Path("/kaggle/input").rglob("manifest_anytext.jsonl") if (p.parent / "ocr_cache").is_dir()]
assert len(PREP) == 1, f"Add Input nb01-prep (need exactly one), got {PREP}"
AMAN = str(PREP[0])
ANY = sorted({p.parents[2] for p in Path("/kaggle/input").rglob("anytext/test/masks") if p.is_dir()})
assert len(ANY) == 1, f"Add Input nb03-anytext (need exactly one anytext/test), got {ANY}"
ANYROOT = str(ANY[0]); ANYTEST = f"{ANYROOT}/anytext/test"
print("nb01 manifest:", AMAN, "| AnyText:", ANYTEST)
'''),
    ("md", '''
## 3. Pilot: 3 cấu hình trên cùng 12 mẫu (~3 phút) → bảng so sánh phóng to (gốc | 3 cấu hình | AnyText)
`g2.5_s20` = mặc định demo TD-2 inpainting; `g7.5_s50` = mặc định TextDiffuser v1. Mỗi cấu hình một thư mục riêng, **không** lẫn vào dataset.
'''),
    ("code", '''
CONFIGS = [(2.5, 20), (2.5, 50), (7.5, 50)]   # (guidance, steps)
for g, s in CONFIGS:
    !{PY} scripts/gen_textdiffuser_findit2.py --findit2-root auto --anytext-manifest {AMAN} --out /kaggle/working/sweep/g{g}_s{s} --pilot 12 --guidance {g} --steps {s}
COLS = " ".join(f"--col g{g}_s{s}=/kaggle/working/sweep/g{g}_s{s}/textdiffuser/test" for g, s in CONFIGS)
!{PY} scripts/text_edit_sheet.py --manifest /kaggle/working/sweep/g{CONFIGS[0][0]}_s{CONFIGS[0][1]}/manifest_textdiffuser.jsonl {COLS} --col anytext={ANYTEST} --out /kaggle/working/sweep/sweep_sheet.png
display(Image(filename="/kaggle/working/sweep/sweep_sheet.png", width=1100))
'''),
    ("md", "## 4. OCR đọc lại chữ (venv OCR ~5–10 phút lần đầu): 3 cấu hình pilot + **toàn bộ 250 AnyText** (mốc so sánh)"),
    ("code", '''
!bash scripts/setup_kaggle_venv.sh ocr
OCRPY = "/tmp/venv_ocr/bin/python"
os.environ["PADDLE_PDX_CACHE_HOME"] = "/tmp/paddlex"
for g, s in CONFIGS:
    d = f"/kaggle/working/sweep/g{g}_s{s}"
    !{OCRPY} scripts/ocr_text_check.py --gen-dir {d}/textdiffuser/test --manifest {d}/manifest_textdiffuser.jsonl --gen textdiffuser --out {d} --tag pilot
!{OCRPY} scripts/ocr_text_check.py --gen-dir {ANYTEST} --manifest {AMAN} --gen anytext --out {OUT}
'''),
    ("md", '''
## 5. Chạy đủ 250 mẫu với cấu hình đã chọn (~10–20 phút) → QA cặp + OCR
**Sửa `GUIDANCE, STEPS` theo kết quả ô 3–4** (Claude/Mỹ chốt). `gen_params.json` khóa cấu hình.
'''),
    ("code", '''
GUIDANCE, STEPS = 2.5, 20   # <- chốt sau pilot
import shutil, json
sw, keep = Path("/kaggle/working/sweep"), Path(OUT) / "qa" / "sweep_td2"
if sw.is_dir():   # giữ bảng + kết quả OCR của pilot, xóa ảnh pilot (không để NB5 thấy nhiều textdiffuser/test)
    keep.mkdir(parents=True, exist_ok=True)
    if (sw / "sweep_sheet.png").exists():
        shutil.copy(sw / "sweep_sheet.png", keep)
    for q in sw.glob("*/qa/textdiffuser_ocr_pilot_summary.json"):
        shutil.copy(q, keep / f"{q.parents[1].name}_ocr_summary.json")
    shutil.rmtree(sw)
    print("[sweep] kept sheet + OCR in", keep, "| removed", sw)
!{PY} scripts/gen_textdiffuser_findit2.py --findit2-root auto --anytext-manifest {AMAN} --out {OUT} --guidance {GUIDANCE} --steps {STEPS}
!{PY} scripts/qa_synth.py --gen textdiffuser --out {OUT} --pair-root {ANYROOT}
!{OCRPY} scripts/ocr_text_check.py --gen-dir {OUT}/textdiffuser/test --manifest {OUT}/manifest_textdiffuser.jsonl --gen textdiffuser --out {OUT}
'''),
    ("code", '''
!{PY} scripts/text_edit_sheet.py --manifest {OUT}/manifest_textdiffuser.jsonl --col td2={OUT}/textdiffuser/test --col anytext={ANYTEST} --out {OUT}/qa/td2_vs_anytext_sheet.png --max-rows 16
display(Image(filename=f"{OUT}/qa/td2_vs_anytext_sheet.png", width=900))
display(Image(filename=f"{OUT}/qa/textdiffuser_contact_sheet.png", width=900))
for g in ("textdiffuser", "anytext"):
    print(g, json.dumps(json.load(open(f"{OUT}/qa/{g}_ocr_summary.json"))["by_op"], indent=1))
'''),
], gpu=True)

# ------------------------------------------------------------------ 08 release (CPU)
NB8 = build(8, [
    ("md", '''
# 08 — Gom dữ liệu thành 1 bản phát hành → Kaggle Dataset private (CPU, ~20–40 phút: chép vài GB từ /kaggle/input)
**Settings:** Accelerator = None, Internet = On. Hướng dẫn đầy đủ: `docs/DATASET_RELEASE.md`.
**Add Input** đúng các notebook trong bảng `docs/DATA_SYNTH.md` (nb01…nb07). Kiểm tra version của từng input
trong khung Input bên phải phải **trùng** với bảng, rồi điền đúng các số đó vào `VERSIONS` ở NB8-2.
Output: `/kaggle/working/<RELEASE>/{data_synth, data_synth_stress, RELEASE.json, SHA256SUMS}`.
Xong → **Save Version** → tạo Dataset từ output của notebook này (xem hướng dẫn).
'''),
    ("code", CLONE),
    ("code", '''
RELEASE = "difdl-synth-v2"
VERSIONS = {"nb01-prep": 1, "nb02-lama": 1, "nb03-anytext": 1, "nb04-sd15": 2,
            "nb05-jpeg": 5, "nb06-tsroie": 1, "nb07-textdiffuser": 1}   # <- phải trùng bảng DATA_SYNTH.md
EXP = " ".join(f"{k}={v}" for k, v in VERSIONS.items())
!python scripts/assemble_release.py --name {RELEASE} --out /kaggle/working/{RELEASE} --expect {EXP}
'''),
    ("code", '''
!python scripts/data_checksums.py verify /kaggle/working/{RELEASE}
!cat /kaggle/working/{RELEASE}/SHA256SUMS.stats.json; du -sh /kaggle/working/{RELEASE}
'''),
], gpu=False)

NB9 = build(9, [
    ("md", '''
# 09 — Đóng gói bản phát hành thành vài file .tar → Kaggle Dataset private (CPU, ~5–10 phút)
Dùng khi Kaggle không tạo được Dataset trực tiếp từ output nb08 (19k file lẻ → lỗi 502, KAGGLE_RUN_LOG #18).
**Settings:** Accelerator = None, Internet = On. **Add Input** đúng 1 notebook: `nb08-release` **Version 1**.
Bản phát hành **không đổi**: script kiểm tra mã `RELEASE.json` + toàn bộ `SHA256SUMS` của nb08 trước khi đóng gói,
rồi đọc lại từng file trong tar để so mã sau khi đóng gói.
Output: `/kaggle/working/difdl-synth-v2-tar/{*.tar, RELEASE.json, SHA256SUMS, TARS.sha256, PACK.json}`.
Xong → **Save Version** → tạo Dataset từ output của notebook này (`docs/DATASET_RELEASE.md`).
'''),
    ("code", CLONE),
    ("code", '''
RELEASE_SHA = "25e3441fa3981f29866ab34ffd9e0f8180e1ede27a63184791daf04de634b4e7"   # RELEASE.json của nb08-release v1 (DATA_SYNTH.md)
!python scripts/pack_release.py --src auto --out /kaggle/working/difdl-synth-v2-tar --release-sha {RELEASE_SHA}
'''),
    ("code", '''
!cd /kaggle/working/difdl-synth-v2-tar && sha256sum -c TARS.sha256 && ls -la && cat PACK.json
'''),
], gpu=False)

if __name__ == "__main__":
    for name, book in [("00_doctor.ipynb", NB0), ("01_prep_findit2.ipynb", NB1), ("02_lama_findit2.ipynb", NB2),
                       ("03_anytext_findit2.ipynb", NB3),
                       ("04_sd15_findit2.ipynb", NB4),
                       ("05_jpeg_stress.ipynb", NB5),
                       ("06_tsroie.ipynb", NB6),
                       ("07_textdiffuser.ipynb", NB7),
                       ("08_release.ipynb", NB8),
                       ("09_pack_release.ipynb", NB9)]:
        (HERE / name).write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", HERE / name)
