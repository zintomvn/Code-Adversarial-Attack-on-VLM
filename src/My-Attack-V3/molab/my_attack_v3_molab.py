# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.25.2", "uv"]
# ///
import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md("""
    # My-Attack-V3 · attack → description → ASR

    Upload và giải nén **toàn bộ My-Attack-V3** cùng datasets lên Molab trước.
    Chọn GPU trong Configure compute. Sửa cell tham số bên dưới rồi bấm từng bước:
    **1. Cài môi trường → 2. Attack → 3. Description → 4. Đánh giá**.

    Mỗi bước chỉ chạy khi bấm nút. Bốn model là model sinh caption/đánh giá transfer;
    surrogate của attack vẫn là B16, B32, Laion và Qwen3 tạo negative theo code gốc.
    GPT-5 mini và GPT-4o judge cần OPENAI_API_KEY và có tính phí khi bạn chạy.
    """)
    return (mo,)


@app.cell
def _():
    # CELL THAM SỐ: sửa đường dẫn và số mẫu tại đây.
    from pathlib import Path

    CODE_DIR = Path("/marimo/My-Attack-V3")
    ENV_DIR = Path("/marimo/venvs/my-attack-v3")
    CONFIG = {
        "attack": {
            "cle_data_path": "/marimo/datasets/resources/images/bigscale",
            "tgt_data_path": "/marimo/datasets/resources/images/target_images",
            "output": "/outputs/n200_negatives",
            "num_samples": 200,
            "start_index": 0,
            "batch_size": 1,
            "input_res": 224,
            "crop_scale": [0.5, 0.9],
            "clip_backbone": ["B16", "B32", "Laion"],
            "ensemble": True,
            "device": "cuda:0",
            "steps": 300,
            "epsilon": 16.0,
            "alpha": 1.0,
            "num_negatives": 10,
            "negative_model": "Qwen/Qwen3-VL-8B-Instruct",
            "negative_bank_path": "",
            "caption_attempts": 80,
            "negative_retries": 10,
            "seed": 2023,
            "lam": 0.6,
            "tau": 0.2,
            "omega": 2.0,
            "save_every": 30,
            "max_seconds": 86400,
        },
        "evaluation": {
            # Xóa model khỏi dict nếu chỉ muốn chạy một vài model.
            "models": {
                "LLaVA ASR": {
                    "provider": "huggingface", "model_id": "llava-hf/llava-1.5-7b-hf",
                    "revision": "b234b804b114d9e37bb655e11cbbb5f5e971b7a9", "quantization": "nf4",
                },
                "InternVL ASR": {
                    "provider": "huggingface", "model_id": "OpenGVLab/InternVL3-8B-hf",
                    "revision": "259a3b64a14623c0ec91a045cb43f7c5af5fa6af", "quantization": "nf4",
                },
                "Qwen3-VL-8B": {
                    "provider": "huggingface", "model_id": "Qwen/Qwen3-VL-8B-Instruct",
                    "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", "quantization": "nf4",
                },
                "GPT-5 mini": {
                    "provider": "openai", "model_id": "gpt-5-mini-2025-08-07",
                    "revision": "2025-08-07", "quantization": "none",
                },
            },
            "prompt": "Describe this image in one concise sentence, no longer than 20 words.",
            "max_new_tokens": 64,
            "local_batch_size": 2,
            "judge_model": "gpt-4o",
            "judge_workers": 4,
            "judge_rpm": 12,
            "judge_tpm": 8000,
            "success_threshold": 0.3,
        },
    }
    return CODE_DIR, CONFIG, ENV_DIR, Path


@app.cell
def _(CODE_DIR, ENV_DIR, mo):
    import os
    import shlex
    import shutil
    import sys

    mo.stop(not (CODE_DIR / "generate_adversarial_examples_MPCAttack.py").is_file(),
            mo.md("**Chưa thấy code.** Upload/giải nén My-Attack-V3 và sửa CODE_DIR ở cell tham số."))
    sys.path.insert(0, str(CODE_DIR / "molab"))
    from workflow import attack_command, ensure_environment, freeze_config, read_json, run, validate_code_dir

    validate_code_dir(CODE_DIR)

    PYTHON = ENV_DIR / "bin" / "python"
    return PYTHON, attack_command, ensure_environment, freeze_config, os, read_json, run, shlex, shutil


@app.cell
def _(mo):
    setup_button = mo.ui.run_button(label="1. Cài môi trường Python 3.11 / CUDA 12.8")
    setup_button
    return (setup_button,)


@app.cell
def _(CODE_DIR, ENV_DIR, PYTHON, ensure_environment, mo, run, setup_button, shutil):
    mo.stop(not setup_button.value)
    _uv = shutil.which("uv")
    if not _uv:
        raise RuntimeError("Cài uv bằng pip install uv trong terminal Molab, rồi bấm lại.")
    ensure_environment(_uv, ENV_DIR, CODE_DIR)
    run([_uv, "pip", "install", "--python", PYTHON, "torch==2.8.0", "torchvision==0.23.0",
         "--index-url", "https://download.pytorch.org/whl/cu128"], CODE_DIR)
    run([_uv, "pip", "install", "--python", PYTHON, "-r", "requirements.txt",
         "bitsandbytes==0.48.1"], CODE_DIR)
    print("Môi trường sẵn sàng. Chưa chạy attack.")
    return


@app.cell
def _(CONFIG, PYTHON, attack_command, mo, shlex):
    mo.md("### Lệnh attack\n```bash\n" + shlex.join(attack_command(PYTHON, CONFIG)) + "\n```")
    return


@app.cell
def _(mo):
    attack_button = mo.ui.run_button(label="2. Chạy attack")
    attack_button
    return (attack_button,)


@app.cell
def _(CODE_DIR, CONFIG, PYTHON, attack_button, attack_command, freeze_config, mo, run):
    mo.stop(not attack_button.value)
    if not PYTHON.is_file():
        raise RuntimeError('Bấm 1. Cài môi trường và chờ hoàn tất trước khi attack.')
    run([PYTHON, 'molab/prepare_dataset.py', '--source', CONFIG['attack']['cle_data_path'],
         '--target', CONFIG['attack']['tgt_data_path']], CODE_DIR)
    freeze_config(CONFIG)
    print('Chạy attack trực tiếp trong cell. Bấm Stop/Interrupt để dừng.', flush=True)
    run(attack_command(PYTHON, CONFIG), CODE_DIR)
    print("Attack đã kết thúc thành công. Bạn có thể bấm bước Description.")
    return


@app.cell
def _(mo):
    api_key = mo.ui.text(kind="password", label="OPENAI_API_KEY (hoặc dùng Molab Secret/env)")
    api_key
    return (api_key,)


@app.cell
def _(mo):
    caption_button = mo.ui.run_button(label="3. Sinh description cho các model đã chọn")
    judge_button = mo.ui.run_button(label="4. Chấm điểm và xuất bảng ASR")
    mo.vstack([caption_button, judge_button])
    return caption_button, judge_button


@app.cell
def _(CODE_DIR, CONFIG, PYTHON, api_key, caption_button, freeze_config, mo, os, run):
    mo.stop(not caption_button.value)
    if api_key.value:
        os.environ["OPENAI_API_KEY"] = api_key.value
    _config_path = freeze_config(CONFIG)
    for _model in CONFIG["evaluation"]["models"]:
        # Mỗi model chạy trong subprocess riêng để trả lại VRAM sau khi hoàn tất.
        run([PYTHON, "molab/evaluation.py", "captions", "--config", _config_path,
             "--model", _model], CODE_DIR)
    print("Đã sinh đủ source / target / adversarial descriptions.")
    return


@app.cell
def _(CODE_DIR, CONFIG, PYTHON, Path, api_key, freeze_config, judge_button, mo, os, read_json, run):
    mo.stop(not judge_button.value)
    if api_key.value:
        os.environ["OPENAI_API_KEY"] = api_key.value
    _config_path = freeze_config(CONFIG)
    for _model in CONFIG["evaluation"]["models"]:
        run([PYTHON, "molab/evaluation.py", "judge", "--config", _config_path,
             "--model", _model], CODE_DIR)
    _root = Path(CONFIG["attack"]["output"]) / "evaluation"
    _table = []
    for _model in CONFIG["evaluation"]["models"]:
        _summary = read_json(_root / _model.replace(" ", "_") / "summary.json")
        _table.append({"Model": _model, "ASR (%)": _summary["asr_percent"],
                       "Judged": _summary["judged"], "Expected": _summary["expected"]})
    mo.vstack([mo.ui.table(_table), mo.md(f"Kết quả: `{_root}` · tải `asr_comparison.csv` và các `per_sample.csv`. ")])
    return


@app.cell
def _(mo):
    mo.md("""
    **Theo dõi và chạy lại:** log từng bước nằm ở output cell. Attack lưu ảnh tại
    `OUTPUT/img`, checkpoint tại `OUTPUT/checkpoints/<id>`; caption và điểm nằm tại
    `OUTPUT/evaluation/<model>`. Chỉ xuất ASR chính thức khi judged = expected.

    ASR ở đây là **targeted transfer ASR**: GPT-4o chấm similarity giữa caption target
    và adversarial; thành công khi score ≥ success_threshold (mặc định 0.3, protocol v3.2).
    GPT-5 mini là model caption, GPT-4o là judge chung cho cả bốn model.

    Giữ nguyên giới hạn 80 lần sinh bank. Không đủ 10 caption khác nhau thì dừng;
    không tự tăng giới hạn hay bỏ mẫu. Lần attack bị ngắt giữa mẫu có thể bị code gốc
    từ chối chạy lại; giữ log để kiểm tra, không xóa checkpoint để ép chạy.
    Đổi tham số dùng output directory mới. Caption/judge chạy lại sẽ dùng các kết quả
    thành công đã cache và thử lại những lỗi còn thiếu. Tải output về trước khi hết phiên Molab.
    """)
    return


if __name__ == "__main__":
    app.run()
