import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="Exp31 eval: 4 VLM caption + gpt-4o-mini judge",
    auto_download=["html"],
)


@app.cell
def _():
    import io
    import sys
    import zipfile
    from pathlib import Path

    import marimo as mo

    CODE = "/marimo/eval31/code"
    Path(CODE).mkdir(parents=True, exist_ok=True)

    def get_nb():
        import importlib

        if CODE not in sys.path:
            sys.path.insert(0, CODE)
        importlib.invalidate_caches()
        import eval31_nb

        return importlib.reload(eval31_nb)

    mo.md(
        """
    # Exp31 evaluation: caption 4 VLM + judge gpt-4o-mini (giao thức Exp28)

    **Mục tiêu nghiên cứu:** với cùng cặp FOA 0-199, VLM mô tả ảnh attack của từng phương pháp có giống VLM đó mô tả ảnh đích sạch
    hơn không. Mỗi VLM tự caption ảnh đích sạch làm chuẩn; gpt-4o-mini chấm caption ảnh attack so với chuẩn đó (rubric `eval_protocol_v32`).
    Surrogate tối ưu, VLM/judge chỉ đo.

    **Cách dùng lần sau:** (1) tải lên zip ảnh của phương pháp mới (`<Tên>.zip` chứa `<Tên>/<id>.png`) -> *Nạp file*; (2) nhập API key;
    (3) *Chạy caption* -> *Chạy judge* -> *Tóm tắt*. Việc đã xong được cache, chạy lại không tốn thêm.
    """
    )
    return CODE, Path, get_nb, io, mo, zipfile


@app.cell
def _(mo):
    up = mo.ui.file(
        kind="area",
        multiple=True,
        filetypes=[".zip"],
        label="Tải lên: eval31_code.zip (lần đầu), clean_target.zip, <Phương pháp>.zip ...",
    )
    ing = mo.ui.run_button(label="1) Nạp file đã tải lên")
    mo.vstack([up, ing])
    return ing, up


@app.cell
def _(CODE, Path, get_nb, ing, io, mo, up, zipfile):
    mo.stop(not ing.value, mo.md("_Chưa nạp file._"))
    _files = list(up.value)
    for _f in _files:
        if _f.name.startswith("eval31_code"):
            with zipfile.ZipFile(io.BytesIO(_f.contents)) as _z:
                for _n in _z.namelist():
                    _t = (Path(CODE) / _n).resolve()
                    assert _t.is_relative_to(Path(CODE).resolve()) and not _n.startswith("/"), _n
                _z.extractall(CODE)
    _nb = get_nb()
    _rep = _nb.ingest([(_f.name, _f.contents) for _f in _files if not _f.name.startswith("eval31_code")])
    mo.md(f"Đã nạp: `{_rep}`")


@app.cell
def _(mo):
    key = mo.ui.text(kind="password", label="OpenAI API key (nhập tay, chỉ giữ trong bộ nhớ kernel, không in/không lưu)", full_width=True)
    methods_txt = mo.ui.text(value="", label="Phương pháp (cách nhau dấu phẩy; trống = tất cả thư mục đã nạp)", full_width=True)
    reference = mo.ui.text(value="Ours-ERT", label="Phương pháp tham chiếu để so cặp")
    pair_lo = mo.ui.number(start=0, stop=999, value=0, label="Từ id")
    pair_hi = mo.ui.number(start=1, stop=1000, value=200, label="Đến id (không gồm)")
    gpu = mo.ui.multiselect(
        options=["qwen3_vl", "internvl", "gemma4_e4b"], value=["qwen3_vl", "internvl", "gemma4_e4b"], label="VLM chạy trên GPU"
    )
    gpt = mo.ui.checkbox(value=True, label="GPT-5.4 (API)")
    mo.vstack([key, methods_txt, mo.hstack([reference, pair_lo, pair_hi, gpt], justify="start"), gpu])
    return gpt, gpu, key, methods_txt, pair_hi, pair_lo, reference


@app.cell
def _(get_nb, key, methods_txt, mo):
    _nb = get_nb()
    _ok = _nb.set_api_key(key.value)
    _typed = [m.strip() for m in methods_txt.value.split(",") if m.strip()]
    methods = _typed or _nb.methods_available()
    mo.md(f"API key: **{'đã đặt' if _ok else 'chưa đặt'}** · phương pháp sẽ chạy: `{methods}`")
    return (methods,)


@app.cell
def _(mo):
    b_setup = mo.ui.run_button(label="2) Tạo venv Gemma (đã được duyệt, ~vài phút)")
    b_cap = mo.ui.run_button(label="3) Chạy caption (4 VLM)")
    b_judge = mo.ui.run_button(label="4) Chạy judge gpt-4o-mini")
    b_sum = mo.ui.run_button(label="5) Tóm tắt + so với tham chiếu")
    mo.hstack([b_setup, b_cap, b_judge, b_sum], justify="start")
    return b_cap, b_judge, b_setup, b_sum


@app.cell
def _(b_setup, get_nb, mo):
    mo.stop(not b_setup.value)
    mo.md(f"Gemma venv: {get_nb().setup_gemma_venv()}")


@app.cell
def _(b_cap, get_nb, gpt, gpu, methods, mo, pair_hi, pair_lo):
    mo.stop(not b_cap.value)
    _pids = get_nb().start_captions(methods, int(pair_lo.value), int(pair_hi.value), tuple(gpu.value), bool(gpt.value))
    mo.md(f"Đã khởi chạy caption: `{_pids}` (log ở bảng bên dưới)")


@app.cell
def _(b_judge, get_nb, methods, mo, pair_hi, pair_lo):
    mo.stop(not b_judge.value)
    mo.md(f"Đã khởi chạy judge: pid `{get_nb().start_judge(methods, int(pair_lo.value), int(pair_hi.value))}`")


@app.cell
def _(b_sum, get_nb, methods, mo, reference):
    mo.stop(not b_sum.value)
    mo.md(get_nb().summarize(methods, reference.value))


@app.cell
def _(mo):
    refresh = mo.ui.refresh(options=[5, 10, 20, 60], default_interval=20, label="Làm mới")
    refresh
    return (refresh,)


@app.cell
def _(get_nb, mo, refresh):
    _tick = refresh.value
    _nb = get_nb()
    _t = _nb.progress_table()
    mo.vstack(
        [
            mo.md("**Tiến độ** (mỗi ô = số caption xong / số điểm judge xong)"),
            mo.ui.table(_t, page_size=10),
            mo.md("**Tiến trình**"),
            mo.ui.table(_nb.running(), page_size=10),
            mo.md("**Ảnh đã nạp**"),
            mo.ui.table(_nb.inventory(), page_size=12),
            mo.md("**Môi trường**"),
            mo.md(f"```\n{_nb.env_report()}\n```"),
            mo.md("**Log**"),
            mo.md(f"```\n{_nb.log_tail()}\n```"),
        ]
    )


@app.cell
def _():
    import subprocess as _s; print(_s.run("tail -c 900 /marimo/eval31/logs/gemma_only.log; wc -l /marimo/eval31/out/captions/*.jsonl; nvidia-smi --query-gpu=memory.used --format=csv", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    import marimo as _mo, zipfile as _z, io as _io, glob as _g, os as _o; _b = _io.BytesIO(); _zf = _z.ZipFile(_b, "w", _z.ZIP_DEFLATED); [_zf.write(_p, _o.path.basename(_p)) for _p in _g.glob("/marimo/eval31/out/captions/*.jsonl")]; _zf.close(); _mo.download(data=_b.getvalue(), filename="eval31_vlm_captions.zip", label="Tai captions VLM")


@app.cell
def _():
    import subprocess as _e; print(_e.run("date; ls /marimo/eval31; ls /marimo/eval31/venvs /marimo/eval31/inputs 2>&1 | head -20; du -sh /marimo/eval31/* 2>/dev/null; ls /marimo/eval31/out/captions /marimo/eval31/out/judge 2>&1; nvidia-smi --query-gpu=memory.used --format=csv,noheader; ls /marimo | head -40", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    import subprocess as _t; print(_t.run("date; tail -n 6 /marimo/eval31/logs/setup_env.log | cut -c1-200; ps aux | grep -c '[p]ip'; ls /marimo/eval31 /marimo/eval31/inputs 2>&1 | head -20", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    import subprocess as _u; print(_u.run("rm -rf /marimo/eval31/venvs/gemma; ls /marimo/eval31/venvs | wc -l; head -n 12 /marimo/eval31/logs/setup_env.log | cut -c1-220", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    import sys as _s7; _s7.path.insert(0, "/marimo/eval31/code"); import eval31_nb as _en; print(_en.setup_gemma_venv())


@app.cell
def _():
    import sys as _s6; _s6.path.insert(0, "/marimo/eval31/code"); import eval31_nb as _en2; print(_en2.start_captions(["Ours-ERT", "rho_low", "rho_high"], 0, 100, ("qwen3_vl", "internvl"), False))


@app.cell
def _(mo):
    _df = mo.sql(f"""SELECT * FROM """)


@app.cell
def _(mo):
    _df = mo.sql(f"""SELECT * FROM """)


@app.cell
def _():
    import sys as _s5; _s5.path.insert(0, "/marimo/eval31/code"); import eval31_nb as _en3; print(_en3.start_captions(["Ours-ERT", "rho_low", "rho_high"], 0, 100, ("gemma4_e4b",), False)); import subprocess as _q5; print(_q5.run("ls /marimo/eval31/venvs/gemma/bin | grep -c -E '^(pip|python)$'; /marimo/eval31/venvs/gemma/bin/python -c 'import torchvision, transformers; print(transformers.__version__)' 2>&1 | tail -n 1", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    import subprocess as _r; print(_r.run("date; wc -l /marimo/eval31/out/captions/*.jsonl; ls /marimo/eval31/venvs/gemma/bin 2>&1 | head -3; tail -n 3 /marimo/eval31/logs/captions_gpu.log | cut -c1-220; nvidia-smi --query-gpu=memory.used --format=csv,noheader; ps aux | grep -c '[e]val31.py'", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    import subprocess as _r; print(_r.run("date; wc -l /marimo/eval31/out/captions/*.jsonl; ls /marimo/eval31/venvs/gemma/bin 2>&1 | head -3; tail -n 3 /marimo/eval31/logs/captions_gpu.log | cut -c1-220; nvidia-smi --query-gpu=memory.used --format=csv,noheader; ps aux | grep -c '[e]val31.py'", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    import subprocess as _r; print(_r.run("date; wc -l /marimo/eval31/out/captions/*.jsonl; ls /marimo/eval31/venvs/gemma/bin 2>&1 | head -3; tail -n 3 /marimo/eval31/logs/captions_gpu.log | cut -c1-220; nvidia-smi --query-gpu=memory.used --format=csv,noheader; ps aux | grep -c '[e]val31.py'", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    import subprocess as _r; print(_r.run("date; wc -l /marimo/eval31/out/captions/*.jsonl; ls /marimo/eval31/venvs/gemma/bin 2>&1 | head -3; tail -n 3 /marimo/eval31/logs/captions_gpu.log | cut -c1-220; nvidia-smi --query-gpu=memory.used --format=csv,noheader; ps aux | grep -c '[e]val31.py'", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    import subprocess as _q7; print(_q7.run("date; wc -l /marimo/eval31/out/captions/*.jsonl; tail -n 2 /marimo/eval31/logs/*gemma*.log", shell=True, capture_output=True, text=True).stdout[-1500:])


@app.cell
def _(ERT, Ours):
    Ours-ERT


@app.cell
def _(ERT, Ours):
    Ours-ERT


@app.cell
def _(ERT, Ours):
    Ours-ERT


@app.cell
def _(ERT, Ours):
    Ours-ERT


@app.cell
def _(mo):
    _df = mo.sql(f"""SELECT * FROM """)


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _(mo):
    _df = mo.sql(f"""SELECT * FROM """)


@app.cell
def _(mo):
    _df = mo.sql(f"""SELECT * FROM """)


@app.cell
def _():
    import subprocess as _q9; print(_q9.run("date; wc -l /marimo/eval31/out/captions/*.jsonl; ps aux | grep -c '[e]val31.py'; nvidia-smi --query-gpu=memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)


@app.cell
def _():
    import marimo as _mo9, shutil as _sh9; _sh9.make_archive('/marimo/eval31/caps_now', 'zip', '/marimo/eval31/out/captions'); _mo9.download(data=open('/marimo/eval31/caps_now.zip','rb').read(), filename='caps_now.zip', label='Tai caps now')


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
