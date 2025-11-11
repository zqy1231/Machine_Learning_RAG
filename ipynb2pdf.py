import shutil
import subprocess
from pathlib import Path

NB = Path(r"D:\MyPythonProjects\Machine_Learning_RAG\ML2025-RAGPlan.ipynb")
OUTDIR = NB.parent

def run(cmd):
    print("执行命令：", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode == 0:
        print("✅ 成功")
    else:
        print("❌ 失败")
        print(p.stderr)
    return p.returncode == 0

def has(cmd):
    return shutil.which(cmd) is not None

if __name__ == "__main__":
    if not NB.exists():
        raise FileNotFoundError(f"找不到 Notebook: {NB}")

    # 优先尝试 LaTeX 流（需要 pandoc + xelatex）
    if has("pandoc") and (has("xelatex") or has("pdflatex")):
        if run(["jupyter","nbconvert","--to","pdf","--output-dir",str(OUTDIR),str(NB)]):
            exit(0)
        print("提示：LaTeX 流失败，降级为 webpdf 尝试…")

    # 尝试 webpdf（无需 pandoc/LaTeX；首次会下载 Chromium）
    webpdf_cmd = ["jupyter","nbconvert","--to","webpdf","--allow-chromium-download",str(NB)]
    if run(webpdf_cmd):
        exit(0)

    # 最后降级为 HTML（手动打印为 PDF）
    print("提示：尝试导出 HTML，稍后用浏览器打印为 PDF。")
    run(["jupyter","nbconvert","--to","html","--output-dir",str(OUTDIR),str(NB)])
