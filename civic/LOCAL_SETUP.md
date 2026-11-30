# Run Civic Pulse locally on Windows

## Start the app

From PowerShell in this folder:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open the local Gradio URL printed in the terminal (normally http://127.0.0.1:7860).
The first launch downloads the models and can take several minutes. Keep the
terminal open while using the app; press Ctrl+C there to stop it.

## Recreate the environment

This project uses Python 3.13 and CUDA-enabled PyTorch. With an NVIDIA GPU and
the supported NVIDIA driver installed, run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The local app keeps the Qwen vision model on the GPU and runs the two smaller
image classifiers on the CPU to fit an 8 GB GPU. Smaug CPU inference may take
longer than its Hugging Face Space counterpart.
