# Web Demo (Local)

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Launch app

```bash
python app/app.py --checkpoint outputs/portrait_restoration/checkpoints/best.pt --host 127.0.0.1 --port 7860
```

Open in browser:

```text
http://127.0.0.1:7860
```

## 3. Optional: use another ablation checkpoint

```bash
python app/app.py --checkpoint outputs/ablation/ablation_no_gan/checkpoints/best.pt
```
