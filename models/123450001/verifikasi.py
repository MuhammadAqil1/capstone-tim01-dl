import importlib.util, json, sys
from pathlib import Path
p = Path(__file__).with_name("experimen.py")
spec = importlib.util.spec_from_file_location("exp", p)
e = importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
hasil = [
    e.jalankan("kandidat A: lr=1e-3,dropout=0.1", {"lr": 1e-3, "dropout": 0.1}, [1, 2, 3]),
    e.jalankan("kandidat B: A + d_model=128", {"lr": 1e-3, "dropout": 0.1, "d_model": 128, "d_ffn": 256}, [1, 2, 3]),
]
out = e.run.AKAR / "results" / e.run.NIM / "experimen_verifikasi.json"
out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
