"""Dört bağımsız eğitim dosyasını sırayla çalıştır."""
import subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
for script in ['cnn.py','lstm.py','gru.py','hybrid_attention.py','baseline.py','visualize.py']:
    subprocess.run([sys.executable,str(root/script)],check=True)
