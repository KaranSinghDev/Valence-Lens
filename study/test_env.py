import torch
import slib

R = slib.Rec()
R("cuda available", torch.cuda.is_available(),
  torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
import transformers, bitsandbytes
R("libs importable", True, f"torch {torch.__version__} | tf {transformers.__version__} | bnb {bitsandbytes.__version__}")

slib.set_seed(0); a = torch.randn(4)
slib.set_seed(0); b = torch.randn(4)
R("seed determinism", torch.equal(a, b))

if torch.cuda.is_available():
    fb, tb = torch.cuda.mem_get_info()
    R("vram headroom", fb / 1e9 > 4.5, f"{fb/1e9:.1f} GB free / {tb/1e9:.1f} GB total")
R.done()
