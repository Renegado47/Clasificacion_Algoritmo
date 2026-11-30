import numpy as np, torch, importlib.util, sys
sys.argv=['x']
# Reutiliza definiciones sin volver a entrenar: se importa solo lo necesario
from datos import DATA
import unicodedata
def norm(t):
    t = unicodedata.normalize("NFD", t.lower()); return "".join(c for c in t if unicodedata.category(c)!="Mn")
X=[t for c in DATA for t in DATA[c]]
ALPHA = "".join(sorted(set("".join(norm(t) for t in X))))
sd = torch.load("modelo.pt", map_location="cpu")
out = {"alfabeto": np.array(ALPHA), "clases": np.array(list(DATA.keys())),
       "emb": sd["emb.weight"].numpy()}
for i,k in enumerate((3,4,5)):
    out[f"w{k}"] = sd[f"convs.{i}.weight"].numpy(); out[f"b{k}"] = sd[f"convs.{i}.bias"].numpy()
out["fc_w"]=sd["fc.weight"].numpy(); out["fc_b"]=sd["fc.bias"].numpy()
np.savez_compressed("modelo_cnn.npz", **out)
print({k:v.shape for k,v in out.items()}, len(ALPHA))
