import unicodedata, random, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from datos import DATA

CL = list(DATA.keys())
X, y = [], []
for i,c in enumerate(CL):
    for t in DATA[c]: X.append(t); y.append(i)
y = np.array(y)

def norm(t):
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(ch for ch in t if unicodedata.category(ch)!="Mn")
ALPHA = sorted(set("".join(norm(t) for t in X)))
CH = {c:i+2 for i,c in enumerate(ALPHA)}  # 0 pad, 1 unk
MAXLEN = 120
def enc(t):
    ids = [CH.get(c,1) for c in norm(t)][:MAXLEN]
    return ids + [0]*(MAXLEN-len(ids))

class CharCNN(nn.Module):
    def __init__(s, V, E=32, F_=64, ks=(3,4,5), nc=4):
        super().__init__()
        s.emb = nn.Embedding(V, E, padding_idx=0)
        s.convs = nn.ModuleList([nn.Conv1d(E,F_,k,padding=k//2) for k in ks])
        s.drop = nn.Dropout(0.5)
        s.fc = nn.Linear(F_*len(ks), nc)
    def forward(s, x):
        e = s.emb(x).transpose(1,2)
        h = [F.relu(c(e)).max(dim=2).values for c in s.convs]
        return s.fc(s.drop(torch.cat(h,1)))

def augment(t):
    # ruido ligero: borrar un carácter al azar para robustez ante faltas de ortografía
    if len(t)>6 and random.random()<0.5:
        i = random.randrange(len(t)); t = t[:i]+t[i+1:]
    return t

def train(Xtr, ytr, epochs=80, seed=0, Xva=None, yva=None):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    m = CharCNN(len(ALPHA)+2)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
    hist = []
    for ep in range(epochs):
        m.train()
        idx = np.random.permutation(len(Xtr)); tl=0
        for b in range(0,len(idx),16):
            bi = idx[b:b+16]
            xb = torch.tensor([enc(augment(Xtr[i])) for i in bi]); yb = torch.tensor(ytr[bi])
            opt.zero_grad(); loss = F.cross_entropy(m(xb), yb); loss.backward(); opt.step(); tl += loss.item()*len(bi)
        if Xva is not None:
            p = predict(m, Xva)[0]; hist.append((ep+1, tl/len(Xtr), accuracy_score(yva,p)))
    return m, hist

def predict(m, texts):
    m.eval()
    with torch.no_grad():
        pr = F.softmax(m(torch.tensor([enc(t) for t in texts])),1).numpy()
    return pr.argmax(1), pr

res = {}
# 1) Validación cruzada 5 pliegues: CNN vs baseline TF-IDF + regresión logística
skf = StratifiedKFold(5, shuffle=True, random_state=42)
cnn_acc, cnn_f1, bl_acc, bl_f1 = [],[],[],[]
allt, allp = [],[]
for k,(tr,te) in enumerate(skf.split(X,y)):
    Xtr=[X[i] for i in tr]; Xte=[X[i] for i in te]
    m,_ = train(Xtr, y[tr], seed=k)
    p,_ = predict(m, Xte)
    cnn_acc.append(accuracy_score(y[te],p)); cnn_f1.append(f1_score(y[te],p,average="macro"))
    allt += list(y[te]); allp += list(p)
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), preprocessor=norm); A=v.fit_transform(Xtr)
    lr = LogisticRegression(max_iter=2000, C=10).fit(A,y[tr]); pb = lr.predict(v.transform(Xte))
    bl_acc.append(accuracy_score(y[te],pb)); bl_f1.append(f1_score(y[te],pb,average="macro"))
res["cv"] = dict(cnn_acc=cnn_acc, cnn_f1=cnn_f1, bl_acc=bl_acc, bl_f1=bl_f1)
res["cv_cm"] = confusion_matrix(allt, allp).tolist()
res["cv_report"] = classification_report(allt, allp, target_names=CL, output_dict=True)

# 2) Modelo final: 70/15/15 con curva de aprendizaje
Xa, Xte, ya, yte = train_test_split(X, y, test_size=0.15, stratify=y, random_state=7)
Xtr, Xva, ytr, yva = train_test_split(Xa, ya, test_size=0.1765, stratify=ya, random_state=7)
m, hist = train(Xtr, ytr, epochs=80, seed=1, Xva=Xva, yva=yva)
p,_ = predict(m, Xte)
res["split"] = dict(ntr=len(Xtr), nva=len(Xva), nte=len(Xte), acc=accuracy_score(yte,p), f1=f1_score(yte,p,average="macro"),
                    cm=confusion_matrix(yte,p).tolist(), hist=[hist[i] for i in (0,4,9,19,39,79)])
res["params"] = sum(p.numel() for p in m.parameters())
res["errors_cv"] = None

# 3) Prueba con entradas nuevas (no están en el dataset)
tests = ["Algoritmo que usa una cola para explorar por niveles",
 "A* con distancia Manhattan","busqueda en amplitud","Selecciona padres, cruza cromosomas y muta hijos",
 "heuristica","Minimiza h(n) sin mirar g(n)","DFS con pila","Mutación y cruce","Algoritmo genético con fitness",
 "Mi perro come croquetas","La capital de México es la CDMX","profundidad iterativa","búsqueda voraz","poblacion",
 "Explora los nodos con menor f(n)","Busqueda ciega sin informacion","evolucion de soluciones por generaciones"]
_,pr = predict(m, tests)
res["demo"] = [(t, CL[int(r.argmax())], float(r.max())) for t,r in zip(tests,pr)]
json.dump(res, open("res.json","w"), ensure_ascii=False, indent=1)
torch.save(m.state_dict(),"modelo.pt")
print(json.dumps(res, ensure_ascii=False, indent=1))
