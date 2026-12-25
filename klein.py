"""FLUX.2-klein-4B (OpenVINO int4, Apache 2.0) ohne torch: Bild + Text -> Bild.
Aufruf ueber lauf.sh (setzt GPU-Treiberpfad). Auftraege als JSON-Liste:
 [{"aus":"x.png","ein":["ref.png"],"text":"...","samen":[1,2],"b":1024,"h":832,"schritte":4,"start":null,"staerke":1.0,"maske":null}]
start+staerke<1: img2img vom Startbild; maske (weiss = neu zeichnen) haelt den Rest fest."""
import json, sys, time, os, hashlib, gc
import numpy as np, openvino as ov
from PIL import Image
from tokenizers import Tokenizer
M = os.environ.get("KLEIN", os.path.expanduser("~/.cache/s4b/modelle/klein4b-int4"))
LAGER = os.path.expanduser("~/.cache/s4b/lager"); os.makedirs(LAGER, exist_ok=True)
GER = "CPU"  # nie "GPU": Iris Xe haengt sich auf und blockiert den Desktop
# Kein CACHE_DIR: der Zwischenspeicher von OpenVINO 2026.5.1 liefert fuer dieses Netz kaputte Bilder.
core = ov.Core(); core.set_property("CPU", {"INFERENCE_NUM_THREADS": int(os.environ.get("THREADS", 5)), "NUM_STREAMS": 1})
_vd = json.load(open(M + "/vae_decoder/config.json"))
BM = np.array(_vd["bn_running_mean_data"], np.float32).reshape(1, 128, 1, 1)
BS = np.sqrt(np.array(_vd["bn_running_var_data"], np.float32).reshape(1, 128, 1, 1) + _vd.get("bn_eps", 1e-4))

def text_code(texte):
    offen = {}
    for t in texte:
        p = f"{LAGER}/{hashlib.sha1(t.encode()).hexdigest()}.npy"
        if not os.path.exists(p): offen[t] = p
    if offen:
        z = time.time(); tok = Tokenizer.from_file(M + "/tokenizer/tokenizer.json"); tok = tok.compile() if hasattr(tok, "compile") else tok
        q = core.read_model(M + "/text_encoder/openvino_model.xml")   # nur die drei gebrauchten Schichten rechnen
        q = ov.Model([next(o for o in q.outputs if f"hidden_states.{i}" in o.get_names()) for i in (9, 18, 27)], q.get_parameters(), "text")
        m = core.compile_model(q, os.environ.get("TEXTGERAET", "CPU"))
        namen = {n: i for i, o in enumerate(m.outputs) for n in o.get_names()}
        for t, p in offen.items():
            s = f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            nr = tok.encode(s, add_special_tokens=False); nr = getattr(nr, "ids", nr)[:512]; n = len(nr)
            a = np.full((1, 512), 151643, np.int64); a[0, :n] = nr
            k = np.zeros((1, 512), np.int64); k[0, :n] = 1
            r = m([a, k]) if m.inputs[0].any_name == "input_ids" else m([k, a])
            e = np.concatenate([r[m.outputs[namen[f"hidden_states.{i}"]]] for i in (9, 18, 27)], -1)
            np.save(p, e.astype(np.float16)); print("text", n, "Marken", round(time.time() - z), "s", flush=True)
        del m; gc.collect()
    return {t: np.load(f"{LAGER}/{hashlib.sha1(t.encode()).hexdigest()}.npy").astype(np.float32) for t in texte}

def packen(z):  # 1,32,H,W -> 1,128,H/2,W/2
    b, c, h, w = z.shape
    return z.reshape(b, c, h // 2, 2, w // 2, 2).transpose(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)
def entpacken(z):
    b, c, h, w = z.shape
    return z.reshape(b, c // 4, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)
def ids(h, w, t=0):
    g = np.stack(np.meshgrid([t], np.arange(h), np.arange(w), [0], indexing="ij"), -1).reshape(1, -1, 4)
    return g.astype(np.float32)
def folge(z): b, c, h, w = z.shape; return z.reshape(b, c, h * w).transpose(0, 2, 1)

class Vae:
    def __init__(s): s.e = s.d = None
    def ein(s, im):
        if s.e is None: s.e = core.compile_model(M + "/vae_encoder/openvino_model.xml", GER)
        x = np.asarray(im.convert("RGB"), np.float32).transpose(2, 0, 1)[None] / 127.5 - 1
        return (packen(s.e([x])[0][:, :32]) - BM) / BS
    def aus(s, z):
        if s.d is None: s.d = core.compile_model(M + "/vae_decoder/openvino_model.xml", GER)
        x = s.d([entpacken(z * BS + BM)])[0][0]
        return Image.fromarray(((x.transpose(1, 2, 0) / 2 + .5).clip(0, 1) * 255).round().astype(np.uint8))

def stufen(n, laenge):
    a1, b1, a2, b2 = 8.73809524e-05, 1.89833333, 0.00016927, 0.45666666
    m2 = a2 * laenge + b2
    if laenge > 4300: mu = m2
    else: m1 = a1 * laenge + b1; a = (m2 - m1) / 190.0; mu = a * n + m2 - 200 * a
    t = np.linspace(1, 1 / n, n); s = np.exp(mu) / (np.exp(mu) + (1 / t - 1))
    return np.append(s, 0.0)

def main(datei):
    auf = json.load(open(datei)); tc = text_code([a["text"] for a in auf])
    if "nurtext" in sys.argv: return   # eigener Lauf fuer den Text, damit sein Speicher danach frei ist
    vae = Vae(); netz = None
    for a in auf:
        b, h = a.get("b", 1024), a.get("h", 832); lh, lw = h // 16, b // 16
        refs = []
        for i, r in enumerate(a.get("ein", [])):
            im = Image.open(r).convert("RGB"); w0, h0 = im.size; k = a.get("refmass", 1.0)
            im = im.resize(tuple(int(v) // 16 * 16 for v in a["refgr"]), Image.LANCZOS) if a.get("refgr") else im.resize((int(b * k) // 16 * 16, int(h * k) // 16 * 16), Image.LANCZOS) if i == 0 else im.resize((w0 // 16 * 16, h0 // 16 * 16), Image.LANCZOS)
            z = vae.ein(im); refs.append((folge(z), ids(*z.shape[2:], t=10 + 10 * i)))
        st = a.get("staerke", 1.0); z0 = None
        if a.get("start"): z0 = vae.ein(Image.open(a["start"]).convert("RGB").resize((b, h), Image.LANCZOS))
        mk = None
        if a.get("maske"): mk = np.asarray(Image.open(a["maske"]).convert("L").resize((lw, lh), Image.BOX), np.float32)[None, None] / 255; mk = (mk > .3).astype(np.float32)
        if netz is None:
            z = time.time(); netz = core.compile_model(M + "/transformer/openvino_model.xml", GER, {"PERFORMANCE_HINT": "LATENCY"}); req = netz.create_infer_request(); print("netz", round(time.time() - z), "s", flush=True)
        e = tc[a["text"]]; tid = np.zeros((1, 512, 4), np.float32); tid[0, :, 3] = np.arange(512)
        for s in a.get("samen", [1]):
            zt = time.time(); r = np.random.default_rng(s).standard_normal((1, 128, lh, lw)).astype(np.float32)
            sg = stufen(a.get("schritte", 4), lh * lw)
            if z0 is not None and st < 1: sg = sg[sg <= max(st, sg[-2])] if (sg <= st).sum() > 1 else sg[-2:]; sg = np.insert(sg, 0, st) if sg[0] < st - .02 else sg; x = sg[0] * r + (1 - sg[0]) * z0
            else: x = r.copy()
            for i in range(len(sg) - 1):
                hs = np.concatenate([folge(x)] + [q[0] for q in refs], 1); ii = np.concatenate([ids(lh, lw)] + [q[1] for q in refs], 1)
                v = req.infer({"hidden_states": hs, "encoder_hidden_states": e, "timestep": np.array([sg[i]], np.float32), "img_ids": ii, "txt_ids": tid})[0]
                v = v[:, :lh * lw].transpose(0, 2, 1).reshape(1, 128, lh, lw); x = x + (sg[i + 1] - sg[i]) * v
                print("  schritt", i + 1, round(time.time() - zt), "s", flush=True)
                if mk is not None: x = mk * x + (1 - mk) * (sg[i + 1] * r + (1 - sg[i + 1]) * z0)
            im = vae.aus(x.astype(np.float32)); p = a["aus"].replace("%", str(s)); im.save(p); print(p, round(time.time() - zt), "s", flush=True)

if __name__ == "__main__":
    try: main(sys.argv[1])
    except BaseException:
        import traceback; traceback.print_exc(); sys.stderr.flush(); os._exit(1)   # nach GPU-Fehler sofort Speicher freigeben
