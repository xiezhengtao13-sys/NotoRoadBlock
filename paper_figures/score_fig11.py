"""Blockage probability of every 50 m road segment in the Figure 11 extent near Anamizu (advisor comment, 2026-11-23:
show the network output as probability colours instead of the binary annotation).

Segments sampled for NotoRoadBlock keep their out-of-fold probability from the spatially blocked cross-validation
(the network never saw them in training). All other segments are scored with the released network trained on all
NotoRoadBlock segments (v1.0, v2_aux0_al1_co1_lo1_foldfull_seed999.pt), from chips built as in build_noto_dataset.py:
256 x 256 px at zoom 18 centred on the segment midpoint, pre-event layer nendophoto2020, post-event layer
20240102noto_anamizu_0111do (the layers of all 19 sampled segments in this extent), road mask 6 m wide.
Score = mean of the sigmoid of the fused and post-event heads, as in road_v2/score_event.py (CPU, float32).

Usage: python paper_figures/score_fig11.py . road_v2/external/derived/noto2024_gsi_aerial_pieces.geojson
Writes paper_figures/out/fig11_segment_probabilities.csv
"""
import csv, io, json, math, os, sys, time, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

REPO, PIECES = Path(sys.argv[1]), Path(sys.argv[2])
HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
CACHE = HERE / 'tile_cache'; CACHE.mkdir(exist_ok=True)
sys.path.insert(0, str(REPO / 'road_v2'))
import timm  # noqa: E402
_create = timm.create_model
timm.create_model = lambda *a, **k: _create(*a, **{**k, 'pretrained': False})   # weights come from the checkpoint
import torch  # noqa: E402
import finetune_noto as base  # noqa: E402
import finetune_noto_v2 as v2  # noqa: E402

LAT, LON, W_M, H_M = 37.2641044, 136.9172309, 1200, 800        # extent of Figure 11 (draw_landscape.py)
PRE, POST = 'nendophoto2020', '20240102noto_anamizu_0111do'
Z, CHIP, ROAD_W_M = 18, 256, 6.0


def gpx(lon, lat, z=Z):
    return ((lon + 180) / 360 * 256 * 2 ** z,
            (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 256 * 2 ** z)


def midpoint(coords):
    c = np.asarray(coords, float)
    k = np.array([math.cos(math.radians(LAT)) * 111320.0, 110540.0])
    seg = np.hypot(*((np.diff(c, axis=0)) * k).T)
    half, acc = seg.sum() / 2, 0.0
    for i, s in enumerate(seg):
        if acc + s >= half:
            t = (half - acc) / s if s else 0
            return c[i] + t * (c[i + 1] - c[i])
        acc += s
    return c[-1]


def tile(layer, x, y):
    p = CACHE / f'{layer}_{Z}_{x}_{y}.png'
    if not p.exists():
        req = urllib.request.Request(f'https://cyberjapandata.gsi.go.jp/xyz/{layer}/{Z}/{x}/{y}.png',
                                     headers={'User-Agent': 'NotoRoadBlock-research-reconstruction/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                p.write_bytes(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        time.sleep(0.05)
    return np.asarray(Image.open(p).convert('RGBA'))


def chip(layer, x0, y0):
    rgba = np.zeros((CHIP, CHIP, 4), np.uint8)
    for tx in range(x0 // 256, (x0 + CHIP - 1) // 256 + 1):
        for ty in range(y0 // 256, (y0 + CHIP - 1) // 256 + 1):
            t = tile(layer, tx, ty)
            if t is None:
                continue
            sx0, sx1 = max(x0, tx * 256), min(x0 + CHIP, tx * 256 + 256)
            sy0, sy1 = max(y0, ty * 256), min(y0 + CHIP, ty * 256 + 256)
            rgba[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = t[sy0 - ty * 256:sy1 - ty * 256, sx0 - tx * 256:sx1 - tx * 256]
    return rgba[:, :, :3], float((rgba[:, :, 3] > 0).mean())


# ---------- segments in the extent ----------
cx, cy = gpx(LON, LAT, 17)
gsd17 = math.cos(math.radians(LAT)) * 2 * math.pi * 6378137 / (256 * 2 ** 17)
vx0, vy0, vx1, vy1 = cx - W_M / gsd17 / 2, cy - H_M / gsd17 / 2, cx + W_M / gsd17 / 2, cy + H_M / gsd17 / 2
feats = json.loads(PIECES.read_text(encoding='utf-8'))['features']
segs = []
for f in feats:
    cs = f['geometry']['coordinates']
    m = midpoint(cs)
    px17, py17 = gpx(m[0], m[1], 17)
    if vx0 <= px17 <= vx1 and vy0 <= py17 <= vy1:
        segs.append({'coords': cs, 'lon': m[0], 'lat': m[1], 'blocked_candidate': f['properties'].get('blocked')})
print('segments with midpoint in the extent:', len(segs))

# ---------- sampled segments: out-of-fold probability ----------
DS = REPO / 'road_v2' / 'dataset_noto2024_v0'
samples = list(csv.DictReader(open(DS / 'samples.csv', encoding='utf-8-sig')))
labels = {r['sample_id']: int(r['label']) for r in csv.DictReader(open(DS / 'labels_verified.csv', encoding='utf-8-sig'))}
oof = {r['sample_id']: float(r['score']) for r in
       csv.DictReader(open(REPO / 'road_v2' / 'results_noto' / 'oof_ft_convnext_siamese_v2_verified.csv', encoding='utf-8'))}
k = np.array([math.cos(math.radians(LAT)) * 111320.0, 110540.0])
check = []
for s in segs:
    d = [(math.hypot((float(r['lon']) - s['lon']) * k[0], (float(r['lat']) - s['lat']) * k[1]), r) for r in samples]
    dmin, r = min(d, key=lambda t: t[0])
    if dmin < 1.0:
        s['sample_id'] = r['sample_id']
        s['label'] = labels.get(r['sample_id'], '')
        px, py = gpx(s['lon'], s['lat'])
        check.append((int(round(px)) - CHIP // 2 - int(r['x0']), int(round(py)) - CHIP // 2 - int(r['y0'])))
        if r['sample_id'] in oof:
            s['prob'], s['source'] = oof[r['sample_id']], 'out-of-fold'
print('matched to samples:', len(check), 'chip-origin differences (px):', sorted(set(check)))

# ---------- other segments: released network ----------
dev = torch.device('cpu')
base.DEVICE = dev
net = v2.NetV2(aux=False).to(dev)
net.load_state_dict(torch.load(REPO / 'road_v2' / 'checkpoints' / 'v2_aux0_al1_co1_lo1_foldfull_seed999.pt', map_location=dev))
net.eval()
gsd18 = 40075016.7 * math.cos(math.radians(LAT)) / 256 / 2 ** Z
todo = [s for s in segs if 'prob' not in s]
for s in segs:                                       # score every segment; sampled ones keep the OOF value in the figure
    px, py = gpx(s['lon'], s['lat'])
    x0, y0 = int(round(px)) - CHIP // 2, int(round(py)) - CHIP // 2
    post, vpost = chip(POST, x0, y0)
    pre, vpre = chip(PRE, x0, y0)
    m = Image.new('L', (CHIP, CHIP), 0)
    line = [(gpx(lo, la)[0] - x0, gpx(lo, la)[1] - y0) for lo, la in s['coords']]
    ImageDraw.Draw(m).line(line, fill=255, width=max(1, round(ROAD_W_M / gsd18)))
    road = (np.asarray(m) > 0).astype(np.uint8)
    t = lambda a: torch.from_numpy(a[None]).to(dev)
    with torch.no_grad():
        p_post, p_pre, p_road, _ = v2.batch_views(t(post), t(pre), t(road), None, False, torch.Generator().manual_seed(0))
        lf, lp, _ = net(p_post, p_pre, p_road)
    s['prob_full'] = round(float(0.5 * torch.sigmoid(lf) + 0.5 * torch.sigmoid(lp)), 5)
    s['valid_post'], s['valid_pre'] = round(vpost, 3), round(vpre, 3)
    if 'prob' not in s:
        s['prob'], s['source'] = s['prob_full'], 'released network'

with open(OUT / 'fig11_segment_probabilities.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh)
    w.writerow(['lon', 'lat', 'prob', 'source', 'prob_full', 'sample_id', 'label', 'valid_post', 'valid_pre', 'coords'])
    for s in segs:
        w.writerow([round(s['lon'], 7), round(s['lat'], 7), round(s['prob'], 5), s['source'], s['prob_full'],
                    s.get('sample_id', ''), s.get('label', ''), s['valid_post'], s['valid_pre'], json.dumps(s['coords'])])
sp = [(s['prob'], s['prob_full'], s.get('label')) for s in segs if s['source'] == 'out-of-fold']
print('scored', len(segs), '| out-of-fold', len(sp), '| released network', len(segs) - len(sp))
print('sampled: label, OOF, full-network prob:', sorted((l, round(a, 3), round(b, 3)) for a, b, l in sp))
print('released-network probs (non-sampled): >0.5:', sum(1 for s in segs if s['source'] != 'out-of-fold' and s['prob'] > .5),
      'max', max((s['prob'] for s in segs if s['source'] != 'out-of-fold'), default=None))
