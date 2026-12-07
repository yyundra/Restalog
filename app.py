"""Restorasi foto film analog: antarmuka Streamlit."""
import base64
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import pipeline as pl

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "models" / "best_unet.keras"
SAMPLE_DIR = APP_DIR / "samples"

st.set_page_config(page_title="Restorasi foto film analog", page_icon="🎞️", layout="wide")

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Public+Sans:wght@400;500;600&display=swap');

html, body, .stApp, [data-testid="stSidebar"], button, input, select, textarea {
    font-family: 'Public Sans', system-ui, sans-serif;
}
h1, h2, h3 { font-family: 'Bricolage Grotesque', 'Public Sans', sans-serif; letter-spacing: -0.02em; }
.block-container { padding-top: 4.4rem; max-width: 1180px; }
footer { visibility: hidden; }

/* Pita film dengan lubang sprocket */
.sprockets { height: 22px; background: #14171A; border-radius: 2px;
    background-image: linear-gradient(90deg, #E8EBE7 0 14px, transparent 14px 30px);
    background-size: 30px 8px; background-repeat: repeat-x; background-position: 6px center; }
.hero h1 { font-size: clamp(2.1rem, 4.4vw, 3.3rem); font-weight: 800; line-height: 1.04; margin: 1.3rem 0 0.6rem; padding: 0; }
.hero p { font-size: 1.06rem; line-height: 1.55; max-width: 58ch; margin: 0 0 1.4rem; }
.flow { display: flex; flex-wrap: wrap; gap: 0.5rem 1.6rem; margin: 0 0 1.6rem; padding: 0; list-style: none; font-size: 0.95rem; }
.flow li { display: flex; align-items: center; gap: 0.5rem; }
.flow b { display: inline-grid; place-items: center; width: 1.5rem; height: 1.5rem; border-radius: 50%;
    background: #14171A; color: #F2B600; font-size: 0.8rem; }

/* Hasil sebagai strip film */
.fs-scroll { overflow-x: auto; padding-bottom: 6px; }
.fs-strip { display: flex; gap: 14px; position: relative; min-width: max-content; box-sizing: border-box;
    background: #14171A; padding: 34px 20px; border-radius: 2px; }
.fs-strip::before, .fs-strip::after { content: ""; position: absolute; left: 0; right: 0; height: 10px;
    background-image: linear-gradient(90deg, #E8EBE7 0 14px, transparent 14px 30px);
    background-size: 30px 100%; background-position: 8px 0; }
.fs-strip::before { top: 11px; }
.fs-strip::after { bottom: 11px; }
.fs-frame { margin: 0; background: #0B0D0F; padding: 6px 6px 8px; }
.fs-frame img { display: block; height: 250px; width: auto; }
.fs-frame figcaption { color: #C9CEC8; font-size: 0.8rem; padding-top: 7px; }
.fs-frame figcaption b { color: #F2B600; margin-right: 0.45rem; }

/* Catatan kosong / informasi */
.note { border-left: 4px solid #F2B600; background: #F4F5F2; padding: 0.85rem 1rem; border-radius: 2px; line-height: 1.5; }

/* Tombol utama */
button[kind="primary"], button[data-testid="stBaseButton-primary"] { color: #fff; border-radius: 3px; font-weight: 600; }
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover { box-shadow: 0 0 0 3px #F2B600; }
button:focus-visible { outline: 3px solid #F2B600 !important; outline-offset: 2px; }
[data-testid="stMetricValue"] { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- Util tampilan ----------
def data_uri(image, max_side=640, quality=88):
    """Array RGB -> data URI JPEG (diperkecil agar halaman tetap ringan)."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def film_strip(frames):
    """frames: daftar (gambar, judul). Tampil sebagai strip film horizontal."""
    items = "".join(
        f'<figure class="fs-frame"><img src="{data_uri(img)}" alt="{title}">'
        f'<figcaption><b>{i}</b>{title}</figcaption></figure>'
        for i, (img, title) in enumerate(frames, 1)
    )
    st.markdown(f'<div class="fs-scroll"><div class="fs-strip">{items}</div></div>', unsafe_allow_html=True)


def compare_slider(before, after):
    """Slider geser untuk membandingkan sebelum dan sesudah."""
    h, w = before.shape[:2]
    ratio = h / w
    box_w = min(820, int(840 / ratio))                 # batasi tinggi untuk foto portrait
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@600&display=swap" rel="stylesheet">
<style>
html,body{{margin:0;background:transparent}}
.wrap{{position:relative;max-width:{box_w}px;margin:0 auto;overflow:hidden;background:#14171A;line-height:0;user-select:none;border-radius:2px}}
img{{width:100%;display:block}}
#top{{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}}
#bar{{position:absolute;top:0;bottom:0;left:50%;width:3px;margin-left:-1.5px;background:#F2B600}}
#bar::after{{content:"";position:absolute;top:50%;left:50%;width:30px;height:30px;margin:-15px;border-radius:50%;background:#14171A;border:3px solid #F2B600}}
input{{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:ew-resize}}
.tag{{position:absolute;bottom:10px;padding:5px 10px;font:600 12px 'Public Sans',sans-serif;line-height:1;background:rgba(20,23,26,.85);color:#fff}}
</style></head><body><div class="wrap">
<img src="{data_uri(after, 1400)}" alt="Sesudah">
<div id="top"><img src="{data_uri(before, 1400)}" alt="Sebelum"></div>
<span class="tag" style="left:10px">Sebelum</span><span class="tag" style="right:10px">Sesudah</span>
<div id="bar"></div>
<input id="r" type="range" min="0" max="100" value="50" aria-label="Geser untuk membandingkan sebelum dan sesudah">
</div>
<script>
const r=document.getElementById('r'),t=document.getElementById('top'),b=document.getElementById('bar');
function u(){{const v=r.value;t.style.clipPath='inset(0 '+(100-v)+'% 0 0)';b.style.left=v+'%';}}
r.addEventListener('input',u);u();
</script></body></html>"""
    st.iframe(html, height=int(box_w * ratio) + 4)


def histogram_figure(before, after):
    fig, ax = plt.subplots(figsize=(8, 3))
    for img, label, color in ((before, "Sebelum CLAHE", "#6B7378"), (after, "Sesudah CLAHE", "#D99A00")):
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        ax.plot(hist / hist.sum(), label=label, color=color, linewidth=2)
    ax.set_xlabel("Intensitas keabuan (0-255)")
    ax.set_ylabel("Proporsi piksel")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    return fig


@st.cache_resource(show_spinner="Memuat model U-Net...")
def get_model():
    return pl.load_model(str(MODEL_PATH))


# ---------- Kepala halaman ----------
st.markdown(
    """<div class="hero"><div class="sprockets"></div>
<h1>Restorasi foto film analog</h1>
<p>Unggah foto film yang berdebu atau tergores. Aplikasi menandai kerusakannya, menambalnya, lalu mengembalikan kontras foto.</p>
<ol class="flow"><li><b>1</b>Praproses</li><li><b>2</b>Deteksi kerusakan dengan U-Net</li><li><b>3</b>Inpainting</li><li><b>4</b>Kontras dengan CLAHE</li></ol></div>""",
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(
        "Model belum ada di `models/best_unet.keras`. Salin file dari Kaggle "
        "(`/kaggle/working/checkpoints/best_unet.keras`) ke folder `models`, lalu muat ulang halaman."
    )
    st.stop()

# ---------- Masukan foto ----------
st.subheader("Foto")
left, right = st.columns([3, 2], gap="large")

with left:
    tab_upload, tab_camera = st.tabs(["Unggah", "Kamera"])
    with tab_upload:
        uploaded = st.file_uploader("Pilih foto (JPG atau PNG)", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    with tab_camera:
        camera = st.camera_input("Ambil foto", label_visibility="collapsed")

    samples = sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if SAMPLE_DIR.exists() else []
    sample = st.selectbox("Atau pilih foto contoh", samples, index=None, placeholder="Pilih foto contoh",
                          format_func=lambda p: p.name) if samples else None

picked = None                                           # (nama, bytes)
if uploaded is not None:
    picked = (uploaded.name, uploaded.getvalue())
elif camera is not None:
    picked = ("kamera.jpg", camera.getvalue())
elif sample is not None:
    picked = (sample.name, sample.read_bytes())

with right:
    if picked is None:
        note("Belum ada foto. Unggah foto film yang berdebu atau tergores, atau ambil dengan kamera.")
        run = False
    else:
        try:
            preview = pl.decode_image(picked[1])
            st.image(preview, caption=f"{picked[0]} ({preview.shape[1]} × {preview.shape[0]} piksel)", width=320)
            run = st.button("Restorasi foto", type="primary")
        except ValueError as e:
            st.error(f"{e} Coba JPG atau PNG lain.")
            run = False

# ---------- Pengaturan lanjutan (opsional, sudah terisi nilai bawaan) ----------
D = pl.DEFAULTS
with st.expander("Pengaturan lanjutan (opsional)"):
    st.caption("Nilai bawaan sudah dipilih untuk foto film. Ubah hanya jika hasilnya kurang pas.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Deteksi kerusakan**")
        low = st.slider("Sensitivitas (threshold bawah)", 0.05, 0.90, D["low"], 0.05,
                        help="Piksel di atas nilai ini ikut ditandai jika tersambung ke area yang pasti rusak. Turunkan untuk menangkap goresan samar.")
        high = st.slider("Batas yakin (threshold atas)", 0.20, 0.95, D["high"], 0.05,
                         help="Piksel di atas nilai ini pasti dianggap rusak.")
        analysis_side = st.select_slider("Resolusi analisis (piksel)", [512, 1024, 1536], value=D["analysis_side"],
                                         help="Makin besar makin teliti untuk goresan tipis, tetapi lebih lambat.")
        dilate_px = st.slider("Tebalkan mask (piksel)", 0, 5, D["dilate_px"],
                              help="Dilasi morfologi: memperluas area yang ditambal agar tepi goresan ikut terperbaiki.")
    with c2:
        st.markdown("**Perbaikan dan kontras**")
        method = st.radio("Metode inpainting", list(pl.METHODS), index=list(pl.METHODS).index(D["method"]), horizontal=True)
        radius = st.slider("Radius inpainting (piksel)", 1, 10, D["radius"])
        use_clahe = st.toggle("Terapkan CLAHE", value=D["use_clahe"])
        clip_limit = st.slider("Clip limit", 0.5, 4.0, D["clip_limit"], 0.5, disabled=not use_clahe,
                               help="Makin besar makin kontras, tetapi grain film ikut menonjol.")
        strength = st.slider("Kekuatan CLAHE", 0.2, 1.0, D["strength"], 0.1, disabled=not use_clahe,
                             help="Campuran hasil CLAHE dengan foto asli. 1,0 berarti CLAHE penuh.")
        max_side = st.select_slider("Sisi terpanjang maksimum (piksel)", [1024, 1536, 2000, 3000], value=D["max_side"],
                                    help="Foto yang lebih besar diperkecil agar proses tidak terlalu lama.")
    tile_grid = D["tile_grid"]

# ---------- Proses ----------
if run:
    model = get_model()
    image = pl.limit_size(pl.decode_image(picked[1]), max_side)
    times = {}

    with st.status("Memproses foto...", expanded=True) as status:
        st.write("Mendeteksi kerusakan dengan U-Net")
        t0 = time.perf_counter()
        mask, prob = pl.detect_damage(model, image, low, high, dilate_px, analysis_side)
        times["Deteksi"] = time.perf_counter() - t0

        st.write(f"Menambal area rusak dengan {method}")
        t0 = time.perf_counter()
        restored = pl.inpaint(image, mask, method, radius)
        times["Inpainting"] = time.perf_counter() - t0

        final = restored
        if use_clahe:
            st.write("Mengembalikan kontras dengan CLAHE")
            t0 = time.perf_counter()
            final = pl.enhance_contrast(restored, clip_limit, tile_grid, strength)
            times["CLAHE"] = time.perf_counter() - t0
        status.update(label="Selesai", state="complete", expanded=False)

    st.session_state.result = dict(
        name=Path(picked[0]).stem, original=image, mask=mask, restored=restored, final=final,
        method=method, use_clahe=use_clahe, times=times,
        damage_pct=100 * float((mask > 0).mean()),
        heatmap=pl.heatmap(prob), prob_stats={t: 100 * float((prob >= t).mean()) for t in sorted({0.1, low, high})},
        analysis_side=analysis_side,
        png_final=pl.encode_png(final), png_mask=pl.encode_png(cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)),
    )

# ---------- Hasil ----------
res = st.session_state.get("result")
if res:
    st.subheader("Hasil")
    h, w = res["original"].shape[:2]
    m1, m2, m3 = st.columns(3)
    m1.metric("Area rusak terdeteksi", f"{res['damage_pct']:.2f}%")
    m2.metric("Ukuran foto", f"{w} × {h} px")
    m3.metric("Waktu proses", f"{sum(res['times'].values()):.1f} detik")

    if res["damage_pct"] == 0:
        st.warning("U-Net tidak menemukan kerusakan. Buka Pengaturan lanjutan, turunkan sensitivitas, lalu proses lagi. Tab Diagnostik deteksi menunjukkan apa yang dilihat model.")

    tab_cmp, tab_steps, tab_hist, tab_diag = st.tabs(["Sebelum dan sesudah", "Tahap demi tahap", "Histogram", "Diagnostik deteksi"])

    with tab_cmp:
        compare_slider(res["original"], res["final"])

    with tab_steps:
        frames = [
            (res["original"], "Foto asli"),
            (pl.overlay_mask(res["original"], res["mask"]), "Kerusakan terdeteksi"),
            (res["restored"], f"Inpainting ({res['method']})"),
        ]
        if res["use_clahe"]:
            frames.append((res["final"], "Hasil akhir dengan CLAHE"))
        film_strip(frames)
        st.caption("Waktu per tahap: " + ", ".join(f"{k} {v:.2f} detik" for k, v in res["times"].items()))

    with tab_hist:
        if res["use_clahe"]:
            fig = histogram_figure(res["restored"], res["final"])
            st.pyplot(fig, clear_figure=True)
            st.caption("CLAHE meratakan histogram secara lokal, sehingga sebaran intensitas melebar.")
        else:
            note("Aktifkan CLAHE di Pengaturan lanjutan, lalu proses ulang untuk melihat histogram.")

    with tab_diag:
        st.image(res["heatmap"], caption="Peta probabilitas rusak dari U-Net (terang = model yakin rusak)", width=520)
        st.caption("Piksel dengan probabilitas rusak minimal "
                   + ", ".join(f"{t:.2f}: {v:.2f}%" for t, v in res["prob_stats"].items())
                   + f". Resolusi analisis {res['analysis_side']} piksel.")
        note("Goresan yang tampak samar di peta ini masih bisa ditangkap dengan menurunkan sensitivitas. "
             "Jika goresan sama sekali tidak terlihat di peta, model belum mengenali jenis kerusakan itu "
             "dan perlu dilatih dengan data yang lebih mirip foto asli.")

    st.markdown('<div style="height:0.8rem"></div>', unsafe_allow_html=True)
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Unduh hasil (PNG)", res["png_final"], f"{res['name']}_restorasi.png", "image/png")
    d2.download_button("Unduh mask (PNG)", res["png_mask"], f"{res['name']}_mask.png", "image/png")

    st.caption("Setelah mengubah pengaturan lanjutan, klik Restorasi foto lagi untuk memprosesnya.")

# ---------- Penjelasan ----------
with st.expander("Bagaimana cara kerjanya?"):
    st.markdown(
        """
**1. Praproses.** Foto diperkecil ke 512 × 512 dan nilai pikselnya diubah ke rentang 0 sampai 1 sebagai masukan U-Net. Hasil prediksi lalu diperbesar kembali ke ukuran foto asli.

**2. Deteksi kerusakan.** U-Net memberi probabilitas rusak untuk setiap piksel. Foto besar dianalisis per petak agar goresan tipis tidak hilang. Threshold ganda (hysteresis) menandai piksel yang pasti rusak beserta piksel samar yang tersambung dengannya, lalu dilasi morfologi menebalkan mask sedikit.

**3. Inpainting.** Telea mengisi area rusak dari tepinya ke dalam dan memberi bobot lebih pada tetangga yang dekat. Navier-Stokes meneruskan garis tepi (isophote) ke dalam area rusak seperti aliran fluida.

**4. Kontras.** CLAHE meratakan histogram per petak kecil pada channel kecerahan (L pada ruang warna LAB). Grain dihaluskan ringan sebelumnya, dan hasilnya dicampur dengan foto asli supaya tidak terlihat pecah.
"""
    )