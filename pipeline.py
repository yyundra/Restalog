"""Pipeline restorasi foto film: deteksi kerusakan (U-Net), inpainting, lalu CLAHE."""
import cv2
import numpy as np
from PIL import Image

IMG_SIZE = 512                                   # ukuran masukan U-Net (sama dengan saat training)
METHODS = {"Telea": cv2.INPAINT_TELEA, "Navier-Stokes": cv2.INPAINT_NS}

# Nilai bawaan: pengguna cukup mengunggah foto. Ubah di sini setelah evaluasi.
DEFAULTS = dict(
    low=0.25,            # threshold bawah (hysteresis): ikut ditandai jika tersambung ke area yakin
    high=0.50,           # threshold atas: piksel yang pasti rusak
    analysis_side=1024,  # resolusi analisis U-Net (piksel, sisi terpanjang)
    dilate_px=1,
    method="Telea",
    radius=3,
    use_clahe=True,
    clip_limit=1.5,
    tile_grid=4,
    strength=0.6,        # campuran hasil CLAHE dengan foto asli (0-1)
    max_side=2000,
)


def load_model(path):
    import tensorflow as tf                      # diimpor di sini agar halaman cepat terbuka
    return tf.keras.models.load_model(path, compile=False)


def decode_image(data):
    """Bytes file -> array RGB uint8 (orientasi EXIF dikoreksi OpenCV)."""
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("File tidak bisa dibaca sebagai gambar.")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def limit_size(image, max_side):
    """Perkecil foto jika sisi terpanjangnya melebihi max_side."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return image
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def predict_probability(model, image, analysis_side=1024):
    """Peta probabilitas rusak (float32, seukuran foto).

    Foto kecil: diubah ke 512x512 (sama seperti training).
    Foto besar: dianalisis per petak 512x512 pada resolusi analysis_side, supaya goresan tipis
    tidak hilang akibat pengecilan berlebihan. Petak saling tumpang tindih lalu digabung.
    """
    h, w = image.shape[:2]

    if max(h, w) <= IMG_SIZE or analysis_side <= IMG_SIZE:
        small = Image.fromarray(image).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        x = np.asarray(small, dtype=np.float32) / 255.0
        prob = model.predict(x[None], verbose=0)[0, :, :, 0]
        return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)

    scale = min(1.0, analysis_side / max(h, w))
    ah, aw = round(h * scale), round(w * scale)
    work = image
    if scale < 1:
        work = np.asarray(Image.fromarray(image).resize((aw, ah), Image.Resampling.BILINEAR))

    stride = IMG_SIZE * 3 // 4                                   # overlap 25%

    def padded(d):
        return IMG_SIZE if d <= IMG_SIZE else IMG_SIZE + -(-(d - IMG_SIZE) // stride) * stride

    ph, pw = padded(ah), padded(aw)
    work = np.pad(work, ((0, ph - ah), (0, pw - aw), (0, 0)), mode="reflect")

    coords = [(y, x) for y in range(0, ph - IMG_SIZE + 1, stride) for x in range(0, pw - IMG_SIZE + 1, stride)]
    tiles = np.stack([work[y:y + IMG_SIZE, x:x + IMG_SIZE] for y, x in coords]).astype(np.float32) / 255.0
    probs = model.predict(tiles, batch_size=4, verbose=0)[..., 0]

    ramp = np.minimum(np.arange(IMG_SIZE) + 1, np.arange(IMG_SIZE)[::-1] + 1).astype(np.float32)
    weight = np.outer(ramp, ramp)                                # bobot kecil di tepi petak
    acc = np.zeros((ph, pw), np.float32)
    wsum = np.zeros((ph, pw), np.float32)
    for (y, x), p in zip(coords, probs):
        acc[y:y + IMG_SIZE, x:x + IMG_SIZE] += p * weight
        wsum[y:y + IMG_SIZE, x:x + IMG_SIZE] += weight
    prob = (acc / wsum)[:ah, :aw]
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def hysteresis_mask(prob, low, high):
    """Piksel >= high pasti rusak. Piksel >= low ikut ditandai hanya jika tersambung ke piksel pasti.
    Cocok untuk goresan panjang: bagian samar di sepanjang garis ikut tertangkap, bintik samar acak tidak."""
    weak = (prob >= low).astype(np.uint8)
    n, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.unique(labels[prob >= high])
    keep = keep[keep > 0]
    return np.isin(labels, keep).astype(np.uint8) * 255


def detect_damage(model, image, low=0.25, high=0.5, dilate_px=1, analysis_side=1024):
    """Foto RGB uint8 -> (mask uint8 seukuran foto [255 = rusak], peta probabilitas)."""
    prob = predict_probability(model, image, analysis_side)
    mask = hysteresis_mask(prob, min(low, high), high)
    if dilate_px > 0:                                            # dilasi morfologi: tebalkan mask
        mask = cv2.dilate(mask, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
    return mask, prob


def heatmap(prob):
    """Peta probabilitas -> gambar RGB berwarna. Akar kuadrat dipakai agar respons samar tetap terlihat."""
    img = cv2.applyColorMap((np.sqrt(np.clip(prob, 0, 1)) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def inpaint(image, mask, method="Telea", radius=3):
    """Tambal area mask. image: RGB uint8, mask: uint8 (255 = ditambal)."""
    if not mask.any():
        return image.copy()
    return cv2.inpaint(image, mask, radius, METHODS[method])


def enhance_contrast(image, clip_limit=1.5, tile_grid=4, strength=0.6):
    """CLAHE pada channel kecerahan (L) agar warna tidak bergeser.

    Grain film ikut terangkat oleh CLAHE, jadi L dihaluskan ringan (bilateral, tepi tetap tajam)
    sebelum CLAHE, lalu hasilnya dicampur dengan L asli sebesar `strength`."""
    l, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2LAB))
    smooth = cv2.bilateralFilter(l, 7, 20, 5)
    eq = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid)).apply(smooth)
    l = cv2.addWeighted(l, 1 - strength, eq, strength, 0)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def overlay_mask(image, mask, color=(228, 0, 124), alpha=0.8):
    """Warnai area rusak. Mask ditebalkan sedikit khusus untuk tampilan agar garis tipis terlihat."""
    grow = max(1, round(max(image.shape[:2]) / 640))
    if grow > 1:
        mask = cv2.dilate(mask, np.ones((grow, grow), np.uint8))
    out = image.copy()
    sel = mask > 0
    out[sel] = (image[sel] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return out


def encode_png(image):
    """Array RGB -> bytes PNG."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return buf.tobytes()