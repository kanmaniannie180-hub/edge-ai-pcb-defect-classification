"""Cheap image-style features (no defect semantics): intensity histogram, contrast, gradient energy, FFT band energy."""
import numpy as np, cv2

def style_vec(path):
    g = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    hist = np.histogram(g, bins=16, range=(0, 255))[0] / g.size
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    F = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))); yy, xx = np.indices(F.shape)
    r = np.hypot(yy - 64, xx - 64); bands = [F[(r >= a) & (r < b)].mean() for a, b in [(1, 4), (4, 10), (10, 24), (24, 48), (48, 64)]]
    return np.concatenate([hist, [g.mean() / 255, g.std() / 255, np.abs(gx).mean() / 255, np.abs(gy).mean() / 255,
                                  np.abs(gx).mean() / (np.abs(gy).mean() + 1e-3)], np.log1p(bands)])
