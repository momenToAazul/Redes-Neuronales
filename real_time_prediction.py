import cv2
import numpy as np
import tensorflow as tf
import time

# === Config ===
MODEL_PATH = "modelo01.h5"
CAM_INDEX = 0
USE_DSHOW = True  # En Windows ayuda a abrir la cámara más rápido
INVERT_BIN = True  # True: fondo negro, dígito blanco (MNIST-like)

# === Utilidades estilo MNIST ===
def resize_keep_aspect(img, target_long=20):
    h, w = img.shape
    if h > w:
        new_h = target_long
        new_w = int(round(w * (target_long / h)))
    else:
        new_w = target_long
        new_h = int(round(h * (target_long / w)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

def pad_to_28_and_center(img20):
    """Acolcha a 28x28 y centra por centroide (como los ejemplos clásicos de MNIST)."""
    h, w = img20.shape
    # Pega en un lienzo 28x28
    canvas = np.zeros((28, 28), dtype=np.uint8)
    y0 = (28 - h) // 2
    x0 = (28 - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img20

    # Centrado por centroide usando momentos
    m = cv2.moments(canvas)
    if m["m00"] != 0:
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        shift_x = int(round(14 - cx))
        shift_y = int(round(14 - cy))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, M, (28, 28), flags=cv2.INTER_NEAREST, borderValue=0)
    return canvas

def preprocess_frame(frame, invert=True, show_debug=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Suavizado ligero para reducir ruido
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Umbral adaptado con Otsu
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, bw = cv2.threshold(gray, 0, 255, thresh_type + cv2.THRESH_OTSU)

    # Quitar ruido pequeño
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    # Busca el contorno más grande (asumimos que es el dígito)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, bw, None

    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    # Filtro: si el contorno es muy pequeño versus el frame, ignorar (evita “todo 8” por ruido)
    if area < 150:  # ajusta si hace falta
        return None, bw, None

    x, y, w, h = cv2.boundingRect(cnt)
    digit = bw[y:y + h, x:x + w]

    # Redimensiona manteniendo aspecto a lado mayor=20
    digit20 = resize_keep_aspect(digit, target_long=20)

    # Acolcha a 28x28 y centra por centroide
    canvas28 = pad_to_28_and_center(digit20)

    # Normaliza a [0,1] float32 con fondo negro y trazo blanco (MNIST-like)
    norm = canvas28.astype("float32") / 255.0

    if show_debug:
        cv2.imshow("BW", bw)
        up = cv2.resize(canvas28, (280, 280), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("28x28 (debug)", up)

    # Devuelve también el bbox para dibujar
    return norm, bw, (x, y, w, h)

def draw_prediction(frame, bbox, label, prob):
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 180, 255), 2)
    txt = f"{label}  {prob*100:.1f}%"
    cv2.putText(frame, txt, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 180, 255), 2, cv2.LINE_AA)
    return frame

# === Carga modelo ===
model = tf.keras.models.load_model(MODEL_PATH)

# === Cámara ===
cap_flags = cv2.CAP_DSHOW if USE_DSHOW else 0
cap = cv2.VideoCapture(CAM_INDEX, cap_flags)

if not cap.isOpened():
    # Intento sin flag por si acaso
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError("No pude abrir la cámara.")

print("Controles: q = salir | i = invertir binario (fondo/traZo)")

invert_flag = INVERT_BIN
fps_last = time.time()
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        norm28, bw_dbg, bbox = preprocess_frame(frame, invert=invert_flag, show_debug=True)

        if norm28 is not None and bbox is not None:
            inp = norm28.reshape(1, 28, 28, 1)  # (N, H, W, C)
            preds = model.predict(inp, verbose=0)[0]
            label = int(np.argmax(preds))
            prob = float(np.max(preds))
            frame = draw_prediction(frame, bbox, label, prob)
        else:
            cv2.putText(frame, "No digit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (60, 60, 60), 2, cv2.LINE_AA)

        # Mostrar
        cv2.imshow("Real-time prediction", frame)

        # FPS en título
        now = time.time()
        if now - fps_last >= 0.5:
            fps_last = now

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('i'):
            invert_flag = not invert_flag

except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()
