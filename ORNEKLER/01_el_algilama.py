import cv2
import mediapipe as mp
import urllib.request
import os
import time

# Yapay zeka modelini indir
model = "hand_landmarker.task"

if not os.path.exists(model):
    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/"
        "latest/hand_landmarker.task"
    )
    urllib.request.urlretrieve(url, model)

# El tanıma modelini hazırla
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=model
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2
)

detector = mp.tasks.vision.HandLandmarker.create_from_options(
    options
)

# Kamerayı aç
kamera = cv2.VideoCapture(0)

while True:

    basarili, goruntu = kamera.read()

    if not basarili:
        break

    goruntu = cv2.flip(goruntu, 1)

    rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    sonuc = detector.detect_for_video(
        mp_image, time.monotonic_ns() // 1000000
    )

    parmak_sayisi = 0

    for el in sonuc.hand_landmarks:

        # Başparmak kontrolü
        if abs(el[4].x - el[17].x) > abs(el[3].x - el[17].x):
            parmak_sayisi += 1

        # Diğer dört parmağın kontrolü
        for uc in [8, 12, 16, 20]:

            if el[uc].y < el[uc - 2].y:
                parmak_sayisi += 1

        # El üzerindeki noktaları çiz
        yukseklik, genislik, _ = goruntu.shape

        for nokta in el:

            x = int(nokta.x * genislik)
            y = int(nokta.y * yukseklik)

            cv2.circle(
                goruntu, (x, y), 5, (0, 255, 0), -1
            )

    # Parmak sayısını ekrana yazdır
    cv2.putText(
        goruntu,
        f"Parmak Sayisi: {parmak_sayisi}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        (0, 255, 0),
        3
    )

    cv2.imshow("Yapay Zeka - Parmak Sayma", goruntu)

    # Q tuşuna basınca çık
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()
detector.close()
cv2.destroyAllWindows()