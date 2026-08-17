"""
translate.py
============
Langkah 3: Menjalankan penerjemah bahasa isyarat secara real-time.

Cara pakai:
    python translate.py

Fitur:
- Mendeteksi tangan lewat kamera (MediaPipe).
- Mengklasifikasikan gestur memakai model hasil train_model.py.
- Menampilkan teks hasil terjemahan di layar (untuk kamu baca sendiri).
- Menyusun teks yang stabil menjadi "kalimat" dan mengucapkannya lewat
  text-to-speech (pyttsx3) supaya lawan bicara yang tidak paham bahasa
  isyarat bisa mendengarnya.

Tombol saat program berjalan:
    SPASI -> ucapkan/commit kalimat yang sedang tersusun, lalu mulai kosong lagi
    c     -> hapus kalimat yang sedang tersusun tanpa mengucapkan
    ESC   -> keluar
"""

import os
import time
from collections import deque, Counter

import cv2
import joblib
import mediapipe as mp
import pyttsx3

MODEL_FILE = os.path.join("model", "gesture_model.joblib")
LABELS_FILE = os.path.join("model", "labels.joblib")

# Berapa lama (detik) gestur yang sama harus stabil sebelum dianggap valid,
# supaya tidak salah tangkap gestur transisi antar-huruf/kata.
STABLE_SECONDS = 0.8
CONFIDENCE_THRESHOLD = 0.75


def landmarks_to_features(hand_landmarks):
    base_x = hand_landmarks.landmark[0].x
    base_y = hand_landmarks.landmark[0].y
    base_z = hand_landmarks.landmark[0].z
    feats = []
    for lm in hand_landmarks.landmark:
        feats.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])
    return feats


def main():
    if not os.path.isfile(MODEL_FILE):
        print("ERROR: Model belum ada. Jalankan collect_data.py lalu train_model.py dulu.")
        return

    model = joblib.load(MODEL_FILE)

    tts = pyttsx3.init()
    tts.setProperty("rate", 165)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Kamera tidak bisa dibuka.")
        return

    sentence = ""
    last_committed_label = None
    recent_predictions = deque(maxlen=15)
    stable_since = None
    current_stable_label = None
    display_prediction = ""

    with mp_hands.Hands(
        min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=1
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Gagal membaca frame dari kamera.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            predicted_label = None
            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    feats = landmarks_to_features(hand_landmarks)
                    proba = model.predict_proba([feats])[0]
                    best_idx = proba.argmax()
                    confidence = proba[best_idx]
                    label = model.classes_[best_idx]
                    if confidence >= CONFIDENCE_THRESHOLD:
                        predicted_label = label
                        display_prediction = f"{label} ({confidence*100:.0f}%)"
                    else:
                        display_prediction = f"? ({confidence*100:.0f}%)"

            # Logika stabilisasi: gestur harus bertahan STABLE_SECONDS sebelum
            # otomatis ditambahkan ke kalimat, supaya tidak "nembak" salah saat
            # tangan masih bergerak/transisi.
            now = time.time()
            if predicted_label is not None:
                if predicted_label != current_stable_label:
                    current_stable_label = predicted_label
                    stable_since = now
                elif (now - stable_since) >= STABLE_SECONDS and predicted_label != last_committed_label:
                    sentence += (" " if sentence and len(predicted_label) > 1 else "") + predicted_label
                    last_committed_label = predicted_label
                    stable_since = now  # cegah spam penambahan berulang
            else:
                current_stable_label = None
                stable_since = None
                last_committed_label = None

            # Tampilan di layar
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (0, 0, 0), -1)
            cv2.putText(frame, f"Deteksi: {display_prediction}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Kalimat: {sentence}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Penerjemah Bahasa Isyarat", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32:  # SPASI -> ucapkan kalimat
                if sentence.strip():
                    tts.say(sentence.strip())
                    tts.runAndWait()
                sentence = ""
                last_committed_label = None
            elif key == ord("c"):  # hapus kalimat
                sentence = ""
                last_committed_label = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
