"""
collect_data.py
================
Langkah 1: Mengumpulkan data latih.

Cara pakai:
    python collect_data.py --label A --jumlah 200

Setiap kali dijalankan, kamu memberi satu LABEL (nama gestur/isyarat, misal
huruf "A", kata "HALO", "TERIMA_KASIH", dsb). Program akan mengambil
landmark tangan dari webcam dan menyimpannya ke file data/dataset.csv.

Ulangi perintah ini untuk setiap gestur yang ingin dikenali, dengan LABEL
berbeda-beda. Semakin banyak sampel (jumlah) dan semakin bervariasi posisi
tangan (jarak ke kamera, sedikit rotasi, pencahayaan), semakin akurat model
nantinya.

Tombol saat program berjalan:
    SPASI  -> mulai/berhenti merekam sampel untuk label ini
    ESC    -> keluar
"""

import argparse
import csv
import os
import time

import cv2
import mediapipe as mp

DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "dataset.csv")


def landmarks_to_row(hand_landmarks, label):
    """Ubah 21 titik landmark (x, y, z) jadi satu baris angka + label.

    Dinormalisasi relatif terhadap titik pergelangan tangan (landmark ke-0)
    supaya posisi tangan di frame tidak memengaruhi hasil, hanya bentuknya.
    """
    base_x = hand_landmarks.landmark[0].x
    base_y = hand_landmarks.landmark[0].y
    base_z = hand_landmarks.landmark[0].z

    row = []
    for lm in hand_landmarks.landmark:
        row.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])
    row.append(label)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--label", required=True, help="Nama gestur, misal: A, HALO, TERIMA_KASIH")
    parser.add_argument("-n", "--jumlah", type=int, default=200, help="Jumlah sampel yang ingin direkam")
    parser.add_argument("-k", "--kamera", type=int, default=0, help="Index kamera (default 0)")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    file_exists = os.path.isfile(DATA_FILE)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(args.kamera)
    if not cap.isOpened():
        print("ERROR: Kamera tidak bisa dibuka. Cek koneksi/izin kamera.")
        return

    recording = False
    collected = 0

    with open(DATA_FILE, "a", newline="") as f, mp_hands.Hands(
        min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=1
    ) as hands:
        writer = csv.writer(f)
        if not file_exists:
            header = []
            for i in range(21):
                header += [f"x{i}", f"y{i}", f"z{i}"]
            header.append("label")
            writer.writerow(header)

        print(f"Merekam label: {args.label}. Tekan SPASI untuk mulai/berhenti, ESC untuk keluar.")

        while collected < args.jumlah:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: Gagal membaca frame dari kamera.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    if recording:
                        row = landmarks_to_row(hand_landmarks, args.label)
                        writer.writerow(row)
                        collected += 1
                        time.sleep(0.03)  # jeda kecil supaya sampel bervariasi, bukan duplikat identik

            status = "MEREKAM" if recording else "JEDA (tekan SPASI)"
            cv2.putText(frame, f"Label: {args.label}  |  {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Sampel: {collected}/{args.jumlah}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Rekam Data - Sign Translator", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32:  # SPASI
                recording = not recording

    cap.release()
    cv2.destroyAllWindows()
    print(f"Selesai. Total sampel terkumpul untuk '{args.label}': {collected}")
    print(f"Data tersimpan di: {DATA_FILE}")


if __name__ == "__main__":
    main()
