import cv2
import mediapipe as mp

# ---- setup deteksi tangan pakai mediapipe ----
mp_hands = mp.solutions.hands
detektor_tangan = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# titik id landmark buat tiap jari (ujung, sendi tengah)
JARI = {
    "telunjuk": (8, 6),
    "tengah": (12, 10),
    "manis": (16, 14),
    "kelingking": (20, 18),
}


def jari_terangkat(id_ujung, id_sendi, titik):
    """Jari dianggap berdiri kalau ujungnya lebih tinggi (y lebih kecil) dari sendinya."""
    return titik[id_ujung].y < titik[id_sendi].y


def cek_gestur_peace(titik):
    status = {nama: jari_terangkat(ujung, sendi, titik) for nama, (ujung, sendi) in JARI.items()}

    # peace sign: telunjuk & tengah berdiri, manis & kelingking terlipat
    return status["telunjuk"] and status["tengah"] and not status["manis"] and not status["kelingking"]


def main():
    kamera = cv2.VideoCapture(0)

    while True:
        ok, frame = kamera.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hasil = detektor_tangan.process(frame_rgb)

        ada_peace = False
        if hasil.multi_hand_landmarks:
            for tangan in hasil.multi_hand_landmarks:
                if cek_gestur_peace(tangan.landmark):
                    ada_peace = True
                    break

        # kalau gestur peace kedetek, blur seluruh frame
        if ada_peace:
            frame = cv2.GaussianBlur(frame, (61, 61), 0)

        cv2.imshow("Peace Blur", frame)

        # tekan ESC buat keluar
        if cv2.waitKey(1) & 0xFF == 27:
            break

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()