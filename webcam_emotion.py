import cv2
from fer import FER
import pandas as pd
from datetime import datetime
from collections import deque, Counter


cap = cv2.VideoCapture(0)

detector = FER(mtcnn=False)

logs = []

SMOOTHING_FRAMES = 8
emotion_buffer = deque(maxlen=SMOOTHING_FRAMES)


print("Appuie sur 'q' pour quitter")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = detector.detect_emotions(frame)

    for face in results:
        (x, y, w, h) = face["box"]
        emotions = face["emotions"]

        emotion = max(emotions, key=emotions.get)
        confidence = emotions[emotion]

        emotion_buffer.append(emotion)
        smooth_emotion = Counter(emotion_buffer).most_common(1)[0][0]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        label = f"{smooth_emotion} ({confidence:.2f})"

        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        logs.append([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            smooth_emotion,
            round(confidence, 3)
        ])

    cv2.imshow("Emotion Detection Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(logs, columns=["timestamp", "emotion", "confidence"])
df.to_csv("emotions_log.csv", index=False)

print("Fichier emotions_log.csv sauvegardé ")
