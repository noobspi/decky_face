import cv2


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: cant open Video Device #0")
    exit(1)

while True:
    ret, frame = cap.read()
    cv2.imshow('SteamDeck-OpenCV. Press "q" to quit.', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

