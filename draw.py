from cvzone.HandTrackingModule import HandDetector
import cv2
import numpy as np

# Initialize
prev_point = None
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

ret, img = cap.read()
canvas = np.zeros_like(img)  
color = (0, 0, 255)  # Default: Red

detector = HandDetector(detectionCon=0.8, maxHands=1)

while True:
    ret, img = cap.read()
    img = cv2.flip(img, 1)  # Mirror effect
    hands, img = detector.findHands(img, flipType=False)

    if hands:
        lmlist = hands[0]['lmList']

        # Finger landmarks
        thumb_tip = lmlist[4][:2]
        index_tip = lmlist[8][:2]
        middle_tip = lmlist[12][:2]
        ring_tip = lmlist[16][:2]
        pinky_tip = lmlist[20][:2]
        pinky_start = lmlist[17][:2]

        # Smooth movement
        index_tip = (int(index_tip[0] * 0.85 + prev_point[0] * 0.15),
                     int(index_tip[1] * 0.85 + prev_point[1] * 0.15)) if prev_point else index_tip

        # Distances for gestures
        distance, info, img = detector.findDistance(thumb_tip, index_tip, img)
        distance_green, info, img = detector.findDistance(thumb_tip, middle_tip, img)
        distance_blue, info, img = detector.findDistance(thumb_tip, ring_tip, img)
        distance_yellow, info, img = detector.findDistance(thumb_tip, pinky_tip, img)
        distance_reset, info, img = detector.findDistance(thumb_tip, pinky_start, img)

        # Change colors
        if distance_green < 50:
            color = (0, 255, 0)
        elif distance_blue < 50:
            color = (255, 0, 0)
        elif distance_yellow < 50:
            color = (0, 255, 255)
        elif distance_reset < 50:
            color = (0, 0, 255)

        # Drawing
        if distance < 50:
            if prev_point is None:
                prev_point = index_tip
            cv2.line(canvas, prev_point, index_tip, color, 3)
            prev_point = index_tip
        if distance > 80:
            prev_point = None

        # Eraser gesture (open hand)
        if (lmlist[4][0] > lmlist[3][0] and lmlist[8][1] < lmlist[7][1] and
            lmlist[12][1] < lmlist[11][1] and lmlist[16][1] < lmlist[15][1] and
            lmlist[20][1] < lmlist[19][1]):
            cv2.circle(canvas, index_tip, 40, (0, 0, 0), -1)

        # Reset canvas (fist)
        if (lmlist[8][1] > lmlist[6][1] and lmlist[12][1] > lmlist[10][1] and
            lmlist[16][1] > lmlist[14][1] and lmlist[20][1] > lmlist[18][1] and
            lmlist[4][0] < lmlist[2][0]):
            canvas = np.zeros_like(img)

    # Merge canvas with video feed
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    inv = cv2.bitwise_not(mask)
    bg = cv2.bitwise_and(img, img, mask=inv)
    fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    img = cv2.add(bg, fg)

    cv2.imshow("Air Drawing", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
