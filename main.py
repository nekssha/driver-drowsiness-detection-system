import cv2
import os
from keras.models import load_model
import numpy as np
from pygame import mixer
import time

# =============================
# ALARM SETUP
# =============================
mixer.init()
sound = mixer.Sound("alarm.wav")

# =============================
# LOAD HAAR CASCADE FILES
# =============================
face = cv2.CascadeClassifier('haar cascade files/haarcascade_frontalface_alt.xml')
leye = cv2.CascadeClassifier('haar cascade files/haarcascade_lefteye_2splits.xml')
reye = cv2.CascadeClassifier('haar cascade files/haarcascade_righteye_2splits.xml')

# =============================
# LOAD MODEL
# =============================
model = load_model("models/cnncat2.h5")

path = os.getcwd()

# =============================
# CAMERA
# =============================
cap = cv2.VideoCapture(0)

font = cv2.FONT_HERSHEY_COMPLEX_SMALL
count = 0
score = 0
thicc = 2

rpred = [99]
lpred = [99]

# Alarm timer (20 seconds)
last_alarm_time = 0
alarm_interval = 20

# =============================
# MAIN LOOP
# =============================
while True:

    ret, frame = cap.read()
    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face.detectMultiScale(gray, minNeighbors=5, scaleFactor=1.1, minSize=(25, 25))
    left_eye = leye.detectMultiScale(gray)
    right_eye = reye.detectMultiScale(gray)

    cv2.rectangle(frame, (0, height-50), (200, height), (0,0,0), thickness=cv2.FILLED)

    # Face detection
    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(100,100,100),1)

    # Right eye
    for (x,y,w,h) in right_eye:

        r_eye = frame[y:y+h, x:x+w]
        count += 1

        r_eye = cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)
        r_eye = cv2.resize(r_eye,(24,24))
        r_eye = r_eye/255
        r_eye = r_eye.reshape(24,24,-1)
        r_eye = np.expand_dims(r_eye,axis=0)

        rpred = np.argmax(model.predict(r_eye, verbose=0), axis=-1)

        break

    # Left eye
    for (x,y,w,h) in left_eye:

        l_eye = frame[y:y+h, x:x+w]
        count += 1

        l_eye = cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)
        l_eye = cv2.resize(l_eye,(24,24))
        l_eye = l_eye/255
        l_eye = l_eye.reshape(24,24,-1)
        l_eye = np.expand_dims(l_eye,axis=0)

        lpred = np.argmax(model.predict(l_eye, verbose=0), axis=-1)

        break

    # =============================
    # DROWSINESS LOGIC
    # =============================
    if rpred[0]==0 and lpred[0]==0:

        score += 1
        cv2.putText(frame,"Closed",(10,height-20),font,1,(255,255,255),1,cv2.LINE_AA)

    else:

        score -= 1
        cv2.putText(frame,"Open",(10,height-20),font,1,(255,255,255),1,cv2.LINE_AA)

    if score < 0:
        score = 0

    cv2.putText(frame,'Score:'+str(score),(100,height-20),font,1,(255,255,255),1,cv2.LINE_AA)

    # =============================
    # ALARM CONDITION
    # =============================
    if score > 15:

        cv2.imwrite(os.path.join(path,'image.jpg'),frame)

        current_time = time.time()

        if current_time - last_alarm_time > alarm_interval:
            try:
                sound.play()
                last_alarm_time = current_time
            except:
                pass

        if thicc < 16:
            thicc += 2
        else:
            thicc -= 2
            if thicc < 2:
                thicc = 2

        cv2.rectangle(frame,(0,0),(width,height),(0,0,255),thicc)

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
