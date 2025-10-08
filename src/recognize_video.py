# Part 3: https://www.pyimagesearch.com/2018/09/24/opencv-face-recognition/
import numpy as np
import argparse
import pickle
import time
import cv2
import os
import json
from pathlib import Path
import glob
import cvgui as cg

from app_config import AppConfig
conf = AppConfig.load(toml_files=['conf.toml']) 

def predict_nickname(frame, ai_embedder, ai_recognizer, ai_labelencoder):
    # construct a blob for the face ROI, then pass the blob through our face embedding model to obtain the 128-d quantification of the face
    faceBlob = cv2.dnn.blobFromImage(frame, 1.0 / 255, (96, 96), (0, 0, 0), swapRB=True, crop=False)
    ai_embedder.setInput(faceBlob)
    vec = ai_embedder.forward()
    # perform classification to recognize the face
    preds = ai_recognizer.predict_proba(vec)[0]
    j = np.argmax(preds)
    proba = preds[j]
    nickname = ai_labelencoder.classes_[j]

    #print(f"debug: found {nickname} with p={proba}")
    return nickname


def get_fullname(nickname, db) -> str:
    for p in db["persons"]:
        if nickname == p["nickname"]:
            return p["fullname"]
    return "unknown"


# read persons database
try:
    fn = conf.person_db_file
    with open(fn, 'r') as json_file:
        persons = json.load(json_file)
except Exception as e:
    print(f"🛑 Cant load person database {fn}. Exit.")
    exit(1)
print(f"💬 person database loaded from {fn}")
for p in persons["persons"]:
    print(f" {p["nickname"]}\t{p["fullname"]}")

# init Window & GUI
cv2.namedWindow(conf.app_name)
gui:cg.Gui = cg.Gui(conf.app_name)
cv2.setMouseCallback(conf.app_name, gui.mouse_update)


#################################################
## Load AI Models and SVM
print("💬 loading basic ai face-detector 'res10_300x300_ssd_iter_140000.caffemodel'...")
protoPath = conf.dnn_path + "/deploy.prototxt"
modelPath = conf.dnn_path +	"/res10_300x300_ssd_iter_140000.caffemodel"
detector = cv2.dnn.readNetFromCaffe(protoPath, modelPath)

print("💬 loading basic ai face-recognizer 'openface_nn4.small2.v1.t7'...")
embedderPath = conf.dnn_path + "/openface_nn4.small2.v1.t7"
embedder = cv2.dnn.readNetFromTorch(embedderPath)

print("💬 loading own face recognizer / support-vector-machine...")
recognizerfn = conf.data_faces_trainied_models + "/recognizer.pickle"
recognizer = pickle.loads(open(recognizerfn, "rb").read())
labelencoderfn = conf.data_faces_trainied_models + "/labelencoder.pickle"
labelencoder = pickle.loads(open(labelencoderfn, "rb").read())
print(f" I know the face-embeddings of {labelencoder.classes_}")


#################################################
## Start Video Stream
print("💬 starting video stream from webcam #0...")
cap = cv2.VideoCapture(0)
time.sleep(1.0)
if cap.isOpened():
    vid, vidf = cap.read()
    vidh, vidw = vidf.shape[:2]
    print(f" done. Streaming {vidw}x{vidh}px. Press 'q' to quit.")
else:
    print("🛑 cant open Video Device #0")
    exit(1)


#################################################
## Frame Loop
status_txt = "Waiting..."
face_is_checked = False # only check a face on the 1st frame, when  face_is_good. we dont want to re-check the same face every frame
while True:
    face_is_good = False    # if true, current frame shows exact one face, big enough to save or regonize

    # grab the frame, resize it (keep aspect-ratio) and get 
    ret, frame = cap.read()
    output_frame = frame.copy()
    (h, w) = frame.shape[:2]

    # construct a blob from the image and pass it to the OpenCV DNN to detect faces
    imageBlob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0), swapRB=False, crop=False)
    detector.setInput(imageBlob)
    detections = detector.forward()

    # collect all detected faces
    faces = []
    for i in range(0, detections.shape[2]):
        # extract the confidence (i.e., probability) associated with the prediction
        confidence = detections[0, 0, i, 2]
        # filter out weak detections
        if confidence > conf.dnn_min_confidence:
            # extraxt bbox
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            faces.append( [startX, startY, endX, endY] )

    # check, how many faces are visible/detected 
    if len(faces) < 1:
        status_txt = "I see no face :("
    elif len(faces) > 1:
        status_txt = f"I see too many ({len(faces)}) faces :("
    else:
        # GOOD, we see exactly ONE face. lets move on
        (x0, y0, x1, y1) = faces[0]
        face_roi = frame[y0:y1, x0:x1]
        (face_roi_h, face_roi_w) = face_roi.shape[:2]

        # ensure the face-roi is large enough (roi-size in relation to frame-size)
        if face_roi_w * face_roi_h < w * h * conf.face_roi_size_rel:
            status_txt = "You're too small - come closer ;)"
            cv2.rectangle(output_frame, (x0, y0), (x1, y1), (0, 0, 255), 2)
        else:
            cv2.rectangle(output_frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
            status_txt = "Perfect ^^"
            # VERY GOOD: only one face, big enough, is visible on screen
            face_is_good = True


    if not face_is_good:
        face_is_checked = False

    # render gui and output frame
    gui.set_canvas(output_frame)
    gui.label(status_txt, cg.Point(2, 2), bg=True, font=cg.Font(fontsize=0.8))
    gui.fpscounter(cg.Point(0.05, 0.99,"sw"), font= cg.Font(fontsize=0.6), use_bg=False)
    if gui.button("Quit", cg.Point(0.99, 0.99, 'se')):
        break
    if face_is_good:
        if not face_is_checked:
            pnick = predict_nickname(face_roi, embedder, recognizer, labelencoder)
            pfull = get_fullname(pnick, persons)
            face_is_checked = False #True
        if gui.button(f"Hey {pfull}!", cg.Point(5, 30)):
            print(f"🔊 {pnick} / {pfull}")

    cv2.imshow(conf.app_name, output_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if face_is_good and key == ord(' '):
        pnick = predict_nickname(face_roi, embedder, recognizer, labelencoder)
        pfull = get_fullname(pnick, persons)
        print(f"🔊 {pnick} / {pfull}")


#################################################
## End
print("Exit.")
cv2.destroyAllWindows()
exit(0)



# # loop over frames from the video file stream
# while True:
#     # grab the frame, resize it (keep aspect-ratio) and get the image dimensions
#     ret, frame = cap.read()
#     #frame = imutils.resize(frame, width=600)
#     (h, w) = frame.shape[:2]

#     # construct a blob from the image
#     imageBlob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0), swapRB=False, crop=False)
#     # apply OpenCV's deep learning-based face detector to localize faces in the input image
#     detector.setInput(imageBlob)
#     detections = detector.forward()

#     # loop over the detections
#     for i in range(0, detections.shape[2]):
#         # extract the confidence (i.e., probability) associated with the prediction
#         confidence = detections[0, 0, i, 2]
#         # filter out weak detections
#         if confidence > config['dnn_min_confidence']:
#             # compute the (x, y)-coordinates of the bounding box for the face
#             box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
#             (startX, startY, endX, endY) = box.astype("int")
#             # extract the face ROI
#             face = frame[startY:endY, startX:endX]
#             (fH, fW) = face.shape[:2]
#             # ensure the face width and height are sufficiently large
#             if fW < 20 or fH < 20:
#                 continue

#             # construct a blob for the face ROI, then pass the blob through our face
#             # embedding model to obtain the 128-d quantification of the face
#             faceBlob = cv2.dnn.blobFromImage(face, 1.0 / 255, (96, 96), (0, 0, 0), swapRB=True, crop=False)
#             embedder.setInput(faceBlob)
#             vec = embedder.forward()
#             # perform classification to recognize the face
#             preds = recognizer.predict_proba(vec)[0]
#             j = np.argmax(preds)
#             proba = preds[j]
#             nickname = labelencoder.classes_[j]
            
#             # draw the bounding box of the face along with the associated probability
#             text = "{}: {:.2f}%".format(nickname, proba * 100)
#             y = startY - 10 if startY - 10 > 10 else startY + 10
#             cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 0, 255), 2)
#             cv2.putText(frame, text, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
    
#     # update the FPS counter
#     #fps.update()
#     # show the output frame
#     cv2.imshow("Frame", frame)
#     key = cv2.waitKey(1) & 0xFF
#     # if the `q` key was pressed, break from the loop
#     if key == ord("q"):
#         break


# # stop the timer and display FPS information

# # do a bit of cleanup
# time.sleep(1.0)	# is needed?! core-dump otherwise on cv2.destroyAllWindows()
# cv2.destroyAllWindows()