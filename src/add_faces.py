# import the necessary packages
import argparse
import time
import cv2
import numpy as np
import os
from pathlib import Path
import glob
import json
import cvgui as cg

from app_config import AppConfig
conf = AppConfig.load(toml_files=['conf.toml']) 


persons = None


def take_picture(frame, pnick, pfull):
    # only the first time: create pdata directory if not exist, add person to json database
    data_fullpath = f"{conf.data_faces_path}/{pnick}"
    Path(data_fullpath).mkdir(parents=True, exist_ok=True)
    if next((item for item in persons['persons'] if item["nickname"] == pnick), None) is None:
        try:
            persons['persons'].append({
                "nickname": pnick,
                "fullname": pfull
                })
            fn = conf.person_db_file
            with open(fn, 'w') as json_file:
                json.dump(persons, json_file, indent=2)
            print(f"💬 person {pnick} ({pfull}) saved in database")
        except Exception as e:
            print("🛑 Cant save new person-db! {}".format(str(e)))
            exit(1)

    # save the frame as new png-image
    cnt_img = len(glob.glob(data_fullpath  + "/*.png"))
    fn = f"{data_fullpath}/{pnick}_{cnt_img + 1}.png"
    cv2.imwrite(fn, frame)
    print(f"💬 new image saved: {fn}")




############################################################
########   M A I N        ##################################
############################################################
# read args
ap = argparse.ArgumentParser()
ap.add_argument("-n", "--nick", required=True, help="The unique nickname/label/id. i.e. p00001")
ap.add_argument("-f", "--full", required=True, help="Fullname. i.e. john doe")
args = vars(ap.parse_args())

# read persons database
try:
    fn = conf.person_db_file
    with open(fn, 'r') as json_file:
        persons = json.load(json_file)
except Exception as e:
    print(f"🛑 Cant load person database from {fn}. Exit.")
    exit(1)
print(f"💬 person database loaded from {fn}")
for p in persons["persons"]:
    print(f" {p["nickname"]}\t{p["fullname"]}")


# load face detector from disk
print("💬 loading face detector...")
protoPath = conf.dnn_path + "/deploy.prototxt"
modelPath = conf.dnn_path +	"/res10_300x300_ssd_iter_140000.caffemodel"
detector = cv2.dnn.readNetFromCaffe(protoPath, modelPath)

# init Window & GUI
cv2.namedWindow(conf.app_name)
gui:cg.Gui = cg.Gui(conf.app_name)
cv2.setMouseCallback(conf.app_name, gui.mouse_update)


# initialize the video stream, then allow the camera sensor to warm up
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


# loop over frames from the video file stream
status_txt = "Waiting..."
while True:
    face_is_good = False    # if true, this frame shows exact one face, big enough to save

    # grab the frame, resize it (keep aspect-ratio) 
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
        status_txt = "I see no face"
    elif len(faces) > 1:
        status_txt = f"I see too many ({len(faces)}) faces"
    else:
        # GOOD, we see exactly ONE face. lets move on
        (x0, y0, x1, y1) = faces[0]
        face_roi = frame[y0:y1, x0:x1]
        (face_roi_h, face_roi_w) = face_roi.shape[:2]

        # ensure the face-roi is large enough (X% from frame-size)
        if face_roi_w * face_roi_h < w * h * conf.face_roi_size_rel:
            status_txt = "You're too small - come closer ;)"
            cv2.rectangle(output_frame, (x0, y0), (x1, y1), (0, 0, 255), 2)
        else:
            cv2.rectangle(output_frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
            status_txt = "PERFECT. Press <space> to take a picture"
            # VERY GOOD: only one face, big enough, is visible on screen
            face_is_good = True


    # render gui and output frame
    gui.set_canvas(output_frame)
    gui.label(status_txt, cg.Point(2, 2), bg=True, font=cg.Font(fontsize=0.8))
    gui.fpscounter(cg.Point(0.05, 0.99,"sw"), font= cg.Font(fontsize=0.6), use_bg=False)
    if gui.button("Quit", cg.Point(0.99, 0.99, 'se')):
        break
    if face_is_good:
        if gui.button("Take a Picture!", cg.Point(5, 30)):
            take_picture(frame, args['nick'], args['full'])


    cv2.imshow(conf.app_name, output_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(' ') and face_is_good:
        take_picture(frame, args['nick'], args['full'])


# exit: do a bit of cleanup
print("Exit.")
cv2.destroyAllWindows()
exit(0)