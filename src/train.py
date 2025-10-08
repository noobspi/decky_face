# Part 1 and 2 together: See https://www.pyimagesearch.com/2018/09/24/opencv-face-recognition/


import pickle
import json
import glob
import numpy as np
import cv2
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC


from app_config import AppConfig
conf = AppConfig.load(toml_files=['conf.toml']) 

# read persons database
try:
    fn = conf.person_db_file # type: ignore
    with open(fn, 'r') as json_file:
        persons = json.load(json_file)
except Exception as e:
    print(f"🛑 Cant load person database {fn}. Exit.")
    exit(1)
print(f"💬 person database loaded from {fn}")
for p in persons["persons"]:
    print(f" {p["nickname"]}\t{p["fullname"]}")

if len(persons["persons"]) < 2:
    print("🛑 need at least two persons for training!")
    exit(1)


#################################################################
######## PART 1 : extract embeddings
#################################################################

# load our serialized face detector from disk
print("💬 loading face detector ai 'res10_300x300_ssd_iter_140000.caffemodel'...")
protoPath = conf.dnn_path + "/deploy.prototxt"
modelPath = conf.dnn_path +	"/res10_300x300_ssd_iter_140000.caffemodel"
detector = cv2.dnn.readNetFromCaffe(protoPath, modelPath)

# load our serialized face embedding model from disk
print("💬 loading face recognizer ai 'openface_nn4.small2.v1.t7'...")
embedderPath = conf.dnn_path + "/openface_nn4.small2.v1.t7"
embedder = cv2.dnn.readNetFromTorch(embedderPath)

# initialize our lists of extracted facial embeddings and corresponding people names
knownEmbeddings = []
knownNames = []


###########################
## loop through every face-image from every person
total = 0
for i, p in enumerate(persons['persons']):
    nickname     = p['nickname']
    fullname     = p['fullname']
    traindatadir = f"{conf.data_faces_path}/{nickname}"
    trainimages = glob.glob(traindatadir + "/*.png") + glob.glob(traindatadir + "/*.jpg")

    print(f"💬 {i+1}/{len(persons['persons'])} generating embedding-vectors for person '{nickname}' ({fullname})")	
    for j, image_fn in enumerate(trainimages):
        print(f" image {j+1}/{len(trainimages)}: {image_fn}")
        # load the image, resize it to have a width of 600 pixels (while maintaining the aspect ratio), and then grab the image dimensions
        image = cv2.imread(image_fn)
        #image = imutils.resize(image, width=600)
        (h, w) = image.shape[:2]
        
        # construct a blob from the image
        imageBlob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0), swapRB=False, crop=False)
        # apply OpenCV's deep learning-based face detector to localize faces in the input image
        detector.setInput(imageBlob)
        detections = detector.forward()

        # ensure at least one face was found
        if len(detections) > 0:
            # we're making the assumption that each image has only ONE face, so find the bounding box with the largest probability
            i = np.argmax(detections[0, 0, :, 2])
            confidence = detections[0, 0, i, 2]
            # ensure that the detection with the largest probability also means our minimum probability test (thus helping filter out weak detections)
            if confidence > conf.dnn_min_confidence:
                # compute the (x, y)-coordinates of the bounding box for the face
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                # extract the face ROI and grab the ROI dimensions
                face = image[startY:endY, startX:endX]
                (fH, fW) = face.shape[:2]
                # ensure the face width and height are sufficiently large
                if fW < 20 or fH < 20:
                    continue
                # construct a blob for the face ROI, then pass the blob through our face embedding model to obtain the 128-d quantification of the face
                faceBlob = cv2.dnn.blobFromImage(face, 1.0 / 255, (96, 96), (0, 0, 0), swapRB=True, crop=False)
                embedder.setInput(faceBlob)
                vec = embedder.forward()
                # add the name of the person + corresponding face embedding to their respective lists
                knownNames.append(nickname)
                knownEmbeddings.append(vec.flatten())
                #console.print(Pretty(vec.flatten()))
             
                total += 1
# dump the facial embeddings + names to disk
print("💬 serializing the {} generated embedding-vectors for {} persons...".format(total, len(persons['persons'])))
data = {"embeddings": knownEmbeddings, "names": knownNames}
datafn = conf.data_faces_trainied_models + "/embeddings.pickle"
f = open(datafn, "wb")
f.write(pickle.dumps(data))
print (" done. {} written.".format(datafn))
f.close()




#################################################################
######## PART 2 : train model
#################################################################

# encode the labels
print("💬 encoding labels/nicknames...")
labelencoder = LabelEncoder()
labels = labelencoder.fit_transform(data["names"])
print(" done.")

# train the model used to accept the 128-d embeddings of the face and then produce the actual face recognition
print("💬 training recognizer SVM-model...")
recognizer = SVC(C=1.0, kernel="linear", probability=True)
recognizer.fit(data["embeddings"], labels)
print(" done.")

# write the actual face recognition model to disk
print("💬 serializing our own face recognizer...")
recognizerfn = conf.data_faces_trainied_models + "/recognizer.pickle"
f = open(recognizerfn, "wb")
f.write(pickle.dumps(recognizer))
f.close()
print (f" done. {recognizerfn} written.")

# write the label encoder to disk
print("💬 serializing labelencoder...")
labelencoderfn = conf.data_faces_trainied_models + "/labelencoder.pickle"
f = open(labelencoderfn, "wb")
f.write(pickle.dumps(labelencoder))
f.close()
print (f" done. {labelencoderfn} written.")


print("💬 training finished, recognizer and labelencoder written to disk")
exit(0)
