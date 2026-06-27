import cv2
import time #Used to calculate FPS (frames per second)
from collections import deque #Stores last 20 predictions of age and gender

# ---------------- FACE DETECTION ----------------
def faceBox(faceNet, frame, conf_threshold=0.7):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                 [104, 117, 123], swapRB=False)
    faceNet.setInput(blob)
    detections = faceNet.forward() #dcnn

    boxes = []
    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            boxes.append([x1, y1, x2, y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 1)
    return frame, boxes


# ---------------- AGE RANGE → EXACT AGE ----------------
ageMap = {
    '(0-2)': 1,
    '(4-6)': 5,
    '(8-12)': 10,
    '(15-20)': 18,
    '(20-25 )': 22,
    '(25-32)': 28,
    '(38-43)': 40,
    '(48-53)': 50,
    '(60-100)': 70
}


# ---------------- MODEL FILES ----------------
faceNet = cv2.dnn.readNet("opencv_face_detector_uint8.pb", #loads a deep neural network face detector
                          "opencv_face_detector.pbtxt")
ageNet = cv2.dnn.readNet("age_net.caffemodel",  #dcnn
                         "age_deploy.prototxt")
genderNet = cv2.dnn.readNet("gender_net.caffemodel", #dcnn
                            "gender_deploy.prototxt")

MODEL_MEAN_VALUES = (78.42, 87.76, 114.89)

ageList = list(ageMap.keys())
genderList = ['Male','Female']

# ---------------- PER FACE MEMORY ----------------
memory = {}

# ---------------- VIDEO ----------------
cap = cv2.VideoCapture(0)
padding = 20
prevTime = 0

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame, faces = faceBox(faceNet, frame)

    for i, box in enumerate(faces):
        if i not in memory:
            memory[i] = {
                "age": deque(maxlen=20),
                "gender": deque(maxlen=20)
            }

        x1, y1, x2, y2 = box
        face = frame[max(0,y1-padding):min(y2+padding,frame.shape[0]),
                     max(0,x1-padding):min(x2+padding,frame.shape[1])]

        blob = cv2.dnn.blobFromImage(face, 1.0, (227,227),
                                     MODEL_MEAN_VALUES, swapRB=False)

        # Gender
        genderNet.setInput(blob)
        gPred = genderNet.forward()[0]    # DCNN processes the face image here
        gIdx = gPred.argmax()
        gConf = gPred[gIdx] * 100

        # Age
        ageNet.setInput(blob)
        aPred = ageNet.forward()[0] # forward() performs the forward pass through the Deep CNN layers to produce predictions.
        aIdx = aPred.argmax()
        aConf = aPred[aIdx] * 100

        memory[i]["gender"].append(gIdx)
        memory[i]["age"].append(aIdx)

        finalGenderIdx = max(set(memory[i]["gender"]),
                             key=memory[i]["gender"].count)
        finalAgeIdx = max(set(memory[i]["age"]),
                          key=memory[i]["age"].count)

        gender = genderList[finalGenderIdx]
        ageRange = ageList[finalAgeIdx]
        exactAge = ageMap[ageRange]

        # ---- HONEST UNCERTAINTY ----
        if gConf < 75:
            gender = "Uncertain"

        label = f"ID {i+1}: {gender}, Age ~{exactAge}"

        cv2.rectangle(frame, (x1,y1-30), (x2,y1), (0,255,0), -1)
        cv2.putText(frame, label, (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255,255,255), 2)

    # FPS
    now = time.time()
    fps = 1/(now-prevTime) if prevTime else 0
    prevTime = now

    cv2.putText(frame, f"FPS: {int(fps)}",
                (20,40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0,255,255), 2)

    cv2.putText(frame, "Live only. No data stored.",
                (20, frame.shape[0]-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255,255,255), 1)

    cv2.imshow("Age & Gender Estimation", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()