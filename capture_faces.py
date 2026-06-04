import cv2

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

face_id = input("Enter User ID: ")

cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

count = 0

while True:

    ret, img = cam.read()

    if not ret:
        print("Cannot read frame")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        1.3,
        5
    )

    for (x, y, w, h) in faces:

        cv2.rectangle(
            img,
            (x, y),
            (x+w, y+h),
            (255, 0, 0),
            2
        )

        count += 1

        cv2.imwrite(
            f"dataset/User.{face_id}.{count}.jpg",
            gray[y:y+h, x:x+w]
        )

    cv2.imshow("Face Capture", img)

    k = cv2.waitKey(100)

    if k == 27:
        break

    elif count >= 30:
        break

cam.release()
cv2.destroyAllWindows()

print("Dataset Created Successfully")