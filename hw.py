import cv2

pixel = cv2.imread("L.6/gphto.jpg") 
classifier = cv2.CascadeClassifier("L.6/haarcascade_fullbody.xml")
pixels = cv2.cvtColor(pixel, cv2.COLOR_BGR2GRAY)
videos = classifier.detectMultiScale(pixels,minNeighbors=3)

for x, y, w, h in videos:
    cv2.rectangle(pixel, (x, y), (x+w, y+h), (0, 255, 255), 2)

cv2.imshow("Screen", pixel)
cv2.waitKey(0)
cv2.destroyAllWindows()
