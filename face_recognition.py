import cv2
face_model = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
# this above line is used to call the function of CasCadeClassifier
# this function is used to train the face model of already done in opencv
# human face detection model is already done in opencv

web_camera = cv2.VideoCapture(0)  # this 0 is used to run default camero on system

#check the webcamera is opened successfully
if not web_camera.isOpened():
    print("Error: Could not open the laptop camera")
    exit()
# running camera in a continuous way 
while True:

    # now we have to read the web_camera to read the frame 
    # we use "read()" function which tells two things 1. working status (recording or not) 2 . video recording 

    record_status , video_running = web_camera.read()

    # this gray color is used to convert the video color into gray 
    # because it helps to identify the face easily
    gray = cv2.cvtColor(video_running,cv2.COLOR_BGR2GRAY) 

    # call the face model to identify the face 
    # detectMutliScale helps to identify the video face
    # inside the detectMultiScale -- we call the parameter of "gray" which helps to identify the face correctly
    face  = face_model.detectMultiScale(gray, 1.3,5) # 1.3 - zoom , 5 - times scan to find face

    for (x,y,w,h) in face:        # axis region only x,y h and w is height and width
        cv2.rectangle(video_running, (x,y),(x+w,y+h), (0,200,0),2)
    
    cv2.imshow("Video display and monitoring", video_running)

    #cv2.imshow("Video display and monitoring", gray)  # in this line face detection is very easy 

    if cv2.waitKey(1) == ord("q"):
        break                # waitkey(1) it shows like video running and ord('q') is used to quit the web camera running

web_camera.release()
cv2.destroyAllWindows()


