# import cv2
# import numpy as np
# import face_recognition as fr
# import os

# from face_recognition.api import face_distance

# video_capture = cv2.VideoCapture(0) # Ensure video_capture is defined

# while True:
#   ret,frame = video_capture.read()   # it returns the result of video captruing (1,0) is(work,not work) and images
#   # FIX: Check if the frame was successfully captured
#   if not ret:
#       print("Failed to grab frame or video completed.")
#       break # Exit the loop safely

#     # This line is now safe from NoneType errors
#   rgb_frame = frame[:,:,::-1]
#   face_locations = fr.face_locations(rgb_frame)
#   face_encodings = fr.face_encodings(rgb_frame,face_locations)

#   for(top,right,bottom,left),face_encoding in zip(face_locations,face_encodings):
#     matches = fr.compare_faces(known_face_encoding,face_encoding)
#     name = "unknown"
#     face_distance = fr.face_distance(known_face_encoding,face_encoding)

#     match_index = np.argmin(face_distance)

#     if matches[match_index]:
#       name = known_face_names[match_index]
#     cv2.rectangle(frame,(left,top),(right,bottom),(0,0,255),2)
#     cv2.rectangle(frame,(left,bottom-35),(right,bottom),(0,0,255),cv2.FILLED)
#     font = cv2.FONT_HERSHEY_SIMPLEX
#     cv2.putText(frame,name,(left+6,bottom-6),font,1.0,(255,255,255),1)

#   cv2.imshow("Webcam Face Recognition",frame)

#   if cv2.waitKey(1) & 0xFF == ord("q"):
#     break

# video_capture.release()
# cv2.destroyAllWindows()


import os
import cv2
import numpy as np
import face_recognition as fr

# =====================================================================
# STEP 1: LOAD AND VALIDATE KNOWN REFERENCE FACE
# =====================================================================
known_face_encodings = []
known_face_names = []

while True:
    print("👇 ATTENTION: TYPE INSIDE YOUR TERMINAL/CONSOLE BELOW 👇")
    file_name = input("Enter the path/filename of the human face image (e.g. face.jpg): ").strip()

    if not os.path.exists(file_name):
        print(f"❌ Error: The file '{file_name}' does not exist. Please check the spelling and try again.\n")
        continue

    print("Analyzing image for human faces...")
    try:
        # Load image and explicitly convert it to RGB format safely
        image = fr.load_image_file(file_name)
        encodings = fr.face_encodings(image)
    except Exception as e:
        print(f"❌ Error reading file: {e}. Please ensure it is a valid image file.\n")
        continue

    if len(encodings) > 0:
        known_face_encodings.append(encodings[0])  
        person_name = input("Enter the name of this person: ").strip()
        known_face_names.append(person_name)
        print(f"✅ Success! {person_name}'s face detected and stored.\n")
        break
    else:
        print("❌ No human face detected in this image. Please choose a different image.\n")

# =====================================================================
# STEP 2: INITIALIZE WEBCAM LOOP WITH LAG OPTIMIZATIONS
# =====================================================================
print("\n🖥️ Opening webcam window... Click on the video window and press 'q' to quit.")
video_capture = cv2.VideoCapture(0)

# Performance helper variables
process_this_frame = True
face_locations = []
face_encodings = []
face_names = []

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("Failed to grab frame. Exiting webcam feed.")
        break

    # Only process every other frame to completely eliminate lag
    if process_this_frame:
        # Resize frame to 1/4 size for blazing fast processing speeds
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        
        # FIX: Safe, memory-contiguous conversion from BGR to RGB
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        # Find faces in the downscaled image
        face_locations = fr.face_locations(rgb_small_frame)
        face_encodings = fr.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            name = "Unknown"
            matches = fr.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
            face_distances = fr.face_distance(known_face_encodings, face_encoding)

            if len(face_distances) > 0:
                match_index = np.argmin(face_distances)
                if matches[match_index]:
                    name = known_face_names[match_index]
            face_names.append(name)

    # Toggle the frame skipper switch for the next loop pass
    process_this_frame = not process_this_frame

    # Draw the UI graphics over the full-sized display frame
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Scale coordinates back up by 4x to match the original display size
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw box and label banner
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

    # Render smooth live video
    cv2.imshow("Webcam Face Recognition", frame)

    # Check if 'q' key is pressed inside the active GUI window
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()
print("Application shut down cleanly.")

