# LAB 5: Multimedia Information Retrieval and Computer Vision

## Face Recognition with OpenCV and CNN

### Face detection

* `OpenCV` provides a face detector proposed by Paul Viola and Michael Jones algorithm called `CascadeClassifier`, using a more modern approach based on deep learning.

#### DNN Face Detector in OpenCV

* This model was included in OpenCV from version 3.3. It is based on `Single-ShotMultibox detector` (SSD) and uses ResNet-10 Architecture as backbone.
* The model was trained using images available from the web.
* OpenCV provides two models for this face detector
  * Floating point 16 version of the original caffe implementation (5.4 MB)
  * 8 bit quantized version using Tensorflow (2.7 MB)
* These types of object detection networks, as well as Yolo, provide bounding-boxes as output instead of a global image classification.
* Our network produces an output blob with a shape 1x1xNx7 where:
  * N is a number of detections
  * Every detection is a vector of values: `[batchId, classId, confidence, left, top, right, bottom]`
* We use a pre-trained model called `VGGFace2`
* It is based on Resnet-50 network
* It recognizes a set of predefined faces, but we will use the features extracted from the `pool5/7x7_s1` layer, compare them with the Euclidean distance, and exploit an external classifier.

![EuclideanDistance](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/EuclideanDistance.PNG)

## Exercise 5
* Data for the Lab exercises: [Link](https://drive.google.com/u/0/uc?id=1p1KT-zvt6GjbmfP4biJFltIHv0SbGOJO&export=download)
* Exercise done: [Link](https://github.com/MarshaGomez/collabCode/blob/main/Code/Exercise5.ipynb)
* Complete the face detection code
* Complete the video stream grabber to implement the face detection
* Implement the face recognition using the 1NN classifier
* Enhance the 1NN classifier using the average feature of each person in the facial database as a feature (The Nearest centroid classifier)

* Implement a face function recognizer image.

```py
#TODO: STEP 1 - Detection

#detection is a vector of values
#please note that the detection coordinates are normalized. Revert back to the original coordinate system before putting them on the faces
#[batchId, classId, confidence, left, top, right, bottom]
def detect(img):
  bbs = det.extract(img, DET_LAYER)
  bbs = bbs.reshape(-1, 7)  # one detection per row
  h,w, _ = img.shape
    
  faces = []

  for batch_id, class_id, confidence, left, top, right, bottom in bbs:
    #check if the confidence value <  DET_THRESHOLD
    #determine points p0 and p1, i.e. the top left and bottom right vertex of the BB, with respect to the original coordinates from the normalized dimensions: left, top, right, bottom 

  return faces
```

* Test the face detecting function

```py
#TODO: STEP 2 - Bounding Boxes
img = cv2.imread(os.path.join(BASE_DIR, 'lenna.jpg'))
faces = detect(img)
#for each face use highlight function to draw the face BB
#call display_img to display the detected faces
```

* Faces Features extraction. This function extract all the descriptions and ids from the main folder.

```py
def extract_features(img_folder):
    # find all jpgs inside a subfolder
    img_paths = glob.glob(SRC_FOLDER + "/*/*.jpg")
    img_paths = sorted(img_paths)

    # get the id from filename: 22301.lavia.jpg --> lavia
    ids = [os.path.basename(path).split('.')[1] for path in img_paths]

    # extract features
    descs = [fe.extract(cv2.imread(path), FEAT_LAYER, normalize=True) for path in tqdm(img_paths)]

    return np.array(descs), np.array(ids)

descs, ids = extract_features(SRC_FOLDER)
```

* We use a simple *1NN classifier* based on *CNN* features:
  * As prediction, it takes the face nearest to the query

![Clustering](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/Clustering.PNG)

* Face Detection and Recognition in video. The video grabber with face detection

* Implement a search to find the nearest faces to the query and return the first results (tuple)

```py
#TODO: STEP 3 - 1NN Classifier

class OneNNClassifier:
    
  def __init__(self, ids, descs):
      self.ids = ids
      self.descs = descs

  def predict(self, queryF):
    #evaluate the dot products between descs and queryF
    #To sort the results create a zip between dot products and ids
    #then call the sorted function to sort them
    #return just the first result of the results list
    return res

classifier = OneNNClassifier(ids, descs)
```
* Complete the Video Grabber

```py
#TODO: STEP 4 - Video face detection & recognition

def play_video(video_path, classifier):
  frame_count = 0

  print("[INFO] starting " + video_path)
  #vs = VideoStream(src=0).start() #webcam
  vs = FileVideoStream(video_path).start()

  # loop over frames from the video file stream
  while vs.more():

      # grab the frame from the threaded video stream
      frame = vs.read()

      if frame_count % FRAMES_TO_SKIP == 0:
          bb_color = GREEN
          detected_faces = detect(frame)
          #foreach detected face
            #get the image ROI
            #extract face features
            #classify
            #highlight the detected face
          display_img(frame)
          
      frame_count += 1

play_video(VIDEO_PATH, classifier)
```

* The Nearest centroid classifier: For each person in the database take the average of all the features of that person (centroid) as a single feature: a more efficient, effective and robust solution to the unbalanced number of examples in the classes.

```py
#TODO: STEP 5 -  Nearest centroid classifier

mean_descs = None
mean_ids = None

#evaluate the mean feature for each class
#set the class ids

#init OneNNClassifier to make use of mean features
nearest_centroid_classifier = OneNNClassifier(mean_ids, mean_descs)
play_video(VIDEO_PATH, nearest_centroid_classifier)
```

* Extra activity: Print the confidence of recognition as simply the feature
similarity with the query, if we are below a certain threshold put the label `«UNKNOWN»` and draw the bounding box in red.


