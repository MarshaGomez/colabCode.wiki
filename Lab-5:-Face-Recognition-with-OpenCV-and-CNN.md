# LAB 5: Multimedia Information Retrieval and Computer Vision

## Face Recognition with OpenCV and CNN

### Face detection

OpenCV provides a face detector proposed by Paul Viola and Michael Jones algorithm called CascadeClassifier.

However, in this Lab Session, we will use a more modern approach based on deep learning.


### DNN Face Detector in OpenCV

This model was included in OpenCV from version 3.3. It is based on Single-ShotMultibox detector (SSD) and uses ResNet-10 Architecture as backbone.

The model was trained using images available from the web.

OpenCV provides two models for this face detector

Floating point 16 version of the original caffe implementation (5.4 MB)
8 bit quantized version using Tensorflow ( 2.7 MB )


These types of object detection networks, as well as Yolo, provide bounding-boxes as output instead of a global image classification.


Our network produces an output blob with a shape 1x1xNx7 where:

– N is a number of detections
– and every detection is a vector of values: [batchId, classId, confidence, left, top, right, bottom]

### DNN Face Recognition in OpenCV

We use a pre-trained model called VGGFace2
It is based on Resnet-50 network
It recognizes a set of predefined faces,
But we will use the features extracted from the pool5/7x7_s1 layer, compare them with the Euclidean distance, and exploit an external classifier.

## Exercise 5
Data for the Lab exercises: [Link](https://drive.google.com/u/0/uc?id=1p1KT-zvt6GjbmfP4biJFltIHv0SbGOJO&export=download)
Complete the face detection code
Complete the video stream grabber to implement the face detection
Implement the face recognition using the 1NN classifier
Enhance the 1NN classifier using the average feature of each person in the facial database as a feature (Nearest centroid classifier)

Project Parameters

```py
import cv2
import os
import glob

import numpy as np

from PIL import Image
from IPython.display import clear_output, display
from imutils.video import VideoStream, FileVideoStream
from tqdm.notebook import tqdm


BASE_DIR = '/content/gdrive/My Drive/mircv2021/data/facerecognition'

#Detector parameters
DET_PROTO = BASE_DIR + '/caffe/face_detector/deploy.prototxt'
DET_MODEL = BASE_DIR + '/caffe/face_detector/res10_300x300_ssd_iter_140000_fp16.caffemodel'
DET_LAYER = 'detection_out'
DET_SIZE = (300, 300)
DET_MEAN = (123, 177,104)
DET_THRESHOLD = 0.7

#VGG2 parameters
FEAT_PROTO = BASE_DIR + '/caffe/face_features/resnet50_ft.prototxt'
FEAT_MODEL = BASE_DIR + '/caffe/face_features/resnet50_ft.caffemodel'
FEAT_LAYER = "pool5/7x7_s1"
FEAT_SIZE = (224, 224)
FEAT_MEAN = (91.4953, 103.8827, 131.0912)
PRED_THRESHOLD = 0.7

SRC_FOLDER = BASE_DIR + '/classes'

#k-Nearest Neighbors
VIDEO_PATH = BASE_DIR +  "/videos/dimartedi.mp4"
FRAMES_TO_SKIP = 800

GREEN = (0, 255, 0)
RED = (0, 0, 255)
```

* Face detection. DNNExtractor: face detection + feature extraction

```py
class DNNExtractor:    
    
    def __init__(self, net_proto_path, trained_model_path, size, mean_values=None):
        self.size = size
        self.mean_values = mean_values

        self.net = cv2.dnn.readNetFromCaffe(net_proto_path, trained_model_path)
        # to enable GPU (this won't work on Colab without recompiling opencv)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        
    
    def extract(self, img, layer, normalize=False):
        blob = cv2.dnn.blobFromImage(img, 1.0, self.size, self.mean_values, swapRB=False, crop=False)
        self.net.setInput(blob)
        prob = self.net.forward(layer).flatten()

        if normalize:
            prob /= np.linalg.norm(prob)

        return prob
    
# it creates an instance of the class DNNExtractor
det = DNNExtractor(DET_PROTO, DET_MODEL, DET_SIZE, DET_MEAN)
fe = DNNExtractor(FEAT_PROTO, FEAT_MODEL, FEAT_SIZE, FEAT_MEAN)
```

