# LAB 2: Multimedia Information Retrieval and Computer Vision

## Content Based Image Retrieval Sequential Search
### Global Feature Sequential Search

When data items are stored in a collection such as a list, we say that they have a linear or sequential relationship. Each data item is stored in a position relative to the others. In Python lists, these relative positions are the index values of the individual items. Since these index values are ordered, it is possible for us to visit them in sequence. This process gives rise to our first searching technique, the sequential search. On this exercise we want to develop a simple Content-Based Image Retrieval System using sequential search and global features using the Deep Convolutional Neural Network features by exploiting the DNN module of OpenCV.

### What is OpenCV?

* Computer vision and machine learning software library
* Written natively in C++
* Interfaces for C++, C, Python, Java and MATLAB
* These algorithms can be used to detect and recognize faces, identify objects, classify human actions in videos, track camera movements, track moving objects, extract 3D models of objects, produce 3D point clouds from stereo cameras, stitch images together to produce a high resolution image of an entire scene, find similar images from an image database, etc. 
* You can read more about [OpenCV](https://opencv.org/about/).

### Deep Convolutional Neural Network features

* Deep CNN are CNN composed of several layers.
* A well-known CNN is AlexNet.
  * AlexNet was trained to recognize `1 000` concepts from ImageNet
  * If two similar images are given in input to the AlexNet, the states of internal layers of the net are similar as well.
 * Usually, the floating point vector must be normalized to unit length and then are compared using the L2 distance

![DCNN](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/DCNN.PNG)

### AlexNet

* Using the rectified linear units (ReLUs) activation functions 75% of the component of these vectors are 0.0

![alexnet](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/alexnet.PNG)


*Credit: Zhu, Haigang, et al. "Orientation robust object detection in aerial images using deep convolutional neural network." Image Processing (ICIP), 2015 IEEE International Conference on. IEEE, 2015.*

## Dummy example step by step

* Data for the Lab exercises: [Link](https://drive.google.com/u/0/uc?id=1p1KT-zvt6GjbmfP4biJFltIHv0SbGOJO&export=download)
* Dummy exercise done: [Link](https://github.com/MarshaGomez/collabCode/blob/main/Code/Dummy2.ipynb)
* For start, download the data for this exercise, create the base folder mircv2021 on the root of your drive.
* Then, mount your drive in [Google Colab](https://colab.research.google.com/)

```py
#MIRCV 2021
from google.colab import drive
drive.mount('/content/gdrive')
```

* On this section we will create a feature extraction and comparison witth OpenCV DNN. Install OpenCV-python

```py
!pip install opencv-python==4.4.0.46
```

* Showing images in the cell outputs (Jupyter Notebooks / Google Colab)

```py
import os
import cv2
import numpy as np

# for showing images in the cell outputs (Jupyter Notebooks / Google Colab)
from IPython.display import display
from ipywidgets import Image

BASE_DIR = '/content/gdrive/My Drive/mircv2021'
DEEP_PROTO = BASE_DIR + '/data/caffe/train_val.prototxt'
DEEP_MODEL = BASE_DIR + '/data/caffe/bvlc_reference_caffenet.caffemodel'
SRC_FOLDER = BASE_DIR + '/data/coco_img'

DEEP_LAYER = 'relu7'
SIZE = (227, 227)
MEAN_VALUES = (104, 117, 123)  # BGR

K = 10

print("Done. Files configurated")
```

* Displaying an image

```py
# Display images

filename = "000000000724.jpg"

image1 = os.path.join(SRC_FOLDER, filename)
display(Image.from_file(image1, width=300, height=400))
```

* OpenCV DNN:
  * The OpenCV Deep-Neural Network (DNN) is a module for inference in deep networks.
  * It is easy to use and it is a great way to get started with computer vision and inferencing.
  * OpenCV DNN supports many frameworks, such as:
    * Caffe
    * TensorFlow
    * Torch
    * Darknet
    * Models in ONNX format
  * Currently, OpenCV does not provide any way to train a DNN.
* Feature extraction and flattening

```py
# Feature extraction
# Extract the features
img1 = cv2.imread(image1)
net = cv2.dnn.readNetFromCaffe(DEEP_PROTO, DEEP_MODEL)
blob1 = cv2.dnn.blobFromImage(img1, 1.0, SIZE, MEAN_VALUES, swapRB=False, crop=False)
net.setInput(blob1)
prob1 = net.forward(DEEP_LAYER)
print(prob1)
print(prob1.shape)

# Flattening into a vector
prob1 = prob1.flatten()
print(prob1)
print(prob1.shape)
```

* Normalization and dot product

![normalization](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/normalization.PNG)


```py
# Normalization

prob1 = prob1/np.linalg.norm(prob1)
print(prob1)
```

* Self-similarity

![self-similarity](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/self-similarity.PNG)

```py
# Self-similarity

s = np.dot(prob1,prob1)
print(s)
```

* Normalization and dot product again with another image

![normalization](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/normalization.PNG)

```py
# Similarity

filename = "000000001268.jpg"

image2 = os.path.join(SRC_FOLDER, filename)
display(Image.from_file(image2,width=300, height=400))

img2 = cv2.imread(image2)

blob2 = cv2.dnn.blobFromImage(img2, 1.0, SIZE, MEAN_VALUES, swapRB=False, crop=False)
net.setInput(blob2)
prob2 = net.forward(DEEP_LAYER)
prob2 = prob2.flatten()
prob2 = prob2/np.linalg.norm(prob2)

s = np.dot(prob1,prob2)
print(s)
```

## Exercise 2

* Data for the Lab exercises: [Link](https://drive.google.com/u/0/uc?id=1p1KT-zvt6GjbmfP4biJFltIHv0SbGOJO&export=download)
* Exercise done: [Link](https://github.com/MarshaGomez/collabCode/blob/main/Code/Exercise2.ipynb)
* Extract the features of all images in folder *SRC_FOLDER* and for a given image query return the ranked list of the top-k similar images.
  * Complete the class *DNNExtractor*
    * It is a class for extracting features from an image via GPU

```py
class DNNExtractor:    
    
    def __init__(self, net_proto_path, trained_model_path, size, mean_values=None):
        self.size = size
        self.mean_values = mean_values
        #TODO
        #Load Caffe Weights
        
        # to enable GPU (this won't work on Colab without recompiling opencv)
        #self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        #self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
    
    def extract(self, img_file, layer, normalize=False):
        #TODO
        #Load img_file and extract fetures calling DNN 
        #normalize fetaures if normalize = True
        #return the features
        return #TODO
    
# it creates an instance of the DNNExtractor class
dnn = DNNExtractor(DEEP_PROTO, DEEP_MODEL, SIZE, MEAN_VALUES)
```  
       
   * Complete the function *extract_features*
     * It is a procedure that uses the *DNNExtractor* class for extracting features from all images in a folder

```py
def extract_features(img_folder):
  
    #TODO
    #get the list of image filenames
    filenames = []

    descriptors = []
    #TODO
    #cycle the img_folder directory to get the image files
    #extract the image features
    #add the features to the descriptors list
    
    #convert descriptors and filenames as Numpy arrays
    return descriptors, filenames

descs, ids = extract_features(SRC_FOLDER)
```

  * Complete the function search
    * For a given feature as query, it returns the list of image files most similar to the query
    * The search function returns the list of tuples (imagefile,score) of the top-k images: `[(1.0000000097933195 ,'000000007816.jpg'), (0.672678314267042 ,'000000481567.jpg’),...(0.5075830906994288), '000000102331.jpg’)]`

```py
def search(queryF, k):
    #TODO
    #evaluate the dot products between descs and query
    #To sort the results create a zip between dot products and ids
    #then call the sorted function to sort them
    #return the k best results
    return #TODO

  
def display_results(results):
    for score, filename in results:
        print('{} - {:.3f}'.format(filename, score))  # :.3f = 3-decimal float

        filepath = os.path.join(SRC_FOLDER, filename)
        image = Image.from_file(filepath, width=300, height=400)
        display(image)

img_query = os.path.join(SRC_FOLDER, "000000321557.jpg")
query_features = dnn.extract(img_query, DEEP_LAYER, True)

res = search(query_features, K)
print(res)
display_results(res)
```

* Try different layers to extract the features (relu6, relu5)
* Try to *binarize* the deep features and use the hamming distance to compare them (instead of the dot product)
  * Let *v = (v1, ... ,vn)* be the deep feature vector, the binary vector *b = (b1, ... ,bn)* is created using the following naive approach

![binarize](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/binarize.PNG)

  * The hamming distance between a and b is given by:
  * Where ⨂ is the binary XOR operator


![hamming_distance](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/hamming_distance.PNG)

* Extra activity (optional)

```py
#Optional task

#TODO
# binary descriptors. For each value set 1 if value > 0, 0 otherwise
descs_bin = None


def search_bin(queryF_bin, k):

    #TODO
    #evaluate Hamming distance between descs_bin and queryF_bin
    #then call the sorted function to sort them
    #return the k best results

    return res

#Optional task

#TODO
# binary query. For each value set 1 if value > 0, 0 otherwise
queryF_bin = None

res = search_bin(queryF_bin, K)
print(res)
display_results(res)
```
