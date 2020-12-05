# LAB 4: Multimedia Information Retrieval and Computer Vision

## Image matching and localization with OpenCV

### Local features

Local feature are mathematical representations of visual appearance of specific areas, point of interests (POIs) of images.

![Features](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/features.PNG)

### Keypoints Detection
* OpenCV provides a lot of *keypoints* detectors: `FAST, SIFT, SURF, ORB, BRISK, KAZE, AKAZE`
* Among the various key point detectors provided by OpenCV, we will be using ORB as *keypoint* detector and feature descriptor (but you can play with the others)

```py 
# Use the ORB_create() method as follows
orb = cv2.ORB_create()

# call the method detect() of detector object
kp = orb.detect(img,None)
```

### Keypoints Detection

* Once you have an instance of keypoint which is a list of KeyPoint, you can get the keypoints data:

```py
# number of keypoints
len(kp1)

# coordinates
kp1[i].pt

# orientation
kp1[i].angle()

# scale
kp1[i].size()
```

### Features Extraction

* Use again the `orb` object and call the compute method, it will compute the descriptors for a set of key points detected in an image.

```py
# Get just the Description of the image sending the image and the keypoint
des1 = orb.compute(img1,kp1)

# Get the description and the keypoint sending just the image
kp1, des1 = orb.detectAndCompute(img1,None)
```
* `des1` is a *numpy array* where each row is the feature of each key point

* Drawing the keypoint 

```py
#Draw keypoints

# Image Keypoints
out = cv2.drawKeypoints(img, kps, None)
print('Image Keypoints')
display_img(out)

# Image Rich Keypoints
out2 = cv2.drawKeypoints(img, kps, None, (255,0,255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
print('Image Rich Keypoints')
display_img(out2)
```

![Extract_Features](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/extract_features.PNG)

### Features Matching

* Since ORB is a binary feature, to match `ORBs` we must use `BFMatcher` *(Binary Feature Matcher)* with the hamming distance.

```py
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck = True)
```

* The Brute-Force matcher method match finds the best matches for each descriptor from two set of descriptors.

```py
# List of match descriptions that contains the match values between two images
matches = bf.match(des1, des2)
```

* The example code applying the features matching:

```py
#TODO
img1 = cv2.imread(IMG_DIR + '/2014-05-14 14.52.14.jpg')
img2 = cv2.imread(IMG_DIR + '/20140512_105751.jpg')

#Extract ORB keypoints and features from img1 and img2
kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)

#Initialize matcher
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck= True)

#match features
matches = bf.match(des1,des2)

#Draw matches
img_matches = cv2.drawMatches(img1, kp1, img2, kp2, matches, None)
print('Features Matching')
display_img(img_matches)
```

![Features_Matching](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/features_matching.PNG)


### Features Matching - Filtering

* Matching without any filter is practically useless
* We are looking for good matches
* We have a *good* match if distance is <= threshold (hamming distance in case of ORB)
* A heuristic choice of threshold is between 25 and 50, find out the optimal value!

```py
# Returns the number of matches
len(matches)

# Take the distance between two matches
matches[i].distance

# Filter the ones that have distance <=THRESHOLD
good = [m for m in matches if m.distance <= THRESHOLD]
```

![Filtering_Matching](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/filtering_matches.PNG)


### Image Localization 2D tranformation models

![2D](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/2D.PNG)

* Maps one plane to another

![Maps](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/Maps.PNG)

#### Ransac (RANdom SAmple Consensus)

* How find the correct transformation between two sets of keypoints?
* It is a non-deterministic algorithm to estimate parameters of a mathematical model from a set of observed data which contains outliers (noise).
* A simple example is fitting of a line in two dimensions to a set of observations.
* A data set with many outliers for which a line has to be fitted.
* Fitted line with *RANSAC*; outliers have no influence on the result.

![outliers](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/outliers.PNG)

```py
# cv2.findHomography function 
# src_pts (Coordinates of the points in the original plane)
# dst_pts (Coordinates of the points in the target plane)
# cv2.RANSAC (Method (RANSAC))
# 1.0 (ransacReprojThreshold. It represents the threshold in pixel of the 
# distance between a points and its projection to be considered is inlier or not

M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 1.0)
```

* For Ransac to work properly, we need to pass only the good matches between keypoints

![Good_Kp](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/good_kp.PNG)

```py
#TODO
#Select the points of the best matches
if len(good) > MIN_GOOD_MATCHES:
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])

#find homography
    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 1.0)
    ransac_img = add_bounding_box(img1, kp1, img2, kp2, good, M, mask, True)
    print('Ransac')
    display_img(ransac_img)
else:
    print ("Not enough matches are found - %d/%d" % (len(good), MIN_GOOD_MATCHES))
```

## Exercise 4

* Data for the Lab exercises: [Link](https://drive.google.com/u/0/uc?id=1p1KT-zvt6GjbmfP4biJFltIHv0SbGOJO&export=download)
* Exercise done: [Link](https://github.com/MarshaGomez/collabCode/blob/main/Code/Exercise4.ipynb)
* Complete the code to perform the homography in a video stream

```py
#TODO

VIDEO_SRC = IMG_DIR + '/australia.mp4'
CAMERA_SRC = 0
FRAMES_TO_SKIP = 5
OBJECT_IMG = IMG_DIR + '/australia.jpg'
MIN_RANSAC_INLIERS = 12

# TODO 
# read the query image OBJECT_IMG
img_q = cv2.imread(OBJECT_IMG)

# detect keypoints and extract features from query image
kp_q, des_q = orb.detectAndCompute(img_q, None)


frame_count = 0

#vs = VideoStream(src=0).start() #webcam
vs = FileVideoStream(VIDEO_SRC).start()

# loop over frames from the video file stream
while vs.more():
  # grab the frame from the threaded video stream
  frame = vs.read()

  if frame_count % FRAMES_TO_SKIP == 0:
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # TODO
    # detect keypoints and extract features from frame
    kp_f, des_f = orb.detectAndCompute(frame, None)

    # match feautures with query
    matches_video = bf.match(des_q, des_f)

    # select the good matches
    good_video = [m for m in matches_video if m.distance<=THRESHOLD]

    # ransac & findHomography
    if len(good_video) > MIN_GOOD_MATCHES:
      src_video = np.float32([kp_q[m.queryIdx].pt for m in good_video])
      dst_video = np.float32([kp_f[m.trainIdx].pt for m in good_video])

      #find homography
      M_video, mask_video = cv2.findHomography(src_video, dst_video, cv2.RANSAC, 1.0)
      ransac_img_video = add_bounding_box(img_q, kp_q, frame, kp_f, good_video, M_video, mask_video, False)
      print('Ransac')
      display_img(ransac_img_video)
    else:
      print ("Not enough matches are found - %d/%d" % (len(goodF), MIN_GOOD_MATCHES))

    # show image with Homography and bounding box
  frame_count += 1
```
* Extra activity: Try to implement a simple augmented reality application
* Adding before the loop:

```py
# Augmented Reality
camera_parameters = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]])
obj = OBJ(BASE_DIR + '/data/models/fox.obj', swapyz=True)
```

* After the RANSAC:

```py
# Rendering Frame
projection = projection_matrix(camera_parameters, M)
frame = render(ransac_img, obj, projection, img_q, False)
```

