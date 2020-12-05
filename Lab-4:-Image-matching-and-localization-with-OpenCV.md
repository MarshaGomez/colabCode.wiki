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

