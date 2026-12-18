# Light Field Menu

## Brainstorming figures

- Correctly project single-image points in space without feature matching
    - maximize observations
        - Taking the top left subimage and bottom right subimage
        - Take four images, one at each corner
    - What subaperature/main lens does the depth map correlate to?
    - How to sample from depth map with sub-picture?
    - where are the mla baseline captured? 
    - Where is the subimage?


- Look for [non-Lambertian surfaces](https://en.wikipedia.org/wiki/Lambertian_reflectance) by sweeping across the sub-images. 
    - Mask random reflections/refractions
    - Pick and use the "correct color/texture"


- Feature extraction just for deformation node
    - What does edge detection across depths look like?
    - Combining edges to a 3d edge map
    - How to pick key features? Can we use existing algorithms?




- how does mediapipe  limb / linear asumption
- tatum robotics limbs

---

<br>

## 1. Working with sub aperatures

__Why: With a bigger range of subaperature, we can extract more information and see more "around" objects in the frame.__

I want to take four of the furthest subaperature in top/bottom left/right corner to form the most complete image. However, there might be distortion in the furthest edges, which will be hard to correct with epipolar geometry when matching to depth points. I want to investigate what each sub apearture looks like and highlight the "new" information observed.

https://github.com/hahnec/plenopticam/blob/24bb52377ae3a7d3c2db22981bdf87595dddf545/plenopticam/lfp_aligner/lfp_microlenses.py#L142-L148

The widest FOV is 13 by 13 images wide. For inputs higher than 13, it'll just be reduced. 
```bash
User size (21 px) is larger than micro image size and reduced to 13 pixels.
```

For the following figures, run `python3 subaperature_diff.py`:

So using the 13 by 13 grid, I sampled and quantified the pixel differences between a set of images, testing sub aperatures that are closer and further apart. I am using `cv2.absdiff(src1, src2)` to compute the difference. __The subaperatures further apart result in a higher pixel change, giving us more information.__

For the far subaperatures:

- Percent Change: 5.649 %
- Mean Change: 14.404 px

![](images/far_subaperature.png)


For the close subaperatures:

- Percent Change: 2.826 %
- Mean Change: 7.207 px

![](images/close_subaperature.png)


Now, I wanted to see the **percentage change** in pixels of different sub aperatures across the entire 13 by 13 grid. It makes sense that the diagonal represents and identical image and the corners of the heatmap show the pixel difference.


![](images/subaperature_heatmap.png)

One interesting thing to note is that the top most corner does not have the highest pixel change because the lens is circular. This is also shown when comparing all the images to the center most image at `06_06` or `image 84` (The image index is `row * 13 + col`).

![](images/subaperature_heatmap_center.png)

### Results

- When incorporating as much information as possible, use subaperatures that are **near but not** at the edges. Those subaperatures show more of what is "around" the object.

### Next Steps / Additional Questions
- why are the the change in the edges not greater than ones slightly inwards
    - Need to try another image to see if the max change is consistent with this image (0227)

- maybe in the future i could try using FFTs for change correlation btwn subaperatures (https://www.geeksforgeeks.org/computer-vision/fast-fourier-transform-in-image-processing/)


## 2. Aligning Depth Maps

__Why: With a bigger range of subaperature, we can extract more information and see more "around" objects in the frame. Unfortunately, the depth map is only mapped to the center-most subaperature. The other subaperatures are not that useful, unless we have depth information for them.__

TODO
- found a paper (linked in [Resources](#resources)) to estimate a more accurate depth map for subaperatures with small baselines.
    - Source code: [google drive](https://drive.google.com/file/d/0B2553ggh3QTcS01zU0RjOG5FTjQ/view?resourcekey=0-IXZycZsr20DbUj8MP0hGiw) in matlab
        - Cltr F 2015 here https://sites.google.com/site/hgjeoncv/publications/conferences
    - a C++ implementation: https://github.com/lwhsd/depth-estimation-light-field
- will just convert code to python

## 3. Extracting Key Points

__Why: My current approach is to map the key points of each tentacle to map across the different viewpoint/subaperature. The usage of the keypoints are to create a representative representation to make the deformation node. We don't need keypoints for feature matching within a single shot because of geometric knowledge.__

<br>

### Test 3.1: Feature Extraction and Matching
---

First, I wanted to test how well classic feature extraction and matching algorithms work. I tested SIFT and ORB without any configurations.

### Method
File: [subaperature_features.py](subaperature_features.py)
- convert to grayscale first because feature extract algorithms rely on intensity and geometry as opposed to color
- this also allows us to use CLAHE (Contrast Limited Adaptive Histogram Equalization) to boost contrast. 
    - I wonder if this would be useful for extracting more information against each subaperature.
    - TODO: make a heatmap again but apply CLAHE before comparing

Showing the difference of using CLAHE on center subimage #84
![](images/CLAHE_image_diff.png)

### Feature Extraction: Comparing SIFT v ORB

I am using the subaperature with the most difference to the center image. According to the heatmap it is image `10 * 13 + 11 = 141` and center image 84.

With `100 features`, ORB has captures more important features as opposed to noise w/ SIFT
![](images/SIFT_feature_extraction_100.png)
![](images/ORB_feature_extraction_100.png)

With `200 features`, ORB still captures more important points, but is more concentrated at certain areas.
![](images/SIFT_feature_extraction_200.png)
![](images/ORB_feature_extraction_200.png)

### Feature Matching

Next, I am performing `FLANN` feature matching with 300 extracted features and passing the descriptors through the `Lowes Ratio Test: < 0.8`:
![](images/FLANN_300matches_no_ransac.png)

I added a `RANSAC` filter:
![](images/FLANN_300matches_ransac.png)

### Results
The method is not performing well as expected because of the similar features.

### Next Steps / Additional Questions
- use depth as an additional filter for correspondances

<br>

### Test 3.2: FFT -> High-Pass Filter -> Edge Detection
---

File: [image_fft.py](../image_fft.py)

I want to test peforming a 2D fourier transform, then applying a high pass filter to isolate the tentacle edges. I think this is useful because the edge gives me a shape for the deformation node of each tentacle, like playing connect the dots. To account for the overlap, I can attach the depth value to each point and set a threshold of depth range for each tentacle.

After isolating a certain depth's deformation node, I could perform ICP to find the rotation and translation matrix. The transformation from frame n to frame n+1 per deformation node could be defined as the motion model.

However, between subaperatures, would this be useful?

### Method
1. Convert to frequency domain
2. Filter out low frequencies with a circular mask
3. Apply edge detection operators

Applying the DFT and high pass filter to keep the edges of the image
![](images/DFT_HighPass_84.png)
![](images/DFT_HighPass_141.png)

Applying edge detection WITHOUT the high-pass filter above:
![](images/Edge_Detection_84.png)
![](images/Edge_Detection_141.png)

Applying edge detection WITH the high-pass filter above:
![](images/Edge_Detection_84_filtered.png)
![](images/Edge_Detection_141_filtered.png)

### Results
- Using the same thresholds, the edge detectors performed better without  the high pass filter.
- The shape of the tentacle is very pronounced.

### Next Steps / Additional Questions
- Sweeping through the thresholds, but it's hard to do that per subaperatures -> apply RANSAC to filter noise

## 4. Deformation Nodes

### TEST 4.1: Defining the Closed Edges
__Why: The coral has many similar features. In order to track each tentacle across frames, one method is to highlight each tentacle individually. This provides a foundation to additional layers like dynamic models of a tentacle or differentiating the different tentacles.__

TODO
- this could be represented as a voxel (3D edge)

### TEST 4.2: Sampling Points of Movement Along a Single Tentacle
__Why: We need a representative sample of points to track across frames. Tracking every single voxel would be computationally expensive. First steps could be to brute force every single voxel.__

TODO
- hand select points first
- see [warp model branch](https://github.com/VivianMak/coral_reconstruction/blob/warp-model/WarpField.py)
    - run WarpField.py and hand select points w/ open3d library

### TEST 4.3: ICP on Closed Edges Between Frames
__Why: After filtering by depth, isolating a tentacle, and have a representative sample of points along the tentacle, in order to find the movement, we can perform ICP with the points that define the edge. This will give us a transformation matrix along each sample point. This also accounts for random or non-rigid deformations. HOWEVER, this doesn't account for elasticity.__

TODO
- use previous ICP code from [softsys project](https://github.com/VivianMak/pose_graph_optimization_for_SLAM/blob/main/pose_graph_optimization/src/icp.cpp)

### TEST 4.4: Elasticity as a Measurement of Surface Area
__Why: Test 4.3 doesn't account for elasticity. By knowing the 3D closed edge, we can calculate the surface area of the tentacle.__

TODO
- This is also a brainstormed metric of how "good" the reconstruction is. IF we are already calculating the surface area, we can also keep track of the "empty" or unseen areas.

<br>

## Resources

- IEEE 2014: [Lattice-Based Shape Tracking and Servoing of Elastic Objects](https://www.researchgate.net/profile/Antonis-Argyros/publication/309476390_Tracking_Deformable_Surfaces_That_Undergo_Topological_Changes_Using_an_RGB-D_Camera/links/5a4f46640f7e9bbfacfcf7bb/Tracking-Deformable-Surfaces-That-Undergo-Topological-Changes-Using-an-RGB-D-Camera.pdf)

#### CVPR 2015: [Accurate Depth Map Estimation from a Lenslet Light Field Camera](https://openaccess.thecvf.com/content_cvpr_2015/papers/Jeon_Accurate_Depth_Map_2015_CVPR_paper.pdf)

- use Middlebury stereo matching for benchmarking method
- use phase shift theorem in the Fourier domain to estimate the sub-pixel shifts of sub-aperture images
- measure similarity between subaperature and center image
- "gradient matching costs are adaptively aggregated based on the angular coordinates of the light field camera"
- 1 pixel difference is already a big error
- Preprocessing
    - reduce image noise via weighted median filter
    -  followed by using the multi-label optimization to propagate reliable disparity labels to the weak texture regions
- Method
    - In multi-label optimizationstage, confident matching correspondences between the center and subaperature views are additional constraints
        - prevents oversmoothing at edges and textured regions
    - Estimated depth map is iteratively refined via **quadratic polynomial interpolation**
- "approaches based on correspondence matching do not typically work well because the sub-pixel shift in the spatial domain usually involves interpolation with blurriness, and the matching costs of stereo correspondence are highly ambiguous"
    
**Additional Resources**
- IEEE 2013: [Variational Light Field Analysis for
Disparity Estimation and Super-Resolution](https://publications.lightfield-analysis.net/WG13_tpami.pdf)
- ICCV 2013: [Line Assisted Light Field Triangulation and Stereo Matching](https://www.eecis.udel.edu/~zyu/iccv2013/ICCV13_LC.pdf)