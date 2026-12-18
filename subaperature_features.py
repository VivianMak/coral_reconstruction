import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

from lib import paths
from subaperature_diff import compare_imgs

# Images im working with
IMG = "IMG_0277"
SUBAPERATURE_DIR = os.path.join(paths.DATA_RAW_DIR, IMG, "viewpoints_13px")
view_paths = sorted(glob.glob(os.path.join(SUBAPERATURE_DIR, "*.png")))

H = 431
W = 620

VIEWS = 13

"""
Extract features of a subaperature
"""
def extract_features(img):

    # Convert to gray scale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    # Applying CLAHE
    gray_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)

    # SIFT
    # sift = cv2.SIFT_create(
    #     nfeatures=200,          # 0 = keep all kps found
    #     # nOctaveLayers=4,        # more scale samples per octave -> catches tentacles at more thicknesses
    #     # contrastThreshold=0.01,     # lower accepts lower contrast blobs at the cost of noise
    #     # edgeThreshold=20,           # larger = FEWER features filtered out
    #     # sigma=1.2,                  # lower to preserve fine structure
    # )

    # kp, des = sift.detectAndCompute(gray_clahe, None)
    # print(f"[Feature Extracting] SIFT: {len(kp)} keypoints")

    # ORB
    orb = cv2.ORB_create(
        nfeatures=500, 
        # fastThreshold=10
    )
    kp, des = orb.detectAndCompute(gray_clahe, None)
    print(f"[Feature Extracting] ORB: {len(kp)} keypoints")
    
    return kp, des, gray_clahe

def show_keypoints(n, img1, kp1, m, img2, kp2, pixel_dif):
    """Draw the extracted keypoints on each image side by side"""

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5))

    for ax, img, kp, title in zip(axes, [img1, img2], [kp1, kp2], [n,m]):
        output_image = cv2.drawKeypoints(img, kp, None, color=(0, 255, 0))
        ax.imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Image {title} - {len(kp)} keypoints")
        ax.axis('off')

    fig.suptitle(f"SIFT Keypoints in views {n} and {m} - (has {pixel_dif}% dif)")
    plt.tight_layout()
    plt.show()



"""
Match features between subaperatures
"""
def match_features(des1, des2):
    # https://docs.opencv.org/4.13.0/dc/dc3/tutorial_py_matcher.html
    # https://www.geeksforgeeks.org/data-science/feature-matching-in-opencv/

    # FLANN Method
    FLANN_INDEX_KDTREE = 6
    index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
    search_params = dict(checks=50)   # or pass empty dictionary
    
    flann = cv2.FlannBasedMatcher(index_params,search_params)
    matches = flann.knnMatch(des1,des2,k=2)

    print(f"[FEATURE MATCHING] FLANN: {len(matches)} matches")

    # Apply ratio test to filter matches
    good_matches = []
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < 0.8 * n.distance:
                good_matches.append(m)

    print(f"[FEATURE MATCHING] FLANN: {len(good_matches)} matches (filtered)")

    return good_matches


"""
Keep only the matches consistent with a single epipolar geometry (RANSAC)
"""
def ransac_filter(matches, kp1, kp2, reproj_thresh=2.0, confidence=0.99):

    # Fitting the fundamental matrix needs at least 8 correspondences
    if len(matches) < 8:
        print(f"[RANSAC] only {len(matches)} matches, need 8+ -- skipping filter")
        return matches

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    _, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, reproj_thresh, confidence)

    # RANSAC can fail to reach consensus
    if mask is None:
        print("[RANSAC] no consensus found -- keeping all matches")
        return matches

    inliers = [m for m, keep in zip(matches, mask.ravel()) if keep]
    print(f"[RANSAC] {len(inliers)}/{len(matches)} matches are geometrically consistent")

    return inliers



def show_matches(n, img1, kp1, m, img2, kp2, good_matches):
    # Draw matches with dark green color (BGR: (0, 100, 0))
    img_matches = cv2.drawMatches(
        img1, kp1, img2, kp2,
        good_matches, 
        None, 
        matchColor=(0, 255, 0), 
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    # Display the matches in a matplotlib figure so it gets a figure title
    fig = plt.figure(figsize=(14.2, 5))
    plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    fig.suptitle(f"Subaperature Matches - views {n} and {m} ({len(good_matches)} filtered matches)")
    plt.tight_layout()
    plt.show()

def main():

    n = 84
    m = 141

    # Check that the index is les)s than the total images
    if n >= len(view_paths) or m >= len(view_paths):
        raise IndexError(
            f"n={n}, m={m} out of range: only {len(view_paths)} views (0-{len(view_paths) - 1})"
        )

    # Load images
    img1 = cv2.imread(view_paths[n])
    img2 = cv2.imread(view_paths[m])

    kp1, des1, gray1 = extract_features(img1)
    kp2, des2, gray2 = extract_features(img2)

    matches = match_features(des1, des2)
    # matches = ransac_filter(matches, kp1, kp2)

    # Extract features convert to gray, skip converting to rgb
    img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    _, results = compare_imgs(img1, img2)

    # show_keypoints(n, gray1, kp1, m, gray2, kp2, results[0])
    show_matches(n, gray1, kp1, m, gray2, kp2, matches)



if __name__=="__main__":
    main()



## OTHER HELPER FUNCS

# def show_CLAHE(img):
#     """Show the gray scale compared to contrast enahnced"""

#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
#     img_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    
#     dif = cv2.absdiff(gray, img_CLAHE)

#     images = [gray, img_CLAHE, dif]
#     titles = ['Gray', 'CLAHE', 'Dif']

#     fig, axes = plt.subplots(1, 3, figsize=(14.2, 3.9))

#     for ax, im, title in zip(axes, images, titles):
#         ax.imshow(im, cmap='gray', vmin=0, vmax=255)
#         ax.set_title(title)

#     plt.tight_layout()
#     plt.show()


"""
DEPTH filtering
"""

def depth_at(depth_map, pt):
    """Sample a depth map at a keypoint's (subpixel) location.

    Keypoint coords are floats, depth maps are indexed [row, col] = [y, x],
    so round and clamp to stay inside the array.
    """
    x, y = int(round(pt[0])), int(round(pt[1]))
    y = min(max(y, 0), depth_map.shape[0] - 1)
    x = min(max(x, 0), depth_map.shape[1] - 1)

    return depth_map[y, x]


def filter_kp_by_depth(kp, des, depth_map, dmin, dmax):
    """Keep only the keypoints whose depth falls inside [dmin, dmax].

    Run before matching, to throw away background (wall, table) keypoints so
    they never get the chance to form a false match in the first place.
    """
    keep = [i for i, k in enumerate(kp) if dmin <= depth_at(depth_map, k.pt) <= dmax]

    kp_filtered = [kp[i] for i in keep]
    # descriptor rows must be re-indexed with the SAME indices, otherwise each
    # descriptor no longer corresponds to its keypoint
    des_filtered = des[keep] if des is not None else None

    print(f"[Depth] kept {len(kp_filtered)}/{len(kp)} keypoints within depth [{dmin}, {dmax}]")

    return kp_filtered, des_filtered


def filter_matches_by_depth(matches, kp1, kp2, depth1, depth2, tol=0.01):
    """Drop matches whose two endpoints disagree on depth.

    The same physical point should sit at a similar depth in both frames, so a
    large disagreement suggests a false match.
    """
    if not matches:
        return matches

    d1 = np.array([depth_at(depth1, kp1[m.queryIdx].pt) for m in matches])
    d2 = np.array([depth_at(depth2, kp2[m.trainIdx].pt) for m in matches])

    # PlenoptiCam normalizes each frame's depth.pfm to [0,1] independently, so a
    # constant per-frame offset survives even for correct matches. Measured ~0.03
    # between IMG_0152/IMG_0162, which is larger than tol -- subtract it first or
    # the filter rejects everything.
    offset = np.median(d1 - d2)
    resid = np.abs((d1 - d2) - offset)

    inliers = [m for m, r in zip(matches, resid) if r <= tol]
    print(f"[Depth] {len(inliers)}/{len(matches)} matches agree on depth "
          f"(tol={tol}, offset={offset:+.4f})")

    return inliers