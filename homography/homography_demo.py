import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def run_homography_demo():
    # Paths to images
    base_dir = os.path.dirname(__file__)
    img1_path = os.path.join(base_dir, '..', 'images', 'box.png')
    img2_path = os.path.join(base_dir, '..', 'images', 'box_in_scene.png')
    
    # Load images
    img1 = cv2.imread(img1_path) # Object
    img2 = cv2.imread(img2_path) # Scene

    if img1 is None or img2 is None:
        print("Error: Could not load images.")
        return

    # 1. Detect SIFT features
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    # 2. FLANN Matching
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    # 3. Ratio Test
    good = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good.append(m)

    # 4. Find Homography if enough matches are found
    MIN_MATCH_COUNT = 10
    if len(good) > MIN_MATCH_COUNT:
        # Extract location of good matches
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        # Compute Homography matrix using RANSAC
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        matchesMask = mask.ravel().tolist()

        # Get the dimensions of the object image
        h, w = img1.shape[:2]
        pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
        
        # Warp the corners of the object to the scene
        dst = cv2.perspectiveTransform(pts, M)

        # Draw the bounding box on the scene image
        img2_poly = cv2.polylines(img2.copy(), [np.int32(dst)], True, (0, 255, 0), 5, cv2.LINE_AA)
        
        print(f"Object detected! {len(good)} matches found.")
    else:
        print(f"Not enough matches are found - {len(good)}/{MIN_MATCH_COUNT}")
        matchesMask = None
        img2_poly = img2.copy()

    # Draw matches (inliers only if detected)
    draw_params = dict(matchColor=(0, 255, 0),
                       singlePointColor=None,
                       matchesMask=matchesMask,
                       flags=2)
    
    result_img = cv2.drawMatches(img1, kp1, img2_poly, kp2, good, None, **draw_params)

    # Display
    plt.figure(figsize=(20, 10))
    plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    plt.title("Object Detection with Homography & RANSAC")
    plt.axis('off')

    # Save the result
    save_path = os.path.join(os.path.dirname(__file__), '..', 'images', 'homography_result.png')
    plt.savefig(save_path)
    print(f"Result saved to {save_path}")

    plt.show()

if __name__ == "__main__":
    run_homography_demo()
