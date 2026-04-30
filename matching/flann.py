import cv2
import matplotlib.pyplot as plt
import os
import numpy as np

def run_flann_demo():
    # Paths to images
    base_dir = os.path.dirname(__file__)
    img1_path = os.path.join(base_dir, '..', 'images', 'box.png')
    img2_path = os.path.join(base_dir, '..', 'images', 'box_in_scene.png')
    
    # Load images
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    if img1 is None or img2 is None:
        print("Error: Could not load one or both images.")
        return

    # Initialize SIFT detector
    sift = cv2.SIFT_create()

    # Find keypoints and descriptors
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    # FLANN (Fast Library for Approximate Nearest Neighbors) Parameters
    # For SIFT, we use FLANN_INDEX_KDTREE
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50) # Number of times the trees in the index should be recursively traversed

    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # Perform k-Nearest Neighbors matching
    # k=2 means we find the two best matches for each descriptor
    matches = flann.knnMatch(des1, des2, k=2)

    # Apply Lowe's ratio test
    # A match is considered "good" if the distance to the closest neighbor is 
    # significantly smaller than the distance to the second closest neighbor.
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    print(f"Number of good matches found: {len(good_matches)}")

    # Draw matches
    result_img = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None,
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # Convert BGR to RGB
    result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

    # Display the result
    plt.figure(figsize=(15, 10))
    plt.imshow(result_img_rgb)
    plt.title(f"FLANN Matcher with SIFT (Lowe's Ratio Test: {len(good_matches)} Matches)")
    plt.axis('off')

    # Save the result
    save_path = os.path.join(os.path.dirname(__file__), '..', 'images', 'flann_matches_result.png')
    plt.savefig(save_path)
    print(f"Result saved to {save_path}")

    plt.show()

if __name__ == "__main__":
    run_flann_demo()
