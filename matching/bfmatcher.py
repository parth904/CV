import cv2
import matplotlib.pyplot as plt
import os

def run_bfmatcher_demo():
    # Paths to images
    base_dir = os.path.dirname(__file__)
    img1_path = os.path.join(base_dir, '..', 'images', 'box.png')
    img2_path = os.path.join(base_dir, '..', 'images', 'box_in_scene.png')
    
    # Load images
    img1 = cv2.imread(img1_path) # Query Image
    img2 = cv2.imread(img2_path) # Train Image

    if img1 is None or img2 is None:
        print("Error: Could not load one or both images.")
        return

    # Initialize ORB detector
    orb = cv2.ORB_create()

    # Find keypoints and descriptors with ORB
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    # Initialize Brute-Force Matcher
    # For ORB (binary descriptors), we use NORM_HAMMING distance
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # Match descriptors
    matches = bf.match(des1, des2)

    # Sort them in the order of their distance (lower distance is better)
    matches = sorted(matches, key=lambda x: x.distance)

    # Draw first 50 matches
    result_img = cv2.drawMatches(img1, kp1, img2, kp2, matches[:50], None, 
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # Convert BGR to RGB
    result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

    # Display the result
    plt.figure(figsize=(15, 10))
    plt.imshow(result_img_rgb)
    plt.title("BFMatcher with ORB (Top 50 Matches)")
    plt.axis('off')

    # Save the result
    save_path = os.path.join(os.path.dirname(__file__), '..', 'images', 'bf_matches_result.png')
    plt.savefig(save_path)
    print(f"Result saved to {save_path}")

    plt.show()

if __name__ == "__main__":
    run_bfmatcher_demo()
