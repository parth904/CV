import cv2
import matplotlib.pyplot as plt
import os

def run_sift_demo():
    # Construct the path to the image
    # Note: Using relative path from the script's directory
    img_path = os.path.join(os.path.dirname(__file__), '..', 'images', 'box.png')
    
    # Load image in grayscale for SIFT
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image at {img_path}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Initialize SIFT detector
    # SIFT (Scale-Invariant Feature Transform) is robust to scale and rotation
    sift = cv2.SIFT_create()

    # Detect keypoints and compute descriptors
    # kp: Keypoints, des: Descriptors
    kp, des = sift.detectAndCompute(gray, None)

    print(f"Number of SIFT keypoints detected: {len(kp)}")

    # Draw keypoints on the image
    # cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS shows the size and orientation
    img_with_kp = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # Convert BGR (OpenCV) to RGB (Matplotlib)
    img_with_kp_rgb = cv2.cvtColor(img_with_kp, cv2.COLOR_BGR2RGB)

    # Display the result
    plt.figure(figsize=(10, 8))
    plt.imshow(img_with_kp_rgb)
    plt.title("SIFT Keypoints (Rich)")
    plt.axis('off')
    
    # Save the result
    save_path = os.path.join(os.path.dirname(__file__), '..', 'images', 'sift_result.png')
    plt.savefig(save_path)
    print(f"Result saved to {save_path}")
    
    plt.show()

if __name__ == "__main__":
    run_sift_demo()
