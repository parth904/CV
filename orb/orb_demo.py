import cv2
import matplotlib.pyplot as plt
import os

def run_orb_demo():
    # Path to the image
    img_path = os.path.join(os.path.dirname(__file__), '..', 'images', 'box.png')
    
    # Load image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image at {img_path}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Initialize ORB detector
    # ORB (Oriented FAST and Rotated BRIEF) is a fast, efficient alternative to SIFT
    orb = cv2.ORB_create(nfeatures=1000)

    # Detect keypoints and compute descriptors
    kp, des = orb.detectAndCompute(gray, None)

    print(f"Number of ORB keypoints detected: {len(kp)}")

    # Draw keypoints
    img_with_kp = cv2.drawKeypoints(img, kp, None, color=(0, 255, 0), flags=0)

    # Convert BGR to RGB
    img_with_kp_rgb = cv2.cvtColor(img_with_kp, cv2.COLOR_BGR2RGB)

    # Display the result
    plt.figure(figsize=(10, 8))
    plt.imshow(img_with_kp_rgb)
    plt.title("ORB Keypoints")
    plt.axis('off')

    # Save the result
    save_path = os.path.join(os.path.dirname(__file__), '..', 'images', 'orb_result.png')
    plt.savefig(save_path)
    print(f"Result saved to {save_path}")

    plt.show()

if __name__ == "__main__":
    run_orb_demo()
