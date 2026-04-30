import matplotlib
# Use 'Agg' backend to save images without opening GUI windows
matplotlib.use('Agg')

import os
import sys

# Add subdirectories to path so we can import the demo functions
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from sift.sift_demo import run_sift_demo
from orb.orb_demo import run_orb_demo
from matching.bfmatcher import run_bfmatcher_demo
from matching.flann import run_flann_demo
from homography.homography_demo import run_homography_demo

def main():
    print("Starting Batch Execution of Computer Vision Algorithms...")
    print("=" * 60)

    print("\n1. Running SIFT Demo...")
    run_sift_demo()

    print("\n2. Running ORB Demo...")
    run_orb_demo()

    print("\n3. Running Brute-Force Matcher Demo...")
    run_bfmatcher_demo()

    print("\n4. Running FLANN Matcher Demo...")
    run_flann_demo()

    print("\n5. Running Homography Demo...")
    run_homography_demo()

    print("\n" + "=" * 60)
    print("All algorithms executed successfully!")
    print("Check the 'images/' folder for the results.")

if __name__ == "__main__":
    main()
