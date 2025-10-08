#!/usr/bin/python3
#
# Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
#

import Jetson.GPIO as GPIO
import time
import jetson.inference
import jetson.utils
import numpy as np
import cv2
import argparse
import sys

# Parse command line arguments
parser = argparse.ArgumentParser(description="Pose Estimation with Object Detection and GPIO on Jetson Nano",
                                 formatter_class=argparse.RawTextHelpFormatter,
                                 epilog=jetson.inference.detectNet.Usage() + jetson.inference.poseNet.Usage() +
                                 jetson.utils.videoSource.Usage() + jetson.utils.videoOutput.Usage() + jetson.utils.logUsage())

parser.add_argument("input_URI", type=str, default="/dev/video0", nargs='?', help="URI of the input stream (e.g., /dev/video0 or test1.jpg)")
parser.add_argument("output_URI", type=str, default="", nargs='?', help="URI of the output stream")
parser.add_argument("--network", type=str, default="ssd-mobilenet-v2", help="pre-trained model to load (see below for options)")
parser.add_argument("--overlay", type=str, default="box,labels,conf", help="detection overlay flags (e.g. --overlay=box,labels,conf)\nvalid combinations are: 'box', 'labels', 'conf', 'none'")
parser.add_argument("--threshold", type=float, default=0.5, help="minimum detection threshold to use")
parser.add_argument("--pose_threshold", type=float, default=0.15, help="minimum pose detection threshold")

is_headless = ["--headless"] if sys.argv[0].find('console.py') != -1 else [""]

# GPIO setup
GPIO.setmode(GPIO.BOARD)
relay_pin = 13  # BCM 27, BOARD 13 (control LED or relay)
GPIO.setup(relay_pin, GPIO.OUT)
GPIO.output(relay_pin, GPIO.LOW)

try:
    opt = parser.parse_known_args()[0]
except:
    print("")
    parser.print_help()
    sys.exit(0)

# Create video output object
output = jetson.utils.videoOutput(opt.output_URI, argv=sys.argv + is_headless)

# Load object detection and pose estimation networks
net_detect = jetson.inference.detectNet(opt.network, sys.argv, opt.threshold)
net_pose = jetson.inference.poseNet("resnet18-body", sys.argv, opt.pose_threshold)

# Function to calculate angle between three keypoints (based on Lecture 5, page 3)
def calculate_angle(pose, id1, id2, id3):
    p1 = np.array([pose.Keypoints[id1].x, pose.Keypoints[id1].y])
    p2 = np.array([pose.Keypoints[id2].x, pose.Keypoints[id2].y])
    p3 = np.array([pose.Keypoints[id3].x, pose.Keypoints[id3].y])
    v1 = p1 - p2
    v2 = p3 - p2
    cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

# Check if input is image or video
if opt.input_URI.endswith(('.jpg', '.jpeg', '.png')):
    # Single image input
    img = jetson.utils.loadImage(opt.input_URI)
    detections = net_detect.Detect(img, overlay=opt.overlay)
    print("Detected {:d} objects in image".format(len(detections)))

    for detection in detections:
        print(detection)
        if detection.ClassID == 1:  # Person detected
            poses = net_pose.Process(img, overlay="links,keypoints")
            for pose in poses:
                # Calculate arm angles
                left_arm_angle = calculate_angle(pose, 5, 7, 9)  # left_shoulder, left_elbow, left_wrist
                right_arm_angle = calculate_angle(pose, 6, 8, 10)  # right_shoulder, right_elbow, right_wrist
                print(f"Left Arm Angle: {left_arm_angle:.2f} degrees")
                print(f"Right Arm Angle: {right_arm_angle:.2f} degrees")

                # GPIO feedback (e.g., alert if angle < 90 degrees)
                if left_arm_angle is not None and left_arm_angle < 90:
                    GPIO.output(relay_pin, GPIO.HIGH)
                    time.sleep(0.5)
                    GPIO.output(relay_pin, GPIO.LOW)
                elif right_arm_angle is not None and right_arm_angle < 90:
                    GPIO.output(relay_pin, GPIO.HIGH)
                    time.sleep(0.5)
                    GPIO.output(relay_pin, GPIO.LOW)
                else:
                    GPIO.output(relay_pin, GPIO.LOW)

                # Convert to OpenCV for text overlay
                cv_img = jetson.utils.cudaToNumpy(img)
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_RGBA2BGR)
                height, width, _ = cv_img.shape

                # Overlay left arm angle near left elbow
                left_elbow_pos = (int(pose.Keypoints[7].x * width), int(pose.Keypoints[7].y * height))
                cv2.putText(cv_img, f"Left: {left_arm_angle:.2f} deg", (left_elbow_pos[0] + 10, left_elbow_pos[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Overlay right arm angle near right elbow
                right_elbow_pos = (int(pose.Keypoints[8].x * width), int(pose.Keypoints[8].y * height))
                cv2.putText(cv_img, f"Right: {right_arm_angle:.2f} deg", (right_elbow_pos[0] + 10, right_elbow_pos[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Convert back to CUDA format
                img = jetson.utils.cudaFromNumpy(cv_img)

    # Save or render the output
    if opt.output_URI:
        jetson.utils.saveImage(opt.output_URI, img)
    else:
        output.Render(img)

else:
    # Video or camera input
    input = jetson.utils.videoSource(opt.input_URI, argv=sys.argv)
    while True:
        img = input.Capture()
        if img is None:
            break

        # Detect objects
        detections = net_detect.Detect(img, overlay=opt.overlay)
        print("Detected {:d} objects in image".format(len(detections)))

        # Process pose estimation if person is detected
        for detection in detections:
            print(detection)
            if detection.ClassID == 1:  # Person detected
                poses = net_pose.Process(img, overlay="links,keypoints")
                for pose in poses:
                    # Calculate arm angles
                    left_arm_angle = calculate_angle(pose, 5, 7, 9)
                    right_arm_angle = calculate_angle(pose, 6, 8, 10)
                    print(f"Left Arm Angle: {left_arm_angle:.2f} degrees")
                    print(f"Right Arm Angle: {right_arm_angle:.2f} degrees")

                    # GPIO feedback
                    if left_arm_angle is not None and left_arm_angle < 90:
                        GPIO.output(relay_pin, GPIO.HIGH)
                        time.sleep(0.5)
                        GPIO.output(relay_pin, GPIO.LOW)
                    elif right_arm_angle is not None and right_arm_angle < 90:
                        GPIO.output(relay_pin, GPIO.HIGH)
                        time.sleep(0.5)
                        GPIO.output(relay_pin, GPIO.LOW)
                    else:
                        GPIO.output(relay_pin, GPIO.LOW)

                    # Convert to OpenCV for text overlay
                    cv_img = jetson.utils.cudaToNumpy(img)
                    cv_img = cv2.cvtColor(cv_img, cv2.COLOR_RGBA2BGR)
                    height, width, _ = cv_img.shape

                    # Overlay left arm angle near left elbow
                    left_elbow_pos = (int(pose.Keypoints[7].x * width), int(pose.Keypoints[7].y * height))
                    cv2.putText(cv_img, f"Left: {left_arm_angle:.2f} deg", (left_elbow_pos[0] + 10, left_elbow_pos[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # Overlay right arm angle near right elbow
                    right_elbow_pos = (int(pose.Keypoints[8].x * width), int(pose.Keypoints[8].y * height))
                    cv2.putText(cv_img, f"Right: {right_arm_angle:.2f} deg", (right_elbow_pos[0] + 10, right_elbow_pos[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # Convert back to CUDA format
                    img = jetson.utils.cudaFromNumpy(cv_img)

        # Render the image
        output.Render(img)

        # Update the title bar
        output.SetStatus("{:s} | Detection {:.0f} FPS | Pose {:.0f} FPS".format(opt.network, net_detect.GetNetworkFPS(), net_pose.GetNetworkFPS()))

        # Exit on input/output EOS
        if not input.IsStreaming() or not output.IsStreaming():
            break

# Cleanup GPIO
GPIO.cleanup()