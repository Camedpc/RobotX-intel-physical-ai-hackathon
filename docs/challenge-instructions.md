# Intel’s Challenge Overview

Build an end-to-end Physical AI solution for robotic defect detection and intelligent manipulation using the Intel Physical AI Studio, Anomalib, and OpenVINO software stack.

Participants will design a robotics workflow that combines Vision-Language-Action (VLA) capabilities through Intel Physical AI Studio with Anomalib-based visual anomaly and defect detection.

The solution should enable the robot to perceive objects, identify defects, reason about the required action, and execute the appropriate manipulation task.

The completed solution will then be optimized and deployed on Intel® Core™ Ultra Series 3 using OpenVINO, leveraging available CPU, GPU, and NPU acceleration to improve inference performance, latency, and deployment efficiency.

Primary task: distinguish acceptable (“perfect”) from anomalous (“defective”) objects, then physically sort or otherwise respond according to the rules revealed at kickoff.

Closed-loop sequence: PERCEIVE → DETECT → REASON → ACT → OPTIMIZE and demonstrate the entire pipeline.

# Technical Implementation Expectations

## 1. Perception & Defect Detection

Capture object imagery from the robot workspace and apply Anomalib to identify anomalous or defective objects. The defect output should be available to the downstream robotics policy as a structured signal, label, score, or localized region.

## 2. VLA Reasoning & Task Planning

Use Intel Physical AI Studio to construct the VLA-driven application flow. The VLA layer interprets the task instruction and perception results, determines the appropriate response, and produces the action intent required by the robot controller.

## 3. SO-101 Robot Execution

Convert the selected action into executable robot behavior on the SO-101 arm. The implementation should connect AI decisions to robot motion, grasping, sorting, or other challenge-specific manipulation actions.

## 4. OpenVINO Optimization

Optimize supported models and inference stages with OpenVINO. Teams should consider model conversion, precision, graph optimization, preprocessing / postprocessing efficiency, and device selection to reduce end-to-end latency.

## 5. Intel Core Ultra Series 3 Deployment

Deploy the optimized solution on Intel Core Ultra Series 3. Use the integrated NPU, GPU, and CPU according to workload characteristics and operator support, while maintaining reliable robot control and application responsiveness.

## 6. Closed-Loop Demonstration

Demonstrate the full sequence from image acquisition and defect detection through VLA reasoning and physical robot action, followed by a concise explanation of the architecture and optimization decisions.
