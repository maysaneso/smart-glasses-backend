# Smart Glasses Computer Vision API

An assistive hardware-software backend designed to provide real-time spatial awareness and environmental feedback. This repository contains the core Python API and computer vision pipelines that power the wearable system.

## 🏗️ System Architecture

This system is designed with a decoupled client-server architecture:

*   **Backend Engine (This Repository):** A high-performance FastAPI server managing the heavy computational load. It processes incoming camera feeds, runs inference, and serves the results with minimal latency.
*   **Client Interface:** A lightweight mobile application that consumes the FastAPI endpoints to deliver audio feedback to the user via a connected speaker system. *(Note: The mobile client code is kept in a separate repository to maintain focus on the core AI infrastructure).*

## ✨ Core Capabilities

*   **Real-Time Object Detection:** Utilizes YOLO to instantly identify and classify environmental obstacles and objects in the user's field of view.
*   **Spatial Awareness:** Integrates a Depth Anything V2 pipeline to calculate relative depth estimation, allowing the system to determine how close objects are to the user.
*   **Low-Latency API:** Built with FastAPI to ensure rapid, asynchronous processing necessary for real-world assistive technology.

## 🛠️ Technology Stack

*   **Language:** Python 3.10+
*   **Framework:** FastAPI, Uvicorn
*   **Computer Vision:** YOLO, Depth Anything V2, OpenCV
*   **Hardware Integration:** Compatible with custom camera and speaker modules

## 🚀 Getting Started

### Prerequisites
Ensure you have Python installed, along with a machine capable of running computer vision models (a dedicated GPU is highly recommended for real-time inference).

### Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/maysaneso/smart-glasses-backend.git](https://github.com/maysaneso/smart-glasses-backend.git)
   cd smart-glasses-backend