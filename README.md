# Framewatch — Object Detection and Tracking

A browser-based computer vision project built for **CodeAlpha AI Internship — Task 4: Object Detection and Tracking**.

Framewatch uses MediaPipe Tasks Vision with the pretrained EfficientDet-Lite0 object detection model to identify common objects in a live webcam stream or a local video. A lightweight centroid-matching tracker associates detections across frames and assigns persistent tracking IDs.

## Features

- Live webcam input (with browser permission)
- Local video-file input
- Pretrained EfficientDet-Lite0 detector with COCO labels
- Bounding boxes, class labels and confidence scores
- Multi-object tracking IDs using centroid distance matching
- Adjustable confidence threshold
- Session metrics: detections, active tracks, inference time and processed frames
- Browser-side processing; video is not uploaded to an application server
- Responsive interface

## Tech stack

- JavaScript (ES modules)
- Vite
- MediaPipe Tasks Vision
- HTML and CSS

## Run locally

Use Node.js 18 or newer.

```bash
npm install
npm run dev
```

Open the local URL printed by Vite. Camera access generally requires `localhost` or a secure HTTPS origin.

To create a production build:

```bash
npm run build
npm run preview
```

## How it works

1. **Input:** The browser reads frames from `getUserMedia()` or a selected local video file.
2. **Detection:** MediaPipe runs EfficientDet-Lite0 in video mode and returns object categories, confidence scores and bounding boxes.
3. **Filtering:** Detections below the selected confidence threshold are ignored.
4. **Tracking:** Each detection's centre point is compared with recent tracks of the same category. The closest eligible track is reused; otherwise a new ID is created. Tracks are retained briefly through missed frames to reduce flicker.
5. **Rendering:** The canvas overlay draws boxes and labels, while the inspector lists current detections and session metrics.

## Model and runtime assets

The app loads the MediaPipe WebAssembly runtime from jsDelivr and the EfficientDet-Lite0 model from Google's MediaPipe model hosting. An internet connection is required on the first load. The model inference and video processing run in the user's browser.

## Limitations

- This is a simple centroid-based tracker, not SORT or Deep SORT. IDs can change when objects cross, disappear for too long, or move rapidly between frames.
- Detection speed depends on the device, browser and GPU support.
- The model recognises classes in its pretrained COCO label set; it is not trained on a custom dataset.
- The browser must support the required WebAssembly/WebGL or GPU delegate features. If GPU initialization is unavailable, the current implementation reports a model-load error rather than silently claiming detection is running.

## Deployment

The project is a static Vite app and can be deployed to Vercel. The included `vercel.json` routes application paths to `index.html`.

## Project

**CodeAlpha internship task:** Task 4 — Object Detection and Tracking  
**Project name:** Framewatch
