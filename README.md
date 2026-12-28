# face-match-eval

Does an AI-generated photo still show the same person as the input photo?

A standalone sample of the method. It contains no company code, data, images or prompts.

## Method

1. Detect faces with YuNet.
2. Embed each face with SFace.
3. Score the pair by the highest cosine similarity; 0.363 or more is a MATCH.
4. Compare with human labels, reporting false rejects and false accepts next to agreement.

Report the "always-MATCH" baseline too: when most generated photos are good, high agreement is easy to get.

## Run

```bash
pip install opencv-python numpy
python evaluate.py pairs.csv --models models
```

Download `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx`
from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo) into `models/`.

`pairs.csv` has the columns `input,output,human`.
Use only photos you have permission to process.
