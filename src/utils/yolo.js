import * as ort from 'onnxruntime-web';

// Labels for COCO dataset
export const labels = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
];

/**
 * Preprocess image for YOLOv8
 * @param {HTMLImageElement|HTMLVideoElement} source 
 * @param {Number} modelWidth 
 * @param {Number} modelHeight 
 * @returns 
 */
export const preprocess = (source, modelWidth, modelHeight) => {
    const matC3 = new cv.Mat(source.height, source.width, cv.CV_8UC4);
    const cap = new cv.VideoCapture(source);
    cap.read(matC3);

    const mat = new cv.Mat();
    cv.cvtColor(matC3, mat, cv.COLOR_RGBA2RGB);

    const input = cv.blobFromImage(
        mat,
        1 / 255.0, // scale
        new cv.Size(modelWidth, modelHeight),
        new cv.Scalar(0, 0, 0),
        true, // swapRB
        false // crop
    );

    matC3.delete();
    mat.delete();

    return input;
};

// Simplified preprocess without OpenCV (pure JS)
export const preprocessJS = (source, modelWidth, modelHeight) => {
    const canvas = document.createElement('canvas');
    canvas.width = modelWidth;
    canvas.height = modelHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(source, 0, 0, modelWidth, modelHeight);
    
    const imageData = ctx.getImageData(0, 0, modelWidth, modelHeight).data;
    const float32Data = new Float32Array(modelWidth * modelHeight * 3);
    
    // HWC to CHW and Normalize
    for (let i = 0; i < modelWidth * modelHeight; ++i) {
        float32Data[i] = imageData[i * 4] / 255.0;      // R
        float32Data[modelWidth * modelHeight + i] = imageData[i * 4 + 1] / 255.0; // G
        float32Data[2 * modelWidth * modelHeight + i] = imageData[i * 4 + 2] / 255.0; // B
    }
    
    return new ort.Tensor('float32', float32Data, [1, 3, modelWidth, modelHeight]);
};


/**
 * Render bounding boxes
 */
export const renderBoxes = (canvas, boxes, scores, classes, ratios) => {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const colors = new Colors();

    // font configs
    const font = "16px sans-serif";
    ctx.font = font;
    ctx.textBaseline = "top";

    for (let i = 0; i < scores.length; ++i) {
        const klass = labels[classes[i]];
        const score = (scores[i] * 100).toFixed(1);
        let [x1, y1, x2, y2] = boxes[i];

        x1 *= ratios[0];
        x2 *= ratios[0];
        y1 *= ratios[1];
        y2 *= ratios[1];

        const width = x2 - x1;
        const height = y2 - y1;

        // Draw Box
        const color = colors.get(classes[i]);
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, width, height);

        // Draw Background Label
        ctx.fillStyle = color;
        const textWidth = ctx.measureText(klass + " - " + score + "%").width;
        const textHeight = parseInt(font, 10);
        const yText = y1 - (textHeight + 4);
        ctx.fillRect(
            x1 - 1,
            yText < 0 ? 0 : yText, 
            textWidth + 4, 
            textHeight + 4
        );

        // Draw Text
        ctx.fillStyle = "#ffffff";
        ctx.fillText(
            klass + " - " + score + "%", 
            x1 + 1, 
            yText < 0 ? 0 : yText
        );
    }
};

class Colors {
    constructor() {
        this.palette = [
            "#FF3838", "#FF9D97", "#FF701F", "#FFB21D", "#CFD231", "#48F90A", "#92CC17", "#3DDB86", "#1A9334", "#00D4BB",
            "#2C99A8", "#00C2FF", "#344593", "#6473FF", "#0018EC", "#8438FF", "#520085", "#CB38FF", "#FF95C8", "#FF37C7"
        ];
    }
    get(i) {
        return this.palette[i % this.palette.length];
    }
}
