// Post-processing Utils

/**
 * Non-Maximum Suppression (NMS)
 * @param {Array} boxes [[x1,y1,x2,y2, score, class], ...]
 * @param {Number} iouThreshold 
 * @returns 
 */
export function nonMaxSuppression(boxes, iouThreshold) {
    // Sort by score descending
    boxes.sort((a, b) => b[4] - a[4]);

    const result = [];
    while (boxes.length > 0) {
        const best = boxes.shift();
        result.push(best);

        // Filter out boxes that overlap too much
        boxes = boxes.filter(box => {
            return iou(best, box) < iouThreshold;
        });
    }
    return result;
}

function iou(box1, box2) {
    const x1 = Math.max(box1[0], box2[0]);
    const y1 = Math.max(box1[1], box2[1]);
    const x2 = Math.min(box1[2], box2[2]);
    const y2 = Math.min(box1[3], box2[3]);

    const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const area1 = (box1[2] - box1[0]) * (box1[3] - box1[1]);
    const area2 = (box2[2] - box2[0]) * (box2[3] - box2[1]);

    return intersection / (area1 + area2 - intersection);
}

/**
 * Parse YOLOv8 Output
 * Output shape: [1, 84, 8400] (for 640x640 model)
 * 84 rows: 4 box coords (xc, yc, w, h) + 80 class scores
 */
export function postprocess(tensor, threshold, modelWidth, modelHeight) {
    const output = tensor.data; // Float32Array
    const [batch, channels, anchors] = tensor.dims; 
    // channels = 84, anchors = 8400
    
    const boxes = [];

    // Loop through anchors
    for (let i = 0; i < anchors; i++) {
        // Find max class score
        let maxScore = 0;
        let maxClass = -1;

        // Scores start at index 4 (0-3 are box)
        for (let c = 0; c < 80; c++) {
            const score = output[(c + 4) * anchors + i];
            if (score > maxScore) {
                maxScore = score;
                maxClass = c;
            }
        }

        if (maxScore > threshold) {
            const xc = output[0 * anchors + i];
            const yc = output[1 * anchors + i];
            const w = output[2 * anchors + i];
            const h = output[3 * anchors + i];

            const x1 = xc - w / 2;
            const y1 = yc - h / 2;
            const x2 = xc + w / 2;
            const y2 = yc + h / 2;

            boxes.push([x1, y1, x2, y2, maxScore, maxClass]);
        }
    }

    return nonMaxSuppression(boxes, 0.45);
}
