# API Contract

## POST /predict

Accepts a multipart form data request containing an image file.

**Request:**
- Content-Type: multipart/form-data
- Body:
  - image: The image file to analyze (PNG or JPEG). Max size: 5 MB.

**Response (200 OK):**
`json
{
  "grade": 2,
  "label": "KL 2",
  "probabilities": {
    "KL0": 0.05,
    "KL1": 0.15,
    "KL2": 0.60,
    "KL3": 0.15,
    "KL4": 0.05
  },
  "gradcam_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
  "warnings": [
    "Image aspect ratio is outside 0.8-1.25. The models were trained on cropped single-knee images and dropped sharply on wide strips."
  ],
  "disclaimer": "The model expects a cropped single-knee X-ray. It is not validated on full radiographs or wide strips. Performance dropped substantially on an independent dataset (macro-F1 0.27-0.31 average per model type vs 0.64-0.69 on test). Heatmaps are supportive, not proof.",
  "model_info": "3-seed DenseNet-121 logit ensemble",
  "temperature": 1.3746,
  "gradcam_layer": "PRIMARY (features.norm5) from seed 42"
}
`

## Error Codes

- 400 Bad Request: Not a valid image file.
- 401 Unauthorized: Bad or missing API key.
- 413 Payload Too Large: File size exceeds the 5 MB limit.
- 415 Unsupported Media Type: Wrong file type (must be PNG or JPEG).
- 429 Too Many Requests: Rate limit exceeded.
- 500 Internal Server Error: Generic internal processing error.
