# Fal.ai API Integration for Camera Angle Selector

## Executive Summary

This document outlines the findings and integration strategy for utilizing the existing Camera Angle Selector with the fal.ai Qwen Image Edit API instead of running local inference. The integration is highly feasible and can leverage the existing 96 camera angle combinations with fal.ai's hosted API.

## Current Camera Angle Selector Architecture

### Overview

The ComfyUI Camera Angle Selector provides an interactive 3D interface for selecting camera angles for the Qwen-Image-Edit-2511 AI model. It generates **96 unique camera angle combinations**:

- **8 view directions** (azimuth: 0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°)
- **4 height angles** (elevation: low-angle, eye-level, elevated, high-angle)
- **3 shot sizes** (distance: close-up, medium shot, wide shot)

### Current Output Format

The node outputs formatted prompt strings:

```python
<sks> {direction} {height} {shot_size}

# Examples:
"<sks> front view low-angle shot close-up"
"<sks> right side view eye-level shot medium shot"
"<sks> back view high-angle shot wide shot"
```

### Key Files

- `camera_angle_selector.py` - Backend Python node class
- `web/js/camera_angle_extension.js` - Three.js 3D visualization interface

## Fal.ai Qwen Image Edit API

### Available Endpoints

1. **Base endpoint**: `fal-ai/qwen-image-edit-2511/lora`
   - Supports custom LoRA with camera angle control

2. **Multi-angle endpoint**: `fal-ai/qwen-image-edit-2511-multiple-angles`
   - Pre-configured for camera angle operations
   - Built-in multiple angles LoRA

### API Parameters

#### Required Parameters
```python
{
    "prompt": str,              # Natural language edit description
    "image_url": str            # Source image URL (must be publicly accessible)
}
```

#### Optional Parameters
```python
{
    "loras": [                  # For lora endpoint only
        {
            "path": str,        # LoRA weights URL
            "scale": float      # Default: 1.0, controls LoRA strength
        }
    ],
    "num_inference_steps": int, # Default: 28
    "guidance_scale": float,    # Default: 4.5
    "num_images": int,          # Default: 1, max: 4
    "enable_safety_checker": bool,

    # For multiple-angles endpoint:
    "horizontal_angle": float,  # Azimuth in degrees (0-360)
    "vertical_angle": float,    # Elevation in degrees (-30 to 90)
    "zoom": float              # Distance (0=wide, 5=medium, 10=close-up)
}
```

### Camera Angle Mapping

The fal.ai multiple-angles LoRA provides the same **96 poses** as our selector:

| Parameter | Values | Description |
|-----------|--------|-------------|
| `horizontal_angle` | 0°, 45°, 90°, 135°, 180°, 225°, 270°, 315° | Azimuth (8 directions) |
| `vertical_angle` | -30°, 0°, 30°, 60° | Elevation (4 heights) |
| `zoom` | 10, 5, 0 | Distance (3 shot sizes) |

## Integration Strategy

### Option 1: Use Multiple-Angles Endpoint (Recommended)

This approach uses the pre-configured endpoint optimized for camera angle control.

#### Node Architecture

```python
# New node: CameraAngleSelector_FalAPI

class CameraAngleSelector_FalAPI:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "selected_indices": ("STRING", {"default": "[]"}),
                "fal_api_key": ("STRING", {"default": ""}),
                "num_inference_steps": ("INT", {"default": 28, "min": 1, "max": 50}),
                "guidance_scale": ("FLOAT", {"default": 4.5, "min": 1.0, "max": 10.0}),
            },
            "optional": {
                "additional_prompt": ("STRING", {"default": "", "multiline": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate_angles"
    CATEGORY = "image/camera_angles"

    def generate_angles(self, image, selected_indices, fal_api_key,
                       num_inference_steps, guidance_scale, additional_prompt=""):
        import fal_client
        import json
        import os

        # Set API key
        os.environ['FAL_KEY'] = fal_api_key

        # Parse selected indices
        indices = json.loads(selected_indices)

        # Upload image to temporary storage (you'll need to implement this)
        image_url = self.upload_image_to_storage(image)

        results = []
        for idx in indices:
            # Map index to camera parameters
            direction_idx, height_idx, size_idx = self.index_to_params(idx)

            # Convert to API parameters
            horizontal_angle = direction_idx * 45  # 0, 45, 90, ..., 315
            vertical_angles = [-30, 0, 30, 60]
            vertical_angle = vertical_angles[height_idx]
            zooms = [10, 5, 0]  # close-up, medium, wide
            zoom = zooms[size_idx]

            # Build prompt
            angle_info = self.get_angle_info(idx)
            prompt = f"<sks> {angle_info['direction']} {angle_info['height']} {angle_info['size']}"
            if additional_prompt:
                prompt += f", {additional_prompt}"

            # Call fal.ai API
            result = fal_client.subscribe(
                "fal-ai/qwen-image-edit-2511-multiple-angles",
                arguments={
                    "image_url": image_url,
                    "prompt": prompt,
                    "horizontal_angle": horizontal_angle,
                    "vertical_angle": vertical_angle,
                    "zoom": zoom,
                    "num_inference_steps": num_inference_steps,
                    "guidance_scale": guidance_scale,
                }
            )

            # Download and process result
            result_image = self.download_image(result['images'][0]['url'])
            results.append(result_image)

        return (results,)

    def index_to_params(self, idx):
        """Convert flat index to (direction, height, size)"""
        # 96 total = 8 directions × 4 heights × 3 sizes
        direction_idx = idx // 12  # 0-7
        remainder = idx % 12
        height_idx = remainder // 3  # 0-3
        size_idx = remainder % 3  # 0-2
        return direction_idx, height_idx, size_idx

    def get_angle_info(self, idx):
        """Get angle information from CAMERA_ANGLES array"""
        from camera_angle_selector import CAMERA_ANGLES
        return CAMERA_ANGLES[idx]

    def upload_image_to_storage(self, image):
        """Upload image to public storage and return URL"""
        # TODO: Implement upload to S3/Cloudflare/etc.
        # For now, raise an error with instructions
        raise NotImplementedError(
            "Image upload not implemented. You need to upload the image to "
            "a publicly accessible URL (S3, Cloudflare R2, etc.)"
        )

    def download_image(self, url):
        """Download image from URL and convert to ComfyUI format"""
        import requests
        import numpy as np
        from PIL import Image
        import io

        response = requests.get(url)
        pil_image = Image.open(io.BytesIO(response.content))

        # Convert to ComfyUI tensor format (B, H, W, C) normalized to [0, 1]
        image_array = np.array(pil_image).astype(np.float32) / 255.0
        return image_array
```

#### Integration with Existing UI

The existing Three.js interface can remain unchanged! It will still:
- Display the 96 camera positions
- Allow user selection
- Output `selected_indices` JSON string

The only change needed is to create a new node that:
1. Accepts the `selected_indices` from the UI
2. Converts them to fal.ai API calls
3. Returns the generated images

### Option 2: Use Generic LoRA Endpoint

This approach uses the base endpoint with a custom or public LoRA.

```python
# Alternative implementation using lora endpoint

def generate_angles_with_lora(self, image, selected_indices, fal_api_key,
                               lora_url, lora_scale=1.0):
    import fal_client
    import json
    import os

    os.environ['FAL_KEY'] = fal_api_key
    image_url = self.upload_image_to_storage(image)

    indices = json.loads(selected_indices)
    results = []

    for idx in indices:
        angle_info = self.get_angle_info(idx)
        prompt = f"<sks> {angle_info['direction']} {angle_info['height']} {angle_info['size']}"

        result = fal_client.subscribe(
            "fal-ai/qwen-image-edit-2511/lora",
            arguments={
                "image_url": image_url,
                "prompt": prompt,
                "loras": [
                    {
                        "path": lora_url,  # e.g., fal.ai's multiple-angles LoRA
                        "scale": lora_scale
                    }
                ],
                "num_inference_steps": 28,
                "guidance_scale": 4.5,
            }
        )

        result_image = self.download_image(result['images'][0]['url'])
        results.append(result_image)

    return (results,)
```

### Error Handling & Retry Logic

```python
import time

def api_call_with_retry(self, endpoint, arguments, max_retries=3):
    """Robust API call with exponential backoff"""
    import fal_client

    for attempt in range(max_retries):
        try:
            result = fal_client.subscribe(endpoint, arguments=arguments)
            return result
        except Exception as e:
            if attempt == max_retries - 1:
                raise Exception(f"API call failed after {max_retries} attempts: {str(e)}")

            wait_time = 2 ** attempt  # 1s, 2s, 4s
            print(f"Attempt {attempt + 1} failed, retrying in {wait_time}s: {str(e)}")
            time.sleep(wait_time)
```

### Batch Processing Optimization

```python
def generate_angles_batch(self, image, selected_indices, fal_api_key, batch_size=4):
    """Process multiple angles in parallel using fal.ai's batch capabilities"""
    import fal_client
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed

    os.environ['FAL_KEY'] = fal_api_key
    image_url = self.upload_image_to_storage(image)
    indices = json.loads(selected_indices)

    def process_angle(idx):
        direction_idx, height_idx, size_idx = self.index_to_params(idx)
        horizontal_angle = direction_idx * 45
        vertical_angle = [-30, 0, 30, 60][height_idx]
        zoom = [10, 5, 0][size_idx]

        angle_info = self.get_angle_info(idx)
        prompt = f"<sks> {angle_info['direction']} {angle_info['height']} {angle_info['size']}"

        result = self.api_call_with_retry(
            "fal-ai/qwen-image-edit-2511-multiple-angles",
            {
                "image_url": image_url,
                "prompt": prompt,
                "horizontal_angle": horizontal_angle,
                "vertical_angle": vertical_angle,
                "zoom": zoom,
            }
        )
        return self.download_image(result['images'][0]['url'])

    # Process in parallel
    results = []
    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        future_to_idx = {executor.submit(process_angle, idx): idx for idx in indices}
        for future in as_completed(future_to_idx):
            results.append(future.result())

    return results
```

## Implementation Workflow

```mermaid
graph TD
    A[User selects cameras in 3D UI] --> B[selected_indices JSON]
    B --> C[CameraAngleSelector_FalAPI node]
    C --> D[Upload input image to public storage]
    D --> E[For each selected index]
    E --> F[Convert index to camera parameters]
    F --> G[Build prompt with angle info]
    G --> H[Call fal.ai API with parameters]
    H --> I[Download result image]
    I --> J{More indices?}
    J -->|Yes| E
    J -->|No| K[Return all generated images]
```

## Key Considerations

### 1. Image Storage Requirements

**Challenge**: The fal.ai API requires images to be accessible via public URL.

**Solutions**:
- **Cloudflare R2** (recommended): Free tier with generous limits
- **AWS S3**: Reliable but has costs
- **Temporary upload services**: For quick testing
- **Self-hosted**: nginx with public access

```python
# Example: Upload to Cloudflare R2
import boto3
from botocore.config import Config

def upload_to_r2(image_data, filename):
    s3 = boto3.client(
        's3',
        endpoint_url=f'https://{ACCOUNT_ID}.r2.cloudflarestorage.com',
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_ACCESS_KEY,
        config=Config(signature_version='s3v4'),
    )

    s3.upload_fileobj(
        image_data,
        BUCKET_NAME,
        filename,
        ExtraArgs={'ACL': 'public-read'}
    )

    return f"https://pub-{SUBDOMAIN}.r2.dev/{filename}"
```

### 2. Cost Analysis

**Fal.ai Pricing** (as of 2026):
- Qwen-Image-Edit-2511: ~$0.01-0.03 per image
- For 96 camera angles: ~$0.96-2.88 per input image
- Consider budget limits for batch processing

**Cost Optimization**:
- Allow users to select fewer angles
- Implement caching for repeated generations
- Use lower `num_inference_steps` for previews (faster + cheaper)

### 3. Performance Considerations

**API Latency**:
- Single image: ~3-10 seconds per angle
- 96 angles sequentially: ~5-15 minutes
- With parallel processing (4 workers): ~1-4 minutes

**Optimization Strategies**:
1. **Parallel processing**: Use ThreadPoolExecutor for concurrent API calls
2. **Progressive loading**: Display images as they complete
3. **Preview mode**: Generate subset of angles first
4. **Caching**: Store results to avoid regeneration

### 4. Authentication & Security

```python
# Secure API key handling
import os

class CameraAngleSelector_FalAPI:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # ... other inputs ...
            },
            "optional": {
                # Don't expose API key in UI - use environment variable
                "use_env_api_key": ("BOOLEAN", {"default": True}),
            }
        }

    def generate_angles(self, **kwargs):
        # Check environment variable first
        api_key = os.environ.get('FAL_KEY')
        if not api_key:
            raise ValueError(
                "FAL_KEY not found in environment variables. "
                "Set it with: export FAL_KEY='your-key-here'"
            )

        os.environ['FAL_KEY'] = api_key
        # ... rest of implementation
```

### 5. Compatibility with Existing Workflow

**Advantages**:
- ✅ No changes needed to the 3D UI
- ✅ Same 96 camera angle combinations
- ✅ Same prompt format (`<sks> direction height size`)
- ✅ Can coexist with local inference node

**Migration Path**:
1. Keep existing `CameraAngleSelector` node
2. Add new `CameraAngleSelector_FalAPI` node
3. Users choose which to use based on needs
4. Both nodes use same UI extension

## Example ComfyUI Workflow

```python
# Workflow structure:

[Load Image] --> [CameraAngleSelector_FalAPI]
                        ↓
                 [Preview Images]
                        ↓
                 [Save Image Batch]

# Or parallel workflow:
                        ┌─> [CameraAngleSelector] (local)
[3D UI Selection] ------┤
                        └─> [CameraAngleSelector_FalAPI] (cloud)
```

## Installation & Setup

```bash
# 1. Install fal.ai client
pip install fal-client

# 2. Set up API key
export FAL_KEY='your-fal-api-key-here'

# 3. Install image storage dependencies (choose one)
pip install boto3  # For S3/R2
# OR
pip install cloudinary  # For Cloudinary

# 4. No changes needed to existing camera angle selector files
```

## Testing Strategy

```python
# test_fal_integration.py

def test_single_angle():
    """Test generating a single camera angle"""
    node = CameraAngleSelector_FalAPI()
    result = node.generate_angles(
        image=test_image,
        selected_indices='[0]',  # Front view, low-angle, close-up
        fal_api_key=os.environ['FAL_KEY'],
        num_inference_steps=28,
        guidance_scale=4.5
    )
    assert len(result) == 1
    assert result[0].shape[-1] == 3  # RGB image

def test_multiple_angles():
    """Test generating multiple camera angles"""
    node = CameraAngleSelector_FalAPI()
    result = node.generate_angles(
        image=test_image,
        selected_indices='[0, 12, 24]',  # 3 different angles
        fal_api_key=os.environ['FAL_KEY'],
        num_inference_steps=28,
        guidance_scale=4.5
    )
    assert len(result) == 3

def test_index_to_params_conversion():
    """Test camera parameter conversion"""
    node = CameraAngleSelector_FalAPI()

    # Index 0: front (0°), low (-30°), close (10)
    d, h, s = node.index_to_params(0)
    assert d == 0 and h == 0 and s == 0

    # Index 95: back-left-quarter (315°), high (60°), wide (0)
    d, h, s = node.index_to_params(95)
    assert d == 7 and h == 3 and s == 2
```

## Conclusion

### Feasibility: ✅ **Highly Feasible**

The integration is straightforward because:
1. The fal.ai API directly supports the same 96 camera angle combinations
2. The existing 3D UI requires no changes
3. The prompt format is compatible
4. The LoRA model is specifically designed for this use case

### Recommended Approach

**Phase 1**: Create new node `CameraAngleSelector_FalAPI` with basic functionality
- Use `fal-ai/qwen-image-edit-2511-multiple-angles` endpoint
- Implement sequential processing first
- Handle image upload (S3/R2)
- Basic error handling

**Phase 2**: Optimize performance
- Add parallel processing (ThreadPoolExecutor)
- Implement caching
- Add progress indicators
- Batch optimization

**Phase 3**: Enhanced features
- Cost estimation before generation
- Preview mode (subset of angles)
- Result comparison with local inference
- Advanced prompt customization

### Benefits Over Local Inference

1. **No GPU required** - Runs on any machine
2. **Consistent performance** - No hardware variations
3. **Scalability** - Process many images without local resources
4. **Maintenance-free** - No model updates or CUDA issues
5. **Access to latest models** - Automatic model improvements

### Tradeoffs

1. **Cost**: Per-image API fees vs. one-time GPU investment
2. **Latency**: Network round-trip vs. local processing
3. **Privacy**: Images sent to fal.ai vs. local processing
4. **Dependency**: Requires internet connection & API availability

## References & Resources

- [Qwen Image Edit 2511 API Documentation](https://fal.ai/models/fal-ai/qwen-image-edit-2511/lora/api)
- [Qwen Image Edit 2511 Multiple Angles](https://fal.ai/models/fal-ai/qwen-image-edit-2511-multiple-angles/api)
- [Qwen Image Edit 2511 Developer Guide](https://fal.ai/learn/devs/qwen-image-edit-2511-developer-guide)
- [fal.ai Multiple Angles LoRA on Hugging Face](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA)
- [ComfyUI Camera Angle Selector Repository](https://github.com/NickPittas/ComfyUI_CameraAngleSelector)
- [Example Implementation: qwenmultiangle UI](https://github.com/amrrs/qwenmultiangle)

---

**Document Version**: 1.0
**Date**: 2026-01-11
**Author**: Claude Code Analysis
