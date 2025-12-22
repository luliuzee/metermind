"""
Augmentation pipeline for synthetic gauge images
Simulates real-world variations: lighting, angles, noise, blur
"""

import numpy as np
from PIL import Image
import cv2
import random
from typing import Tuple, Optional


class GaugeAugmentor:
    """Apply realistic augmentations to synthetic gauge images"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def apply_perspective(self, img: Image.Image, strength: float = 0.15) -> Image.Image:
        """Apply random perspective transform to simulate viewing angle"""
        img_array = np.array(img)
        h, w = img_array.shape[:2]

        # Random perspective distortion
        margin = int(w * strength)

        # Source points (corners)
        src_pts = np.float32([
            [0, 0], [w, 0], [w, h], [0, h]
        ])

        # Destination points with random offsets
        dst_pts = np.float32([
            [random.randint(0, margin), random.randint(0, margin)],
            [w - random.randint(0, margin), random.randint(0, margin)],
            [w - random.randint(0, margin), h - random.randint(0, margin)],
            [random.randint(0, margin), h - random.randint(0, margin)]
        ])

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        result = cv2.warpPerspective(img_array, M, (w, h),
                                      borderMode=cv2.BORDER_REFLECT)

        return Image.fromarray(result)

    def apply_rotation(self, img: Image.Image, max_angle: float = 15) -> Image.Image:
        """Apply random rotation"""
        angle = random.uniform(-max_angle, max_angle)
        return img.rotate(angle, resample=Image.BILINEAR, fillcolor=(240, 240, 235))

    def apply_brightness_contrast(self, img: Image.Image,
                                    brightness_range: Tuple[float, float] = (0.7, 1.3),
                                    contrast_range: Tuple[float, float] = (0.8, 1.2)) -> Image.Image:
        """Adjust brightness and contrast"""
        img_array = np.array(img).astype(np.float32)

        brightness = random.uniform(*brightness_range)
        contrast = random.uniform(*contrast_range)

        # Apply adjustments
        img_array = img_array * contrast
        img_array = img_array + (brightness - 1) * 128
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def apply_gaussian_blur(self, img: Image.Image, max_radius: float = 1.5) -> Image.Image:
        """Apply slight gaussian blur"""
        if random.random() > 0.5:
            radius = random.uniform(0.3, max_radius)
            img_array = np.array(img)
            kernel_size = int(radius * 2) * 2 + 1  # Must be odd
            blurred = cv2.GaussianBlur(img_array, (kernel_size, kernel_size), radius)
            return Image.fromarray(blurred)
        return img

    def apply_noise(self, img: Image.Image, noise_level: float = 0.03) -> Image.Image:
        """Add gaussian noise"""
        if random.random() > 0.5:
            img_array = np.array(img).astype(np.float32)
            noise = np.random.normal(0, noise_level * 255, img_array.shape)
            noisy = img_array + noise
            noisy = np.clip(noisy, 0, 255).astype(np.uint8)
            return Image.fromarray(noisy)
        return img

    def apply_shadow(self, img: Image.Image) -> Image.Image:
        """Add random shadow overlay"""
        if random.random() > 0.6:
            img_array = np.array(img).astype(np.float32)
            h, w = img_array.shape[:2]

            # Create random shadow gradient
            shadow = np.ones((h, w), dtype=np.float32)

            # Random shadow direction
            direction = random.choice(['left', 'right', 'top', 'bottom', 'corner'])

            if direction == 'left':
                for i in range(w // 3):
                    shadow[:, i] = 0.7 + 0.3 * (i / (w // 3))
            elif direction == 'right':
                for i in range(w // 3):
                    shadow[:, w - 1 - i] = 0.7 + 0.3 * (i / (w // 3))
            elif direction == 'top':
                for i in range(h // 3):
                    shadow[i, :] = 0.7 + 0.3 * (i / (h // 3))
            elif direction == 'bottom':
                for i in range(h // 3):
                    shadow[h - 1 - i, :] = 0.7 + 0.3 * (i / (h // 3))
            else:  # corner
                y, x = np.ogrid[:h, :w]
                corner_x = random.choice([0, w])
                corner_y = random.choice([0, h])
                dist = np.sqrt((x - corner_x)**2 + (y - corner_y)**2)
                max_dist = np.sqrt(w**2 + h**2) / 2
                shadow = 0.7 + 0.3 * np.minimum(dist / max_dist, 1)

            # Apply shadow
            shadow = shadow[:, :, np.newaxis]
            img_array = img_array * shadow
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)

            return Image.fromarray(img_array)
        return img

    def apply_vignette(self, img: Image.Image, strength: float = 0.3) -> Image.Image:
        """Add vignette effect (darker corners)"""
        if random.random() > 0.5:
            img_array = np.array(img).astype(np.float32)
            h, w = img_array.shape[:2]

            # Create vignette mask
            y, x = np.ogrid[:h, :w]
            cx, cy = w // 2, h // 2
            dist = np.sqrt((x - cx)**2 + (y - cy)**2)
            max_dist = np.sqrt(cx**2 + cy**2)

            vignette = 1 - strength * (dist / max_dist) ** 2
            vignette = vignette[:, :, np.newaxis]

            img_array = img_array * vignette
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)

            return Image.fromarray(img_array)
        return img

    def apply_jpeg_compression(self, img: Image.Image,
                                quality_range: Tuple[int, int] = (70, 95)) -> Image.Image:
        """Simulate JPEG compression artifacts"""
        if random.random() > 0.6:
            quality = random.randint(*quality_range)
            img_array = np.array(img)
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            _, encoded = cv2.imencode('.jpg', cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR), encode_param)
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            return Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))
        return img

    def apply_color_shift(self, img: Image.Image) -> Image.Image:
        """Apply slight color/hue shift"""
        if random.random() > 0.7:
            img_array = np.array(img)
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV).astype(np.float32)

            # Slight hue shift
            hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-10, 10)) % 180
            # Slight saturation adjustment
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.9, 1.1), 0, 255)

            hsv = hsv.astype(np.uint8)
            rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            return Image.fromarray(rgb)
        return img

    def augment(self, img: Image.Image, intensity: str = "medium") -> Image.Image:
        """Apply full augmentation pipeline

        Args:
            img: Input PIL Image
            intensity: "light", "medium", or "heavy"
        """
        if intensity == "light":
            # Minimal augmentation
            img = self.apply_rotation(img, max_angle=5)
            img = self.apply_brightness_contrast(img, (0.9, 1.1), (0.95, 1.05))
        elif intensity == "medium":
            # Standard augmentation
            img = self.apply_rotation(img, max_angle=10)
            img = self.apply_perspective(img, strength=0.1)
            img = self.apply_brightness_contrast(img)
            img = self.apply_gaussian_blur(img, max_radius=1.0)
            img = self.apply_noise(img, noise_level=0.02)
            img = self.apply_shadow(img)
            img = self.apply_vignette(img, strength=0.2)
        else:  # heavy
            # Aggressive augmentation
            img = self.apply_rotation(img, max_angle=15)
            img = self.apply_perspective(img, strength=0.15)
            img = self.apply_brightness_contrast(img, (0.6, 1.4), (0.7, 1.3))
            img = self.apply_gaussian_blur(img, max_radius=2.0)
            img = self.apply_noise(img, noise_level=0.04)
            img = self.apply_shadow(img)
            img = self.apply_vignette(img, strength=0.4)
            img = self.apply_color_shift(img)
            img = self.apply_jpeg_compression(img, (60, 85))

        return img
