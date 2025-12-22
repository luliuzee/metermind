"""
Lighting Effects - HDRI-style lighting, shadows, and exposure variations
Simulates realistic environmental lighting conditions
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import random
import math
from typing import Tuple, Optional


class HDRILighting:
    """Simulate HDRI-based environmental lighting"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def apply_directional_light(self, img: Image.Image,
                                 direction: str = 'top_left',
                                 intensity: float = 0.3) -> Image.Image:
        """Apply directional lighting gradient"""
        w, h = img.size
        img_array = np.array(img).astype(np.float32)

        # Create lighting gradient
        light_map = np.ones((h, w), dtype=np.float32)

        if direction == 'top_left':
            for y in range(h):
                for x in range(w):
                    dist = math.sqrt(x**2 + y**2)
                    max_dist = math.sqrt(w**2 + h**2)
                    light_map[y, x] = 1 + intensity * (1 - dist / max_dist)
        elif direction == 'top_right':
            for y in range(h):
                for x in range(w):
                    dist = math.sqrt((w - x)**2 + y**2)
                    max_dist = math.sqrt(w**2 + h**2)
                    light_map[y, x] = 1 + intensity * (1 - dist / max_dist)
        elif direction == 'bottom_left':
            for y in range(h):
                for x in range(w):
                    dist = math.sqrt(x**2 + (h - y)**2)
                    max_dist = math.sqrt(w**2 + h**2)
                    light_map[y, x] = 1 + intensity * (1 - dist / max_dist)
        elif direction == 'bottom_right':
            for y in range(h):
                for x in range(w):
                    dist = math.sqrt((w - x)**2 + (h - y)**2)
                    max_dist = math.sqrt(w**2 + h**2)
                    light_map[y, x] = 1 + intensity * (1 - dist / max_dist)
        elif direction == 'top':
            for y in range(h):
                light_map[y, :] = 1 + intensity * (1 - y / h)
        elif direction == 'bottom':
            for y in range(h):
                light_map[y, :] = 1 + intensity * (y / h)
        elif direction == 'left':
            for x in range(w):
                light_map[:, x] = 1 + intensity * (1 - x / w)
        elif direction == 'right':
            for x in range(w):
                light_map[:, x] = 1 + intensity * (x / w)

        # Apply lighting
        light_map = light_map[:, :, np.newaxis]
        img_array = img_array * light_map
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def apply_ambient_occlusion(self, img: Image.Image,
                                 center: Tuple[int, int],
                                 radius: int,
                                 strength: float = 0.2) -> Image.Image:
        """Apply ambient occlusion around gauge edges"""
        w, h = img.size
        img_array = np.array(img).astype(np.float32)

        # Create AO mask (darker around edges of circular gauge)
        y, x = np.ogrid[:h, :w]
        cx, cy = center
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)

        # AO is stronger just outside the gauge
        ao_inner = radius - 10
        ao_outer = radius + 30

        ao_mask = np.ones((h, w), dtype=np.float32)
        ring_mask = (dist >= ao_inner) & (dist <= ao_outer)

        # Gradient falloff
        ring_dist = np.abs(dist - radius)
        ring_dist = np.clip(ring_dist / 20, 0, 1)
        ao_mask[ring_mask] = 1 - strength * (1 - ring_dist[ring_mask])

        ao_mask = ao_mask[:, :, np.newaxis]
        img_array = img_array * ao_mask
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)


class ShadowEffects:
    """Generate realistic shadow effects"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def add_drop_shadow(self, img: Image.Image,
                        offset: Tuple[int, int] = (8, 8),
                        blur_radius: int = 10,
                        opacity: float = 0.4) -> Image.Image:
        """Add drop shadow behind gauge"""
        w, h = img.size

        # Create shadow layer
        shadow = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow)

        # Draw shadow ellipse (offset from center)
        cx, cy = w // 2, h // 2
        radius = min(w, h) // 2 - 30

        shadow_draw.ellipse([
            cx - radius + offset[0],
            cy - radius + offset[1],
            cx + radius + offset[0],
            cy + radius + offset[1]
        ], fill=(0, 0, 0, int(255 * opacity)))

        # Blur shadow
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        # Composite shadow under image
        if img.mode != 'RGBA':
            img = img.convert('RGBA')

        result = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        result = Image.alpha_composite(result, shadow)
        result = Image.alpha_composite(result, img)

        return result.convert('RGB')

    def add_harsh_shadow(self, img: Image.Image,
                         direction: str = 'bottom_right',
                         intensity: float = 0.5) -> Image.Image:
        """Add harsh directional shadow (simulates strong sunlight)"""
        w, h = img.size
        img_array = np.array(img).astype(np.float32)

        # Create shadow mask
        shadow_mask = np.ones((h, w), dtype=np.float32)

        # Shadow region based on direction
        shadow_width = int(w * 0.4)
        shadow_height = int(h * 0.4)

        if 'right' in direction:
            start_x = w - shadow_width
            for x in range(start_x, w):
                gradient = (x - start_x) / shadow_width
                shadow_mask[:, x] = 1 - intensity * gradient
        if 'left' in direction:
            for x in range(shadow_width):
                gradient = 1 - x / shadow_width
                shadow_mask[:, x] = 1 - intensity * gradient
        if 'bottom' in direction:
            start_y = h - shadow_height
            for y in range(start_y, h):
                gradient = (y - start_y) / shadow_height
                shadow_mask[y, :] *= 1 - intensity * gradient * 0.5
        if 'top' in direction:
            for y in range(shadow_height):
                gradient = 1 - y / shadow_height
                shadow_mask[y, :] *= 1 - intensity * gradient * 0.5

        shadow_mask = shadow_mask[:, :, np.newaxis]
        img_array = img_array * shadow_mask
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)


class ExposureEffects:
    """Exposure and camera-related effects"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def apply_overexposure(self, img: Image.Image,
                            amount: float = 0.3) -> Image.Image:
        """Apply overexposure/bloom effect"""
        # Increase brightness
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1 + amount)

        # Add bloom (blur bright areas)
        img_array = np.array(img).astype(np.float32)

        # Find bright pixels
        brightness = np.mean(img_array, axis=2)
        bright_mask = brightness > 200

        # Create bloom layer
        bloom = img_array.copy()
        bloom[~bright_mask] = 0

        # Blur bloom
        bloom_img = Image.fromarray(bloom.astype(np.uint8))
        bloom_img = bloom_img.filter(ImageFilter.GaussianBlur(radius=10))
        bloom_array = np.array(bloom_img).astype(np.float32)

        # Add bloom to original
        img_array = img_array + bloom_array * amount
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def apply_underexposure(self, img: Image.Image,
                             amount: float = 0.3) -> Image.Image:
        """Apply underexposure (dark/low-light) effect"""
        # Reduce brightness
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(1 - amount)

        # Increase contrast slightly
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(1 + amount * 0.3)

        # Add noise (low light noise)
        img_array = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 5 * amount, img_array.shape)
        img_array = img_array + noise
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def apply_color_temperature(self, img: Image.Image,
                                  temperature: str = 'neutral') -> Image.Image:
        """Apply color temperature shift"""
        img_array = np.array(img).astype(np.float32)

        if temperature == 'warm':
            # Warmer (more red/yellow)
            img_array[:, :, 0] *= 1.08  # Red
            img_array[:, :, 1] *= 1.02  # Green
            img_array[:, :, 2] *= 0.92  # Blue
        elif temperature == 'cool':
            # Cooler (more blue)
            img_array[:, :, 0] *= 0.92  # Red
            img_array[:, :, 1] *= 0.98  # Green
            img_array[:, :, 2] *= 1.08  # Blue
        elif temperature == 'fluorescent':
            # Greenish tint
            img_array[:, :, 0] *= 0.95
            img_array[:, :, 1] *= 1.05
            img_array[:, :, 2] *= 0.98
        elif temperature == 'tungsten':
            # Orange/warm indoor
            img_array[:, :, 0] *= 1.12
            img_array[:, :, 1] *= 1.00
            img_array[:, :, 2] *= 0.85

        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        return Image.fromarray(img_array)


def apply_lighting_effects(img: Image.Image,
                           lighting_type: str = 'auto',
                           gauge_center: Tuple[int, int] = None,
                           gauge_radius: int = 200) -> Tuple[Image.Image, dict]:
    """Apply comprehensive lighting effects"""

    params = {'lighting_type': lighting_type, 'effects_applied': []}
    w, h = img.size

    if gauge_center is None:
        gauge_center = (w // 2, h // 2)

    # Lighting presets
    if lighting_type == 'auto':
        lighting_type = random.choice([
            'natural_daylight', 'indoor_soft', 'industrial',
            'harsh_sun', 'low_light', 'studio'
        ])
        params['lighting_type'] = lighting_type

    hdri = HDRILighting()
    shadows = ShadowEffects()
    exposure = ExposureEffects()

    if lighting_type == 'natural_daylight':
        # Soft directional light, neutral temperature
        direction = random.choice(['top_left', 'top_right', 'top'])
        img = hdri.apply_directional_light(img, direction, intensity=0.2)
        img = shadows.add_drop_shadow(img, offset=(6, 6), blur_radius=8, opacity=0.3)
        params['effects_applied'].extend(['directional_light', 'drop_shadow'])

    elif lighting_type == 'indoor_soft':
        # Even lighting, slight warm tint
        img = hdri.apply_ambient_occlusion(img, gauge_center, gauge_radius, strength=0.15)
        img = exposure.apply_color_temperature(img, 'warm')
        img = shadows.add_drop_shadow(img, offset=(4, 4), blur_radius=12, opacity=0.2)
        params['effects_applied'].extend(['ambient_occlusion', 'warm_temperature', 'soft_shadow'])

    elif lighting_type == 'industrial':
        # Fluorescent lighting, harsh shadows
        img = exposure.apply_color_temperature(img, 'fluorescent')
        direction = random.choice(['top', 'top_left', 'top_right'])
        img = hdri.apply_directional_light(img, direction, intensity=0.25)
        img = shadows.add_drop_shadow(img, offset=(10, 10), blur_radius=6, opacity=0.4)
        params['effects_applied'].extend(['fluorescent', 'directional_light', 'hard_shadow'])

    elif lighting_type == 'harsh_sun':
        # Strong directional light, high contrast
        direction = random.choice(['top_left', 'top_right'])
        img = hdri.apply_directional_light(img, direction, intensity=0.4)
        img = shadows.add_harsh_shadow(img, 'bottom_right', intensity=0.4)
        if random.random() > 0.5:
            img = exposure.apply_overexposure(img, amount=0.15)
        params['effects_applied'].extend(['harsh_directional', 'harsh_shadow'])

    elif lighting_type == 'low_light':
        # Dark environment, underexposed
        img = exposure.apply_underexposure(img, amount=0.25)
        img = exposure.apply_color_temperature(img, 'tungsten')
        img = hdri.apply_ambient_occlusion(img, gauge_center, gauge_radius, strength=0.25)
        params['effects_applied'].extend(['underexposed', 'tungsten', 'ambient_occlusion'])

    elif lighting_type == 'studio':
        # Clean, even lighting
        img = shadows.add_drop_shadow(img, offset=(5, 5), blur_radius=10, opacity=0.25)
        img = hdri.apply_ambient_occlusion(img, gauge_center, gauge_radius, strength=0.1)
        params['effects_applied'].extend(['soft_shadow', 'light_ao'])

    return img, params
