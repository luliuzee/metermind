"""
3D Effects - Perspective transforms, reflections, and glass effects
Creates realistic viewing angle and surface effects
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import cv2
import random
import math
from typing import Tuple, Optional


class PerspectiveTransform:
    """Apply realistic 3D perspective transformations"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def apply_perspective(self, img: Image.Image,
                          horizontal_angle: float = 0,
                          vertical_angle: float = 0,
                          strength: float = 0.15) -> Image.Image:
        """
        Apply perspective transform to simulate viewing angle

        Args:
            img: Input image
            horizontal_angle: Left/right viewing angle (-45 to 45 degrees)
            vertical_angle: Up/down viewing angle (-30 to 30 degrees)
            strength: Overall transform strength (0-1)
        """
        img_array = np.array(img)
        h, w = img_array.shape[:2]

        # Calculate perspective offsets based on angles
        h_offset = int(w * strength * math.sin(math.radians(horizontal_angle)) * 0.5)
        v_offset = int(h * strength * math.sin(math.radians(vertical_angle)) * 0.5)

        # Source points (original corners)
        src_pts = np.float32([
            [0, 0],           # Top-left
            [w, 0],           # Top-right
            [w, h],           # Bottom-right
            [0, h]            # Bottom-left
        ])

        # Destination points (transformed corners)
        # Horizontal perspective (left-right tilt)
        if horizontal_angle > 0:  # Viewing from right
            dst_pts = np.float32([
                [h_offset, v_offset],
                [w - h_offset//2, -v_offset//2],
                [w - h_offset//2, h + v_offset//2],
                [h_offset, h - v_offset]
            ])
        elif horizontal_angle < 0:  # Viewing from left
            dst_pts = np.float32([
                [-h_offset//2, -v_offset//2],
                [w + h_offset, v_offset],
                [w + h_offset, h - v_offset],
                [-h_offset//2, h + v_offset//2]
            ])
        else:
            dst_pts = src_pts.copy()

        # Add vertical perspective
        if vertical_angle > 0:  # Viewing from above
            dst_pts[0][0] += v_offset // 2
            dst_pts[1][0] -= v_offset // 2
            dst_pts[0][1] += abs(v_offset)
            dst_pts[1][1] += abs(v_offset)
        elif vertical_angle < 0:  # Viewing from below
            dst_pts[2][0] -= v_offset // 2
            dst_pts[3][0] += v_offset // 2
            dst_pts[2][1] -= abs(v_offset)
            dst_pts[3][1] -= abs(v_offset)

        # Compute perspective transform matrix
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)

        # Apply transform
        result = cv2.warpPerspective(img_array, M, (w, h),
                                      borderMode=cv2.BORDER_REFLECT,
                                      flags=cv2.INTER_LINEAR)

        return Image.fromarray(result)

    def apply_random_perspective(self, img: Image.Image,
                                  max_horizontal: float = 35,
                                  max_vertical: float = 25) -> Tuple[Image.Image, dict]:
        """Apply random perspective transform"""
        h_angle = random.uniform(-max_horizontal, max_horizontal)
        v_angle = random.uniform(-max_vertical, max_vertical)
        strength = random.uniform(0.08, 0.20)

        result = self.apply_perspective(img, h_angle, v_angle, strength)

        params = {
            'horizontal_angle': h_angle,
            'vertical_angle': v_angle,
            'strength': strength
        }

        return result, params


class GlassEffects:
    """Realistic glass/lens effects for gauge covers"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def add_specular_reflection(self, img: Image.Image,
                                 intensity: float = 0.3,
                                 position: str = 'auto') -> Image.Image:
        """Add specular highlight reflection on glass surface"""
        w, h = img.size
        cx, cy = w // 2, h // 2

        # Create reflection overlay
        reflection = Image.new('RGBA', img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(reflection)

        # Determine reflection position
        if position == 'auto':
            position = random.choice(['top_left', 'top_right', 'top_center'])

        # Calculate reflection arc parameters
        radius = min(w, h) // 2 - 30

        if position == 'top_left':
            arc_center = (cx - radius//3, cy - radius//3)
            start_angle, end_angle = 200, 280
        elif position == 'top_right':
            arc_center = (cx + radius//3, cy - radius//3)
            start_angle, end_angle = 260, 340
        else:  # top_center
            arc_center = (cx, cy - radius//3)
            start_angle, end_angle = 220, 320

        # Draw multiple arcs with decreasing intensity for gradient effect
        for i in range(15):
            alpha = int(255 * intensity * (1 - i/15))
            r = radius - i * 3

            if r > 20:
                draw.arc(
                    [arc_center[0] - r, arc_center[1] - r,
                     arc_center[0] + r, arc_center[1] + r],
                    start=start_angle, end=end_angle,
                    fill=(255, 255, 255, alpha),
                    width=3
                )

        # Add small bright spot (light source reflection)
        spot_x = arc_center[0] + random.randint(-20, 20)
        spot_y = arc_center[1] + random.randint(-10, 10)
        spot_r = random.randint(5, 12)

        for i in range(spot_r, 0, -1):
            alpha = int(200 * intensity * (i / spot_r))
            draw.ellipse([spot_x - i, spot_y - i, spot_x + i, spot_y + i],
                        fill=(255, 255, 255, alpha))

        # Composite reflection onto image
        if img.mode != 'RGBA':
            img = img.convert('RGBA')
        result = Image.alpha_composite(img, reflection)

        return result.convert('RGB')

    def add_fresnel_effect(self, img: Image.Image, strength: float = 0.15) -> Image.Image:
        """Add Fresnel effect (stronger reflections at edges)"""
        img_array = np.array(img).astype(np.float32)
        h, w = img_array.shape[:2]

        # Create radial gradient (center = 0, edges = 1)
        y, x = np.ogrid[:h, :w]
        cx, cy = w // 2, h // 2
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        max_dist = min(cx, cy)

        # Fresnel factor: increases towards edges
        fresnel = np.clip(dist / max_dist, 0, 1) ** 2
        fresnel = fresnel[:, :, np.newaxis]

        # Brighten edges
        img_array = img_array + fresnel * 255 * strength
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def add_lens_distortion(self, img: Image.Image,
                            k1: float = 0.1,
                            barrel: bool = True) -> Image.Image:
        """Add barrel or pincushion lens distortion"""
        img_array = np.array(img)
        h, w = img_array.shape[:2]

        # Distortion center
        cx, cy = w // 2, h // 2

        # Create coordinate grid
        x = np.arange(w) - cx
        y = np.arange(h) - cy
        xx, yy = np.meshgrid(x, y)

        # Normalized radius
        r = np.sqrt(xx**2 + yy**2)
        max_r = np.sqrt(cx**2 + cy**2)
        r_norm = r / max_r

        # Distortion factor
        if barrel:
            factor = 1 + k1 * r_norm**2
        else:
            factor = 1 - k1 * r_norm**2

        # Apply distortion
        map_x = (xx / factor + cx).astype(np.float32)
        map_y = (yy / factor + cy).astype(np.float32)

        result = cv2.remap(img_array, map_x, map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)

        return Image.fromarray(result)

    def add_chromatic_aberration(self, img: Image.Image,
                                  strength: float = 2) -> Image.Image:
        """Add chromatic aberration (color fringing at edges)"""
        img_array = np.array(img)
        h, w = img_array.shape[:2]

        # Split channels
        if len(img_array.shape) == 3:
            r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
        else:
            return img

        # Create slight offset for red and blue channels
        offset = int(strength)

        # Shift red channel outward, blue channel inward
        r_shifted = np.zeros_like(r)
        b_shifted = np.zeros_like(b)

        # Simple radial shift approximation
        r_shifted[offset:, offset:] = r[:-offset, :-offset] if offset > 0 else r
        b_shifted[:-offset if offset > 0 else h, :-offset if offset > 0 else w] = \
            b[offset:, offset:] if offset > 0 else b

        # Blend at edges to avoid hard boundaries
        result = np.stack([r_shifted, g, b_shifted], axis=2)

        # Only apply near edges
        y, x = np.ogrid[:h, :w]
        cx, cy = w // 2, h // 2
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        edge_mask = (dist > min(cx, cy) * 0.7).astype(np.float32)
        edge_mask = edge_mask[:, :, np.newaxis]

        original = img_array.astype(np.float32)
        result = result.astype(np.float32)
        blended = original * (1 - edge_mask * 0.5) + result * edge_mask * 0.5

        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


class ReflectionEffects:
    """Environmental reflection effects"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def add_environment_reflection(self, img: Image.Image,
                                    opacity: float = 0.1) -> Image.Image:
        """Add subtle environment reflection on glass"""
        w, h = img.size
        cx, cy = w // 2, h // 2
        radius = min(w, h) // 2 - 25

        # Create reflection layer
        reflection = Image.new('RGBA', img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(reflection)

        # Random "window" reflection pattern
        if random.random() > 0.5:
            # Rectangular window reflection
            rect_w = random.randint(radius // 2, radius)
            rect_h = random.randint(radius // 3, radius // 2)
            angle = random.uniform(-20, 20)

            # Draw distorted rectangle
            alpha = int(255 * opacity)
            points = [
                (cx - rect_w//2, cy - rect_h//2 - 30),
                (cx + rect_w//2 + 10, cy - rect_h//2 - 20),
                (cx + rect_w//2, cy + rect_h//2 - 40),
                (cx - rect_w//2 - 10, cy + rect_h//2 - 50),
            ]
            draw.polygon(points, fill=(255, 255, 255, alpha // 2))

        # Add subtle gradient reflection
        for i in range(20):
            r = radius - i * 5
            alpha = int(30 * opacity * (1 - i/20))
            if r > 0:
                draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                            outline=(255, 255, 255, alpha), width=2)

        # Blur the reflection
        reflection = reflection.filter(ImageFilter.GaussianBlur(radius=5))

        # Composite
        if img.mode != 'RGBA':
            img = img.convert('RGBA')
        result = Image.alpha_composite(img, reflection)

        return result.convert('RGB')


def apply_3d_effects(img: Image.Image,
                     enable_perspective: bool = True,
                     enable_glass: bool = True,
                     enable_reflections: bool = True,
                     intensity: str = 'medium') -> Tuple[Image.Image, dict]:
    """Apply full suite of 3D effects"""

    params = {}

    # Intensity presets
    presets = {
        'light': {'perspective_max_h': 15, 'perspective_max_v': 10,
                  'reflection_intensity': 0.15, 'fresnel': 0.08},
        'medium': {'perspective_max_h': 30, 'perspective_max_v': 20,
                   'reflection_intensity': 0.25, 'fresnel': 0.12},
        'heavy': {'perspective_max_h': 40, 'perspective_max_v': 28,
                  'reflection_intensity': 0.35, 'fresnel': 0.18},
    }
    preset = presets.get(intensity, presets['medium'])

    # Apply perspective
    if enable_perspective and random.random() > 0.3:
        perspective = PerspectiveTransform()
        img, p_params = perspective.apply_random_perspective(
            img,
            max_horizontal=preset['perspective_max_h'],
            max_vertical=preset['perspective_max_v']
        )
        params['perspective'] = p_params

    # Apply glass effects
    if enable_glass:
        glass = GlassEffects()

        if random.random() > 0.4:
            img = glass.add_specular_reflection(img, preset['reflection_intensity'])
            params['specular'] = True

        if random.random() > 0.6:
            img = glass.add_fresnel_effect(img, preset['fresnel'])
            params['fresnel'] = True

        if random.random() > 0.7:
            img = glass.add_lens_distortion(img, k1=random.uniform(0.02, 0.08))
            params['lens_distortion'] = True

        if random.random() > 0.8:
            img = glass.add_chromatic_aberration(img, strength=random.uniform(1, 3))
            params['chromatic_aberration'] = True

    # Apply environment reflections
    if enable_reflections and random.random() > 0.6:
        reflections = ReflectionEffects()
        img = reflections.add_environment_reflection(img, opacity=random.uniform(0.05, 0.15))
        params['environment_reflection'] = True

    return img, params
