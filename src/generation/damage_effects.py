"""
Damage Effects - Scratches, dust, dirt, cracks, and wear
Adds realistic surface imperfections to gauge images
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import random
import math
from typing import Tuple, Optional, List


class ScratchGenerator:
    """Generate procedural scratch patterns"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def generate_scratch_line(self, img_size: Tuple[int, int],
                               num_scratches: int = 5) -> Image.Image:
        """Generate random linear scratches"""
        w, h = img_size
        scratch_layer = Image.new('RGBA', img_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(scratch_layer)

        for _ in range(num_scratches):
            # Random scratch parameters
            x1 = random.randint(0, w)
            y1 = random.randint(0, h)

            # Scratch length and direction
            length = random.randint(30, 150)
            angle = random.uniform(0, 2 * math.pi)

            x2 = x1 + int(length * math.cos(angle))
            y2 = y1 + int(length * math.sin(angle))

            # Scratch appearance
            width = random.randint(1, 2)
            alpha = random.randint(40, 120)

            # Light scratches (appear as lighter lines)
            color = (255, 255, 255, alpha)

            # Draw with slight curve/waviness
            points = []
            steps = 10
            for i in range(steps + 1):
                t = i / steps
                px = x1 + (x2 - x1) * t + random.uniform(-2, 2)
                py = y1 + (y2 - y1) * t + random.uniform(-2, 2)
                points.append((px, py))

            if len(points) >= 2:
                draw.line(points, fill=color, width=width)

        return scratch_layer

    def generate_circular_scratches(self, img_size: Tuple[int, int],
                                     center: Tuple[int, int],
                                     radius: int) -> Image.Image:
        """Generate circular scratch pattern (from cleaning/wiping)"""
        w, h = img_size
        scratch_layer = Image.new('RGBA', img_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(scratch_layer)

        num_scratches = random.randint(3, 8)

        for _ in range(num_scratches):
            # Arc parameters
            r = radius + random.randint(-30, 30)
            start_angle = random.uniform(0, 360)
            arc_length = random.uniform(20, 90)

            alpha = random.randint(30, 80)
            color = (255, 255, 255, alpha)

            draw.arc([center[0] - r, center[1] - r, center[0] + r, center[1] + r],
                    start=start_angle, end=start_angle + arc_length,
                    fill=color, width=1)

        return scratch_layer


class DustDirtGenerator:
    """Generate dust and dirt particle effects"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def generate_dust_particles(self, img_size: Tuple[int, int],
                                 density: float = 0.3) -> Image.Image:
        """Generate random dust particles"""
        w, h = img_size
        dust_layer = Image.new('RGBA', img_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(dust_layer)

        num_particles = int(100 * density)

        for _ in range(num_particles):
            x = random.randint(0, w)
            y = random.randint(0, h)
            size = random.randint(1, 3)

            # Dust color (light gray with slight variation)
            gray = random.randint(180, 240)
            alpha = random.randint(30, 100)

            draw.ellipse([x - size, y - size, x + size, y + size],
                        fill=(gray, gray, gray, alpha))

        # Blur slightly for realism
        dust_layer = dust_layer.filter(ImageFilter.GaussianBlur(radius=0.5))

        return dust_layer

    def generate_dirt_smudges(self, img_size: Tuple[int, int],
                               num_smudges: int = 3) -> Image.Image:
        """Generate larger dirt/grime smudges"""
        w, h = img_size
        dirt_layer = Image.new('RGBA', img_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(dirt_layer)

        for _ in range(num_smudges):
            # Smudge center
            cx = random.randint(w // 4, 3 * w // 4)
            cy = random.randint(h // 4, 3 * h // 4)

            # Irregular shape using multiple overlapping ellipses
            num_blobs = random.randint(3, 7)
            for _ in range(num_blobs):
                x = cx + random.randint(-30, 30)
                y = cy + random.randint(-30, 30)
                rx = random.randint(10, 40)
                ry = random.randint(10, 40)

                # Dirt color (brownish-gray)
                r = random.randint(80, 120)
                g = random.randint(70, 100)
                b = random.randint(60, 90)
                alpha = random.randint(20, 60)

                draw.ellipse([x - rx, y - ry, x + rx, y + ry],
                            fill=(r, g, b, alpha))

        # Heavy blur for soft smudge effect
        dirt_layer = dirt_layer.filter(ImageFilter.GaussianBlur(radius=5))

        return dirt_layer

    def generate_fingerprints(self, img_size: Tuple[int, int],
                               num_prints: int = 2) -> Image.Image:
        """Generate fingerprint smudge patterns"""
        w, h = img_size
        fp_layer = Image.new('RGBA', img_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(fp_layer)

        for _ in range(num_prints):
            # Fingerprint center
            cx = random.randint(w // 4, 3 * w // 4)
            cy = random.randint(h // 4, 3 * h // 4)

            # Fingerprint is oval with concentric ridges
            angle = random.uniform(0, math.pi)
            scale_x = random.uniform(0.8, 1.2)
            scale_y = random.uniform(1.2, 1.6)

            # Draw ridge pattern
            for i in range(15):
                r = 5 + i * 3
                alpha = max(5, 40 - i * 2)

                # Slightly irregular ellipse
                rx = int(r * scale_x)
                ry = int(r * scale_y)

                draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                            outline=(200, 190, 180, alpha), width=1)

        # Blur for smudged effect
        fp_layer = fp_layer.filter(ImageFilter.GaussianBlur(radius=2))

        return fp_layer


class CrackGenerator:
    """Generate crack patterns on glass"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def generate_radial_crack(self, img_size: Tuple[int, int],
                               impact_point: Optional[Tuple[int, int]] = None) -> Image.Image:
        """Generate radial crack pattern from impact point"""
        w, h = img_size
        crack_layer = Image.new('RGBA', img_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(crack_layer)

        if impact_point is None:
            # Random impact point (usually near edge)
            edge = random.choice(['top', 'bottom', 'left', 'right'])
            if edge == 'top':
                impact_point = (random.randint(w//4, 3*w//4), random.randint(0, h//4))
            elif edge == 'bottom':
                impact_point = (random.randint(w//4, 3*w//4), random.randint(3*h//4, h))
            elif edge == 'left':
                impact_point = (random.randint(0, w//4), random.randint(h//4, 3*h//4))
            else:
                impact_point = (random.randint(3*w//4, w), random.randint(h//4, 3*h//4))

        cx, cy = impact_point

        # Generate radial cracks
        num_cracks = random.randint(4, 8)
        for i in range(num_cracks):
            angle = (2 * math.pi * i / num_cracks) + random.uniform(-0.2, 0.2)

            # Crack path with branching
            points = [(cx, cy)]
            length = random.randint(50, 150)
            steps = 10

            x, y = cx, cy
            for j in range(steps):
                step_len = length / steps
                # Add randomness to direction
                angle += random.uniform(-0.3, 0.3)
                x += step_len * math.cos(angle)
                y += step_len * math.sin(angle)
                points.append((x, y))

                # Chance of branching
                if random.random() > 0.7 and j > 2:
                    branch_angle = angle + random.choice([-0.5, 0.5])
                    branch_len = random.randint(20, 50)
                    bx, by = x, y
                    for _ in range(5):
                        bx += (branch_len/5) * math.cos(branch_angle)
                        by += (branch_len/5) * math.sin(branch_angle)
                        draw.line([(x, y), (bx, by)],
                                 fill=(255, 255, 255, 60), width=1)

            # Draw main crack
            alpha = random.randint(80, 150)
            if len(points) >= 2:
                draw.line(points, fill=(255, 255, 255, alpha), width=1)

        return crack_layer


class WearEffects:
    """General wear and aging effects"""

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def apply_fading(self, img: Image.Image, amount: float = 0.2) -> Image.Image:
        """Apply fading/sun damage effect"""
        # Reduce saturation
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(1 - amount * 0.5)

        # Slight yellowing
        img_array = np.array(img).astype(np.float32)
        img_array[:, :, 0] *= (1 + amount * 0.05)  # Red
        img_array[:, :, 1] *= (1 + amount * 0.03)  # Green
        img_array[:, :, 2] *= (1 - amount * 0.08)  # Blue (reduce)

        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        return Image.fromarray(img_array)

    def apply_bezel_rust(self, img: Image.Image, radius: int,
                          amount: float = 0.3) -> Image.Image:
        """Add rust spots on metal bezel"""
        w, h = img.size
        cx, cy = w // 2, h // 2

        rust_layer = Image.new('RGBA', img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(rust_layer)

        # Rust appears on bezel (outer ring)
        num_spots = int(10 * amount)

        for _ in range(num_spots):
            # Position on bezel
            angle = random.uniform(0, 2 * math.pi)
            r = radius + random.randint(-15, 15)
            x = cx + int(r * math.cos(angle))
            y = cy + int(r * math.sin(angle))

            # Rust spot size
            spot_r = random.randint(3, 12)

            # Rust color
            rust_r = random.randint(120, 180)
            rust_g = random.randint(50, 90)
            rust_b = random.randint(30, 60)
            alpha = random.randint(60, 150)

            draw.ellipse([x - spot_r, y - spot_r, x + spot_r, y + spot_r],
                        fill=(rust_r, rust_g, rust_b, alpha))

        # Blur rust spots
        rust_layer = rust_layer.filter(ImageFilter.GaussianBlur(radius=2))

        # Composite
        if img.mode != 'RGBA':
            img = img.convert('RGBA')
        result = Image.alpha_composite(img, rust_layer)

        return result.convert('RGB')


def apply_damage_effects(img: Image.Image,
                         damage_level: str = 'light',
                         gauge_radius: int = 200) -> Tuple[Image.Image, dict]:
    """Apply comprehensive damage effects based on damage level"""

    params = {'damage_level': damage_level, 'effects_applied': []}
    w, h = img.size
    center = (w // 2, h // 2)

    if damage_level == 'none':
        return img, params

    # Convert to RGBA for compositing
    if img.mode != 'RGBA':
        img = img.convert('RGBA')

    # Damage presets
    presets = {
        'light': {
            'scratch_prob': 0.3, 'dust_prob': 0.4, 'dirt_prob': 0.1,
            'crack_prob': 0.0, 'rust_prob': 0.1, 'fade_prob': 0.2
        },
        'medium': {
            'scratch_prob': 0.5, 'dust_prob': 0.6, 'dirt_prob': 0.3,
            'crack_prob': 0.05, 'rust_prob': 0.2, 'fade_prob': 0.3
        },
        'heavy': {
            'scratch_prob': 0.7, 'dust_prob': 0.8, 'dirt_prob': 0.5,
            'crack_prob': 0.15, 'rust_prob': 0.4, 'fade_prob': 0.5
        },
    }
    preset = presets.get(damage_level, presets['light'])

    # Apply scratches
    if random.random() < preset['scratch_prob']:
        scratch_gen = ScratchGenerator()
        num_scratches = random.randint(2, 8)
        scratch_layer = scratch_gen.generate_scratch_line((w, h), num_scratches)
        img = Image.alpha_composite(img, scratch_layer)
        params['effects_applied'].append('scratches')

        # Sometimes add circular scratches too
        if random.random() > 0.6:
            circ_scratches = scratch_gen.generate_circular_scratches((w, h), center, gauge_radius - 30)
            img = Image.alpha_composite(img, circ_scratches)

    # Apply dust
    if random.random() < preset['dust_prob']:
        dust_gen = DustDirtGenerator()
        density = random.uniform(0.1, 0.4)
        dust_layer = dust_gen.generate_dust_particles((w, h), density)
        img = Image.alpha_composite(img, dust_layer)
        params['effects_applied'].append('dust')

    # Apply dirt smudges
    if random.random() < preset['dirt_prob']:
        dust_gen = DustDirtGenerator()
        num_smudges = random.randint(1, 3)
        dirt_layer = dust_gen.generate_dirt_smudges((w, h), num_smudges)
        img = Image.alpha_composite(img, dirt_layer)
        params['effects_applied'].append('dirt')

    # Apply fingerprints (rare)
    if random.random() < preset['dirt_prob'] * 0.5:
        dust_gen = DustDirtGenerator()
        fp_layer = dust_gen.generate_fingerprints((w, h), 1)
        img = Image.alpha_composite(img, fp_layer)
        params['effects_applied'].append('fingerprints')

    # Apply cracks (rare, heavy damage only)
    if random.random() < preset['crack_prob']:
        crack_gen = CrackGenerator()
        crack_layer = crack_gen.generate_radial_crack((w, h))
        img = Image.alpha_composite(img, crack_layer)
        params['effects_applied'].append('cracks')

    # Convert back to RGB for remaining effects
    img = img.convert('RGB')

    # Apply fading
    if random.random() < preset['fade_prob']:
        wear = WearEffects()
        fade_amount = random.uniform(0.1, 0.3)
        img = wear.apply_fading(img, fade_amount)
        params['effects_applied'].append('fading')

    # Apply rust on bezel
    if random.random() < preset['rust_prob']:
        wear = WearEffects()
        rust_amount = random.uniform(0.2, 0.5)
        img = wear.apply_bezel_rust(img, gauge_radius, rust_amount)
        params['effects_applied'].append('rust')

    return img, params
