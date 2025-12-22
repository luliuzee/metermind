"""
Background Generator - Procedural industrial and random backgrounds
Creates realistic backgrounds for gauge compositing
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import random
import math
from typing import Tuple, Optional


class BackgroundGenerator:
    """Generate procedural backgrounds for gauge images"""

    def __init__(self, size: int = 512, seed: Optional[int] = None):
        self.size = size
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def _generate_perlin_noise(self, shape: Tuple[int, int], scale: float = 100,
                                octaves: int = 4) -> np.ndarray:
        """Generate Perlin-like noise using multiple octaves of smooth noise"""
        result = np.zeros(shape, dtype=np.float32)

        for octave in range(octaves):
            freq = 2 ** octave
            amplitude = 1 / freq

            # Generate smooth noise at this frequency
            small_shape = (max(2, shape[0] // int(scale / freq)),
                          max(2, shape[1] // int(scale / freq)))
            noise = np.random.rand(*small_shape).astype(np.float32)

            # Resize to full size with interpolation
            from PIL import Image as PILImage
            noise_img = PILImage.fromarray((noise * 255).astype(np.uint8))
            noise_img = noise_img.resize(shape[::-1], PILImage.BILINEAR)
            noise = np.array(noise_img).astype(np.float32) / 255

            result += noise * amplitude

        # Normalize
        result = (result - result.min()) / (result.max() - result.min() + 1e-6)
        return result

    def generate_metal_panel(self) -> Image.Image:
        """Generate industrial metal panel background"""
        img = Image.new('RGB', (self.size, self.size))
        draw = ImageDraw.Draw(img)

        # Base metal color (gray with slight variation)
        base_r = random.randint(100, 140)
        base_g = random.randint(100, 140)
        base_b = random.randint(105, 145)

        # Fill with base color
        draw.rectangle([0, 0, self.size, self.size], fill=(base_r, base_g, base_b))

        # Add brushed metal texture (horizontal lines)
        img_array = np.array(img).astype(np.float32)
        for y in range(self.size):
            variation = random.uniform(-8, 8)
            img_array[y, :, :] += variation
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)

        # Add some rivets/bolts
        draw = ImageDraw.Draw(img)
        if random.random() > 0.5:
            for _ in range(random.randint(2, 6)):
                x = random.randint(20, self.size - 20)
                y = random.randint(20, self.size - 20)
                r = random.randint(4, 8)
                # Bolt head
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(80, 80, 85))
                draw.ellipse([x-r+2, y-r+2, x+r-2, y+r-2], fill=(90, 90, 95))

        # Add subtle noise
        img_array = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 3, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def generate_concrete_wall(self) -> Image.Image:
        """Generate concrete/cement wall background"""
        # Base concrete color
        base_gray = random.randint(160, 200)

        img_array = np.full((self.size, self.size, 3), base_gray, dtype=np.float32)

        # Add texture using noise
        noise = self._generate_perlin_noise((self.size, self.size), scale=80, octaves=4)
        noise = (noise - 0.5) * 40  # Scale noise

        for c in range(3):
            img_array[:, :, c] += noise

        # Add darker patches (stains)
        if random.random() > 0.4:
            stain_noise = self._generate_perlin_noise((self.size, self.size), scale=150, octaves=2)
            stain_mask = stain_noise > 0.65
            img_array[stain_mask] -= random.randint(15, 30)

        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        return Image.fromarray(img_array)

    def generate_control_panel(self) -> Image.Image:
        """Generate industrial control panel background"""
        img = Image.new('RGB', (self.size, self.size))
        draw = ImageDraw.Draw(img)

        # Panel base color (beige, gray, or green)
        colors = [
            (180, 175, 160),  # Beige
            (140, 145, 140),  # Gray-green
            (160, 160, 155),  # Light gray
            (170, 165, 150),  # Cream
        ]
        base_color = random.choice(colors)
        draw.rectangle([0, 0, self.size, self.size], fill=base_color)

        # Add panel lines/divisions
        if random.random() > 0.5:
            # Horizontal division
            y_div = random.randint(self.size // 4, 3 * self.size // 4)
            draw.line([(0, y_div), (self.size, y_div)],
                     fill=(base_color[0] - 30, base_color[1] - 30, base_color[2] - 30), width=2)

        # Add some indicator lights or buttons
        for _ in range(random.randint(0, 4)):
            x = random.randint(30, self.size - 30)
            y = random.randint(30, self.size - 30)
            r = random.randint(3, 6)
            light_color = random.choice([
                (50, 180, 50),   # Green
                (180, 50, 50),   # Red
                (180, 180, 50),  # Yellow
                (50, 50, 50),    # Off/dark
            ])
            draw.ellipse([x-r, y-r, x+r, y+r], fill=light_color)

        # Add texture
        img_array = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 4, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def generate_outdoor_brick(self) -> Image.Image:
        """Generate brick wall background"""
        img = Image.new('RGB', (self.size, self.size))
        draw = ImageDraw.Draw(img)

        # Mortar color
        mortar = (180, 175, 165)
        draw.rectangle([0, 0, self.size, self.size], fill=mortar)

        # Brick dimensions
        brick_h = random.randint(25, 35)
        brick_w = random.randint(55, 75)
        mortar_gap = 3

        # Draw bricks
        y = 0
        row = 0
        while y < self.size:
            x_offset = (brick_w // 2) if row % 2 else 0
            x = -x_offset
            while x < self.size:
                # Random brick color (red/brown variations)
                r = random.randint(140, 180)
                g = random.randint(60, 90)
                b = random.randint(50, 70)
                brick_color = (r, g, b)

                draw.rectangle([x + mortar_gap, y + mortar_gap,
                               x + brick_w - mortar_gap, y + brick_h - mortar_gap],
                              fill=brick_color)
                x += brick_w
            y += brick_h
            row += 1

        # Add weathering
        img_array = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 8, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)

        # Slight blur for realism
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))

        return img

    def generate_machinery(self) -> Image.Image:
        """Generate industrial machinery/pipes background"""
        img = Image.new('RGB', (self.size, self.size))
        draw = ImageDraw.Draw(img)

        # Dark industrial base
        base = random.choice([
            (60, 65, 70),   # Dark gray
            (50, 55, 60),   # Blue-gray
            (55, 50, 45),   # Brown-gray
        ])
        draw.rectangle([0, 0, self.size, self.size], fill=base)

        # Add pipes
        num_pipes = random.randint(1, 4)
        for _ in range(num_pipes):
            is_horizontal = random.random() > 0.5
            pipe_color = random.choice([
                (100, 100, 105),  # Gray pipe
                (80, 90, 80),     # Green pipe
                (90, 70, 50),     # Rusty pipe
                (180, 160, 50),   # Yellow pipe
            ])
            pipe_width = random.randint(20, 50)

            if is_horizontal:
                y = random.randint(0, self.size)
                draw.rectangle([0, y - pipe_width//2, self.size, y + pipe_width//2],
                              fill=pipe_color)
                # Highlight
                draw.line([(0, y - pipe_width//3), (self.size, y - pipe_width//3)],
                         fill=(min(255, pipe_color[0]+40), min(255, pipe_color[1]+40),
                               min(255, pipe_color[2]+40)), width=2)
            else:
                x = random.randint(0, self.size)
                draw.rectangle([x - pipe_width//2, 0, x + pipe_width//2, self.size],
                              fill=pipe_color)
                draw.line([(x - pipe_width//3, 0), (x - pipe_width//3, self.size)],
                         fill=(min(255, pipe_color[0]+40), min(255, pipe_color[1]+40),
                               min(255, pipe_color[2]+40)), width=2)

        # Add noise/grime
        img_array = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 6, img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def generate_gradient(self) -> Image.Image:
        """Generate smooth gradient background (simulates studio lighting)"""
        img_array = np.zeros((self.size, self.size, 3), dtype=np.float32)

        # Random gradient direction and colors
        color1 = np.array([random.randint(180, 240)] * 3, dtype=np.float32)
        color2 = np.array([random.randint(100, 160)] * 3, dtype=np.float32)

        # Add slight color tint
        tint = random.choice(['neutral', 'warm', 'cool'])
        if tint == 'warm':
            color1[0] += 10
            color2[0] += 10
        elif tint == 'cool':
            color1[2] += 10
            color2[2] += 10

        # Gradient direction
        direction = random.choice(['vertical', 'horizontal', 'radial', 'diagonal'])

        if direction == 'vertical':
            for y in range(self.size):
                t = y / self.size
                img_array[y, :] = color1 * (1 - t) + color2 * t
        elif direction == 'horizontal':
            for x in range(self.size):
                t = x / self.size
                img_array[:, x] = color1 * (1 - t) + color2 * t
        elif direction == 'radial':
            cy, cx = self.size // 2, self.size // 2
            for y in range(self.size):
                for x in range(self.size):
                    dist = math.sqrt((x - cx)**2 + (y - cy)**2)
                    t = min(dist / (self.size // 2), 1.0)
                    img_array[y, x] = color1 * (1 - t) + color2 * t
        else:  # diagonal
            for y in range(self.size):
                for x in range(self.size):
                    t = (x + y) / (2 * self.size)
                    img_array[y, x] = color1 * (1 - t) + color2 * t

        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        return Image.fromarray(img_array)

    def generate_random(self) -> Image.Image:
        """Generate random colored/noisy background (domain randomization)"""
        # Random base color
        r = random.randint(80, 220)
        g = random.randint(80, 220)
        b = random.randint(80, 220)

        img_array = np.full((self.size, self.size, 3), [r, g, b], dtype=np.float32)

        # Add noise
        noise = np.random.normal(0, random.randint(5, 20), img_array.shape)
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def generate(self, bg_type: Optional[str] = None) -> Tuple[Image.Image, str]:
        """Generate a background of specified or random type"""
        generators = {
            'metal_panel': self.generate_metal_panel,
            'concrete': self.generate_concrete_wall,
            'control_panel': self.generate_control_panel,
            'brick': self.generate_outdoor_brick,
            'machinery': self.generate_machinery,
            'gradient': self.generate_gradient,
            'random': self.generate_random,
        }

        if bg_type is None:
            # Weighted random selection
            weights = {
                'metal_panel': 0.20,
                'concrete': 0.15,
                'control_panel': 0.20,
                'brick': 0.10,
                'machinery': 0.15,
                'gradient': 0.10,
                'random': 0.10,
            }
            bg_type = random.choices(list(weights.keys()), list(weights.values()))[0]

        return generators[bg_type](), bg_type


def composite_gauge_on_background(gauge_img: Image.Image, background: Image.Image,
                                   position: Optional[Tuple[int, int]] = None,
                                   scale: float = 1.0) -> Image.Image:
    """Composite a gauge image onto a background"""
    bg = background.copy()

    # Scale gauge if needed
    if scale != 1.0:
        new_size = (int(gauge_img.width * scale), int(gauge_img.height * scale))
        gauge_img = gauge_img.resize(new_size, Image.LANCZOS)

    # Default position: center
    if position is None:
        x = (bg.width - gauge_img.width) // 2
        y = (bg.height - gauge_img.height) // 2
    else:
        x, y = position

    # Create circular mask for gauge
    mask = Image.new('L', gauge_img.size, 0)
    mask_draw = ImageDraw.Draw(mask)
    cx, cy = gauge_img.width // 2, gauge_img.height // 2
    radius = min(cx, cy) - 5
    mask_draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=255)

    # Feather the mask edges
    mask = mask.filter(ImageFilter.GaussianBlur(radius=2))

    # Paste gauge onto background
    bg.paste(gauge_img, (x, y), mask)

    return bg
