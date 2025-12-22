"""
Gauge Renderer - Generates realistic synthetic gauge images
Supports: Standard Pressure, Glycerin-Filled, Bimetal Thermometer
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import cv2
import math
from dataclasses import dataclass
from typing import Tuple, Optional
from abc import ABC, abstractmethod


@dataclass
class GaugeConfig:
    """Configuration for gauge generation"""
    size: int = 512
    dial_radius: int = 200
    bezel_width: int = 20
    scale_min: float = 0
    scale_max: float = 100
    sweep_degrees: float = 270
    start_angle: float = 135  # Start from bottom-left
    unit: str = "PSI"
    major_ticks: int = 10
    minor_ticks: int = 5


class GaugeRenderer(ABC):
    """Base class for gauge rendering"""

    def __init__(self, config: GaugeConfig):
        self.config = config
        self.center = (config.size // 2, config.size // 2)

    def value_to_angle(self, value: float) -> float:
        """Convert gauge value to needle angle in degrees"""
        ratio = (value - self.config.scale_min) / (self.config.scale_max - self.config.scale_min)
        angle = self.config.start_angle + ratio * self.config.sweep_degrees
        return angle

    def angle_to_radians(self, degrees: float) -> float:
        """Convert degrees to radians"""
        return math.radians(degrees)

    def create_base_image(self) -> Image.Image:
        """Create base RGBA image"""
        return Image.new('RGBA', (self.config.size, self.config.size), (0, 0, 0, 0))

    def draw_shadow(self, img: Image.Image, offset: int = 8) -> Image.Image:
        """Add drop shadow behind gauge"""
        shadow = Image.new('RGBA', img.size, (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow)

        # Draw shadow ellipse
        shadow_draw.ellipse(
            [self.center[0] - self.config.dial_radius - self.config.bezel_width + offset,
             self.center[1] - self.config.dial_radius - self.config.bezel_width + offset,
             self.center[0] + self.config.dial_radius + self.config.bezel_width + offset,
             self.center[1] + self.config.dial_radius + self.config.bezel_width + offset],
            fill=(0, 0, 0, 80)
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=10))

        # Composite shadow under image
        result = Image.new('RGBA', img.size, (240, 240, 235, 255))  # Light gray background
        result = Image.alpha_composite(result, shadow)
        result = Image.alpha_composite(result, img)
        return result

    def draw_bezel(self, draw: ImageDraw.Draw, color: str = "black") -> None:
        """Draw outer bezel/case"""
        outer_r = self.config.dial_radius + self.config.bezel_width
        inner_r = self.config.dial_radius

        # Outer black ring
        draw.ellipse(
            [self.center[0] - outer_r, self.center[1] - outer_r,
             self.center[0] + outer_r, self.center[1] + outer_r],
            fill=(30, 30, 30, 255)
        )

        # Inner chrome/silver ring for 3D effect
        chrome_r = outer_r - 3
        draw.ellipse(
            [self.center[0] - chrome_r, self.center[1] - chrome_r,
             self.center[0] + chrome_r, self.center[1] + chrome_r],
            fill=(60, 60, 65, 255)
        )

        # Highlight arc for 3D effect
        highlight_r = outer_r - 5
        draw.ellipse(
            [self.center[0] - highlight_r, self.center[1] - highlight_r,
             self.center[0] + highlight_r, self.center[1] + highlight_r],
            fill=(45, 45, 50, 255)
        )

    def draw_dial_face(self, draw: ImageDraw.Draw, color: Tuple[int, ...] = (255, 255, 255, 255)) -> None:
        """Draw the white dial face"""
        r = self.config.dial_radius - 5
        draw.ellipse(
            [self.center[0] - r, self.center[1] - r,
             self.center[0] + r, self.center[1] + r],
            fill=color
        )

    def draw_tick_marks(self, draw: ImageDraw.Draw) -> None:
        """Draw major and minor tick marks"""
        total_ticks = self.config.major_ticks * self.config.minor_ticks

        for i in range(total_ticks + 1):
            ratio = i / total_ticks
            angle = self.config.start_angle + ratio * self.config.sweep_degrees
            angle_rad = self.angle_to_radians(angle)

            is_major = (i % self.config.minor_ticks == 0)

            if is_major:
                inner_r = self.config.dial_radius - 35
                outer_r = self.config.dial_radius - 10
                width = 3
                color = (0, 0, 0, 255)
            else:
                inner_r = self.config.dial_radius - 25
                outer_r = self.config.dial_radius - 10
                width = 1
                color = (60, 60, 60, 255)

            x1 = self.center[0] + inner_r * math.cos(angle_rad)
            y1 = self.center[1] + inner_r * math.sin(angle_rad)
            x2 = self.center[0] + outer_r * math.cos(angle_rad)
            y2 = self.center[1] + outer_r * math.sin(angle_rad)

            draw.line([(x1, y1), (x2, y2)], fill=color, width=width)

    def draw_numbers(self, draw: ImageDraw.Draw) -> None:
        """Draw scale numbers"""
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        except:
            font = ImageFont.load_default()

        for i in range(self.config.major_ticks + 1):
            ratio = i / self.config.major_ticks
            value = self.config.scale_min + ratio * (self.config.scale_max - self.config.scale_min)
            angle = self.config.start_angle + ratio * self.config.sweep_degrees
            angle_rad = self.angle_to_radians(angle)

            text_r = self.config.dial_radius - 55
            x = self.center[0] + text_r * math.cos(angle_rad)
            y = self.center[1] + text_r * math.sin(angle_rad)

            text = str(int(value))
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

            draw.text((x - text_w/2, y - text_h/2), text, fill=(0, 0, 0, 255), font=font)

    def draw_needle(self, draw: ImageDraw.Draw, value: float) -> None:
        """Draw the gauge needle"""
        angle = self.value_to_angle(value)
        angle_rad = self.angle_to_radians(angle)

        needle_length = self.config.dial_radius - 40
        tail_length = 25
        needle_width = 8

        # Needle tip
        tip_x = self.center[0] + needle_length * math.cos(angle_rad)
        tip_y = self.center[1] + needle_length * math.sin(angle_rad)

        # Needle tail
        tail_x = self.center[0] - tail_length * math.cos(angle_rad)
        tail_y = self.center[1] - tail_length * math.sin(angle_rad)

        # Perpendicular offset for needle width
        perp_angle = angle_rad + math.pi / 2
        dx = needle_width * math.cos(perp_angle)
        dy = needle_width * math.sin(perp_angle)

        # Draw needle polygon (red/orange pointer)
        needle_points = [
            (tip_x, tip_y),
            (self.center[0] + dx, self.center[1] + dy),
            (tail_x, tail_y),
            (self.center[0] - dx, self.center[1] - dy),
        ]
        draw.polygon(needle_points, fill=(200, 50, 30, 255))

        # Draw needle outline
        draw.line([(tip_x, tip_y), (self.center[0] + dx, self.center[1] + dy)],
                  fill=(100, 20, 10, 255), width=1)
        draw.line([(tip_x, tip_y), (self.center[0] - dx, self.center[1] - dy)],
                  fill=(100, 20, 10, 255), width=1)

        # Center cap
        cap_r = 15
        draw.ellipse(
            [self.center[0] - cap_r, self.center[1] - cap_r,
             self.center[0] + cap_r, self.center[1] + cap_r],
            fill=(40, 40, 40, 255)
        )
        # Highlight on cap
        draw.ellipse(
            [self.center[0] - cap_r + 3, self.center[1] - cap_r + 3,
             self.center[0] + cap_r - 6, self.center[1] + cap_r - 6],
            fill=(80, 80, 80, 255)
        )

    def draw_unit_label(self, draw: ImageDraw.Draw) -> None:
        """Draw unit label (PSI, °F, etc.)"""
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        except:
            font = ImageFont.load_default()

        text = self.config.unit
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]

        x = self.center[0] - text_w / 2
        y = self.center[1] + 60

        draw.text((x, y), text, fill=(0, 0, 0, 255), font=font)

    def draw_glass_reflection(self, img: Image.Image) -> Image.Image:
        """Add glass reflection overlay"""
        reflection = Image.new('RGBA', img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(reflection)

        # Create arc reflection in upper-left
        r = self.config.dial_radius - 20
        offset = 40

        # Gradient arc for reflection
        for i in range(30):
            alpha = int(40 - i * 1.2)
            if alpha < 0:
                alpha = 0
            draw.arc(
                [self.center[0] - r + offset + i, self.center[1] - r + offset + i,
                 self.center[0] + r - offset - i, self.center[1] + r - offset - i],
                start=200, end=280,
                fill=(255, 255, 255, alpha),
                width=2
            )

        return Image.alpha_composite(img, reflection)

    @abstractmethod
    def render(self, value: float) -> Image.Image:
        """Render the complete gauge - to be implemented by subclasses"""
        pass


class StandardPressureGauge(GaugeRenderer):
    """Standard pressure gauge with black case and white dial"""

    def __init__(self):
        config = GaugeConfig(
            size=512,
            dial_radius=200,
            bezel_width=20,
            scale_min=0,
            scale_max=100,
            sweep_degrees=270,
            start_angle=135,
            unit="PSI",
            major_ticks=10,
            minor_ticks=5
        )
        super().__init__(config)

    def render(self, value: float) -> Image.Image:
        img = self.create_base_image()
        draw = ImageDraw.Draw(img)

        self.draw_bezel(draw)
        self.draw_dial_face(draw)
        self.draw_tick_marks(draw)
        self.draw_numbers(draw)
        self.draw_unit_label(draw)
        self.draw_needle(draw, value)

        img = self.draw_glass_reflection(img)
        img = self.draw_shadow(img)

        return img.convert('RGB')


class GlycerinFilledGauge(GaugeRenderer):
    """Glycerin-filled pressure gauge with liquid distortion effect"""

    def __init__(self):
        config = GaugeConfig(
            size=512,
            dial_radius=200,
            bezel_width=20,
            scale_min=0,
            scale_max=100,
            sweep_degrees=270,
            start_angle=135,
            unit="PSI",
            major_ticks=10,
            minor_ticks=5
        )
        super().__init__(config)

    def apply_liquid_distortion(self, img: Image.Image) -> Image.Image:
        """Apply barrel distortion to simulate glycerin liquid effect"""
        img_array = np.array(img)
        h, w = img_array.shape[:2]

        # Create distortion maps
        cx, cy = w // 2, h // 2

        # Build coordinate grid
        x = np.arange(w) - cx
        y = np.arange(h) - cy
        xx, yy = np.meshgrid(x, y)

        # Calculate distance from center
        r = np.sqrt(xx**2 + yy**2)
        max_r = self.config.dial_radius

        # Barrel distortion (slight magnification in center)
        k = 0.00001  # Distortion strength
        r_distorted = r * (1 + k * r**2)

        # Only apply within dial area
        mask = r < max_r
        scale = np.ones_like(r)
        scale[mask] = r_distorted[mask] / (r[mask] + 1e-6)
        scale = np.clip(scale, 0.95, 1.05)

        map_x = (xx * scale + cx).astype(np.float32)
        map_y = (yy * scale + cy).astype(np.float32)

        # Apply remapping
        distorted = cv2.remap(img_array, map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)

        return Image.fromarray(distorted)

    def add_liquid_tint(self, img: Image.Image) -> Image.Image:
        """Add slight yellow/amber tint for aged glycerin"""
        # Convert to RGB first to avoid channel mismatch
        img_rgb = img.convert('RGB')
        img_array = np.array(img_rgb).astype(np.float32)

        # Create circular mask for dial area
        h, w = img_array.shape[:2]
        y, x = np.ogrid[:h, :w]
        cx, cy = w // 2, h // 2
        mask = ((x - cx)**2 + (y - cy)**2) < (self.config.dial_radius - 10)**2

        # Apply yellow tint within dial (RGB only)
        tint = np.array([1.02, 1.01, 0.92])  # Slight yellow
        img_array[mask] = img_array[mask] * tint
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def draw_liquid_level(self, img: Image.Image) -> Image.Image:
        """Draw subtle liquid level line"""
        draw = ImageDraw.Draw(img)

        # Horizontal line near top suggesting liquid level
        r = self.config.dial_radius - 15
        y_level = self.center[1] - r + 20
        x_left = self.center[0] - int(math.sqrt(r**2 - (r-20)**2))
        x_right = self.center[0] + int(math.sqrt(r**2 - (r-20)**2))

        # Subtle blue-ish line
        draw.line([(x_left + 20, y_level), (x_right - 20, y_level)],
                  fill=(200, 210, 220, 60), width=2)

        return img

    def render(self, value: float) -> Image.Image:
        img = self.create_base_image()
        draw = ImageDraw.Draw(img)

        self.draw_bezel(draw)
        # Slightly cream-colored dial for glycerin look
        self.draw_dial_face(draw, color=(252, 250, 245, 255))
        self.draw_tick_marks(draw)
        self.draw_numbers(draw)
        self.draw_unit_label(draw)
        self.draw_needle(draw, value)

        img = self.draw_glass_reflection(img)
        img = self.draw_shadow(img)

        # Apply glycerin effects
        img = self.add_liquid_tint(img)
        img = self.apply_liquid_distortion(img)
        img = self.draw_liquid_level(img)

        return img.convert('RGB')


class BimetalThermometer(GaugeRenderer):
    """Bimetal thermometer with Fahrenheit scale"""

    def __init__(self):
        config = GaugeConfig(
            size=512,
            dial_radius=200,
            bezel_width=18,
            scale_min=0,
            scale_max=250,
            sweep_degrees=270,
            start_angle=135,
            unit="°F",
            major_ticks=10,
            minor_ticks=5
        )
        super().__init__(config)

    def draw_bezel(self, draw: ImageDraw.Draw, color: str = "steel") -> None:
        """Draw stainless steel bezel"""
        outer_r = self.config.dial_radius + self.config.bezel_width

        # Stainless steel color gradient simulation
        draw.ellipse(
            [self.center[0] - outer_r, self.center[1] - outer_r,
             self.center[0] + outer_r, self.center[1] + outer_r],
            fill=(180, 180, 185, 255)
        )

        # Inner ring
        inner_r = outer_r - 4
        draw.ellipse(
            [self.center[0] - inner_r, self.center[1] - inner_r,
             self.center[0] + inner_r, self.center[1] + inner_r],
            fill=(160, 160, 165, 255)
        )

        # Highlight
        highlight_r = outer_r - 6
        draw.ellipse(
            [self.center[0] - highlight_r, self.center[1] - highlight_r,
             self.center[0] + highlight_r, self.center[1] + highlight_r],
            fill=(150, 150, 155, 255)
        )

    def draw_temperature_zones(self, draw: ImageDraw.Draw) -> None:
        """Draw color zones for temperature ranges"""
        r = self.config.dial_radius - 8

        # Green zone (safe: 100-200°F)
        start_ratio = (100 - self.config.scale_min) / (self.config.scale_max - self.config.scale_min)
        end_ratio = (200 - self.config.scale_min) / (self.config.scale_max - self.config.scale_min)
        start_angle = self.config.start_angle + start_ratio * self.config.sweep_degrees
        end_angle = self.config.start_angle + end_ratio * self.config.sweep_degrees

        draw.arc(
            [self.center[0] - r, self.center[1] - r,
             self.center[0] + r, self.center[1] + r],
            start=start_angle, end=end_angle,
            fill=(100, 180, 100, 200), width=8
        )

        # Red zone (danger: 200-250°F)
        start_ratio = (200 - self.config.scale_min) / (self.config.scale_max - self.config.scale_min)
        end_ratio = 1.0
        start_angle = self.config.start_angle + start_ratio * self.config.sweep_degrees
        end_angle = self.config.start_angle + end_ratio * self.config.sweep_degrees

        draw.arc(
            [self.center[0] - r, self.center[1] - r,
             self.center[0] + r, self.center[1] + r],
            start=start_angle, end=end_angle,
            fill=(200, 80, 80, 200), width=8
        )

    def render(self, value: float) -> Image.Image:
        img = self.create_base_image()
        draw = ImageDraw.Draw(img)

        self.draw_bezel(draw)
        self.draw_dial_face(draw, color=(250, 250, 248, 255))
        self.draw_temperature_zones(draw)
        self.draw_tick_marks(draw)
        self.draw_numbers(draw)
        self.draw_unit_label(draw)
        self.draw_needle(draw, value)

        img = self.draw_glass_reflection(img)
        img = self.draw_shadow(img)

        return img.convert('RGB')


# Factory function
def create_gauge(gauge_type: str) -> GaugeRenderer:
    """Create gauge renderer by type"""
    renderers = {
        "standard_pressure": StandardPressureGauge,
        "glycerin_filled": GlycerinFilledGauge,
        "bimetal_thermo": BimetalThermometer,
    }

    if gauge_type not in renderers:
        raise ValueError(f"Unknown gauge type: {gauge_type}")

    return renderers[gauge_type]()
