#!/usr/bin/env python
"""
Synthetic Gauge Data Generator V2 - Enhanced Realism
Generates realistic gauge images with:
- 3D perspective effects
- Industrial/outdoor backgrounds
- Damage and wear effects
- Realistic lighting
- Integer readings in annotations
"""

import json
import random
import sys
from pathlib import Path
from tqdm import tqdm
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from gauge_renderer import create_gauge, GaugeRenderer
from augmentations import GaugeAugmentor
from backgrounds import BackgroundGenerator, composite_gauge_on_background
from effects_3d import apply_3d_effects
from damage_effects import apply_damage_effects
from lighting_effects import apply_lighting_effects


@dataclass
class GaugeAnnotation:
    """Annotation for a single gauge image"""
    filename: str
    gauge_type: str
    reading: int  # Changed to int
    unit: str
    needle_angle: float
    scale_min: int
    scale_max: int
    sweep_degrees: int
    # Enhanced metadata
    background_type: str
    lighting_type: str
    damage_level: str
    has_perspective: bool
    effects_applied: List[str]


class EnhancedGaugeGenerator:
    """Enhanced generator with realistic effects"""

    GAUGE_CONFIGS = {
        "standard_pressure": {
            "scale_min": 0,
            "scale_max": 100,
            "unit": "PSI",
            "sweep_degrees": 270,
        },
        "glycerin_filled": {
            "scale_min": 0,
            "scale_max": 100,
            "unit": "PSI",
            "sweep_degrees": 270,
        },
        "bimetal_thermo": {
            "scale_min": 0,
            "scale_max": 250,
            "unit": "°F",
            "sweep_degrees": 270,
        },
    }

    def __init__(self, output_dir: Path, seed: int = 42):
        self.output_dir = output_dir
        self.images_dir = output_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)

        random.seed(seed)
        self.augmentor = GaugeAugmentor(seed=seed)
        self.bg_generator = BackgroundGenerator(size=512, seed=seed)

    def generate_reading_value(self, gauge_type: str) -> int:
        """Generate random integer reading value for gauge type"""
        config = self.GAUGE_CONFIGS[gauge_type]
        scale_min = config["scale_min"]
        scale_max = config["scale_max"]

        # Edge cases (5% near min/max)
        if random.random() < 0.05:
            if random.random() < 0.5:
                return scale_min + random.randint(0, int((scale_max - scale_min) * 0.05))
            else:
                return scale_max - random.randint(0, int((scale_max - scale_min) * 0.05))

        # Normal distribution centered around middle
        mean = (scale_min + scale_max) / 2
        std = (scale_max - scale_min) / 4
        value = random.gauss(mean, std)
        return int(max(scale_min, min(scale_max, round(value))))

    def calculate_needle_angle(self, value: int, gauge_type: str) -> float:
        """Calculate needle angle for given value"""
        config = self.GAUGE_CONFIGS[gauge_type]
        scale_min = config["scale_min"]
        scale_max = config["scale_max"]
        sweep = config["sweep_degrees"]
        start_angle = 135

        ratio = (value - scale_min) / (scale_max - scale_min)
        angle = start_angle + ratio * sweep
        return round(angle, 2)

    def choose_realism_level(self) -> Tuple[str, str, str]:
        """Choose damage, lighting, and effect intensity levels"""
        r = random.random()

        # 30% clean, 50% light wear, 15% medium wear, 5% heavy wear
        if r < 0.30:
            damage = 'none'
        elif r < 0.80:
            damage = 'light'
        elif r < 0.95:
            damage = 'medium'
        else:
            damage = 'heavy'

        # Lighting variety
        lighting = random.choice([
            'natural_daylight', 'indoor_soft', 'industrial',
            'harsh_sun', 'low_light', 'studio'
        ])

        # 3D effect intensity
        effect_intensity = random.choice(['light', 'medium', 'heavy'])

        return damage, lighting, effect_intensity

    def generate_single_image(self, gauge_type: str, index: int) -> GaugeAnnotation:
        """Generate a single enhanced gauge image"""

        # Create base gauge
        renderer = create_gauge(gauge_type)
        value = self.generate_reading_value(gauge_type)
        gauge_img = renderer.render(value)

        # Track all effects applied
        all_effects = []

        # Choose realism levels
        damage_level, lighting_type, effect_intensity = self.choose_realism_level()

        # Generate background
        background, bg_type = self.bg_generator.generate()
        all_effects.append(f'bg_{bg_type}')

        # Apply 3D effects (perspective, reflections, glass)
        has_perspective = False
        if random.random() > 0.2:  # 80% chance of 3D effects
            gauge_img, effect_params = apply_3d_effects(
                gauge_img,
                enable_perspective=True,
                enable_glass=True,
                enable_reflections=True,
                intensity=effect_intensity
            )
            has_perspective = 'perspective' in effect_params
            all_effects.extend([k for k in effect_params.keys() if effect_params.get(k)])

        # Composite gauge onto background
        # Random scale and position for variety
        scale = random.uniform(0.75, 0.95)
        max_offset = int(512 * (1 - scale) / 2) - 10
        if max_offset > 0:
            offset_x = random.randint(-max_offset, max_offset)
            offset_y = random.randint(-max_offset, max_offset)
            position = (256 - int(256 * scale) + offset_x,
                       256 - int(256 * scale) + offset_y)
        else:
            position = None

        composite_img = composite_gauge_on_background(gauge_img, background, position, scale)

        # Apply lighting effects
        composite_img, lighting_params = apply_lighting_effects(
            composite_img,
            lighting_type=lighting_type,
            gauge_center=(256, 256),
            gauge_radius=int(200 * scale)
        )
        all_effects.extend(lighting_params.get('effects_applied', []))

        # Apply damage effects
        if damage_level != 'none':
            composite_img, damage_params = apply_damage_effects(
                composite_img,
                damage_level=damage_level,
                gauge_radius=int(200 * scale)
            )
            all_effects.extend(damage_params.get('effects_applied', []))

        # Apply final augmentations (rotation, noise, blur)
        aug_intensity = random.choice(['light', 'medium'])
        composite_img = self.augmentor.augment(composite_img, intensity=aug_intensity)
        all_effects.append(f'aug_{aug_intensity}')

        # Ensure 512x512
        if composite_img.size != (512, 512):
            composite_img = composite_img.resize((512, 512))

        # Save image
        filename = f"{gauge_type}_{index:03d}.png"
        composite_img.save(self.images_dir / filename)

        # Create annotation with integer reading
        config = self.GAUGE_CONFIGS[gauge_type]
        annotation = GaugeAnnotation(
            filename=filename,
            gauge_type=gauge_type,
            reading=value,  # Already int
            unit=config["unit"],
            needle_angle=self.calculate_needle_angle(value, gauge_type),
            scale_min=config["scale_min"],
            scale_max=config["scale_max"],
            sweep_degrees=config["sweep_degrees"],
            background_type=bg_type,
            lighting_type=lighting_type,
            damage_level=damage_level,
            has_perspective=has_perspective,
            effects_applied=all_effects,
        )

        return annotation

    def generate_dataset(self, images_per_type: int = 200) -> List[GaugeAnnotation]:
        """Generate complete enhanced dataset"""
        annotations = []

        gauge_types = list(self.GAUGE_CONFIGS.keys())
        total_images = len(gauge_types) * images_per_type

        print(f"Generating {total_images} enhanced synthetic gauge images...")
        print(f"  - {images_per_type} per gauge type")
        print(f"  - With backgrounds, 3D effects, lighting, damage")
        print(f"  - Output: {self.output_dir}")
        print()

        pbar = tqdm(total=total_images, desc="Generating")

        for gauge_type in gauge_types:
            pbar.set_postfix_str(gauge_type)
            for i in range(1, images_per_type + 1):
                annotation = self.generate_single_image(gauge_type, i)
                annotations.append(annotation)
                pbar.update(1)

        pbar.close()

        # Save annotations
        annotations_file = self.output_dir / "annotations.json"
        with open(annotations_file, "w") as f:
            json.dump([asdict(a) for a in annotations], f, indent=2)

        print(f"\nGeneration complete!")
        print(f"  - Images saved to: {self.images_dir}")
        print(f"  - Annotations saved to: {annotations_file}")

        self._print_summary(annotations)

        return annotations

    def _print_summary(self, annotations: List[GaugeAnnotation]):
        """Print dataset summary statistics"""
        print("\n" + "=" * 60)
        print("ENHANCED DATASET SUMMARY")
        print("=" * 60)

        # By gauge type
        print("\nBy Gauge Type:")
        for gauge_type in self.GAUGE_CONFIGS.keys():
            type_annotations = [a for a in annotations if a.gauge_type == gauge_type]
            readings = [a.reading for a in type_annotations]
            print(f"  {gauge_type}:")
            print(f"    Count: {len(type_annotations)}")
            print(f"    Reading range: {min(readings)} - {max(readings)} {type_annotations[0].unit}")

        # By background type
        print("\nBy Background Type:")
        bg_types = set(a.background_type for a in annotations)
        for bg in sorted(bg_types):
            count = sum(1 for a in annotations if a.background_type == bg)
            print(f"  {bg}: {count} ({count/len(annotations)*100:.1f}%)")

        # By lighting type
        print("\nBy Lighting Type:")
        light_types = set(a.lighting_type for a in annotations)
        for light in sorted(light_types):
            count = sum(1 for a in annotations if a.lighting_type == light)
            print(f"  {light}: {count} ({count/len(annotations)*100:.1f}%)")

        # By damage level
        print("\nBy Damage Level:")
        for level in ['none', 'light', 'medium', 'heavy']:
            count = sum(1 for a in annotations if a.damage_level == level)
            print(f"  {level}: {count} ({count/len(annotations)*100:.1f}%)")

        # Perspective usage
        with_perspective = sum(1 for a in annotations if a.has_perspective)
        print(f"\nWith 3D Perspective: {with_perspective} ({with_perspective/len(annotations)*100:.1f}%)")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate enhanced synthetic gauge images")
    parser.add_argument("--output", type=str, default="/workspace/SpeedoMeter/data/synthetic",
                        help="Output directory")
    parser.add_argument("--per-type", type=int, default=200,
                        help="Images per gauge type (default: 200)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    args = parser.parse_args()

    output_dir = Path(args.output)

    # Clear existing images
    images_dir = output_dir / "images"
    if images_dir.exists():
        for f in images_dir.glob("*.png"):
            f.unlink()

    generator = EnhancedGaugeGenerator(output_dir, seed=args.seed)
    generator.generate_dataset(images_per_type=args.per_type)


if __name__ == "__main__":
    main()
