from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AblationSetting:
    name: str
    tag: str
    description: str
    use_face_prior: bool
    adv_weight: float
    perceptual_weight: float


DEFAULT_ABLATIONS: tuple[AblationSetting, ...] = (
    AblationSetting(
        name="Full Model",
        tag="full",
        description="Face prior + GAN + perceptual + L1",
        use_face_prior=True,
        adv_weight=1.0,
        perceptual_weight=10.0,
    ),
    AblationSetting(
        name="w/o Face Prior",
        tag="no_face_prior",
        description="Remove landmark heatmap prior channels",
        use_face_prior=False,
        adv_weight=1.0,
        perceptual_weight=10.0,
    ),
    AblationSetting(
        name="w/o Perceptual",
        tag="no_perceptual",
        description="Set perceptual loss weight to 0",
        use_face_prior=True,
        adv_weight=1.0,
        perceptual_weight=0.0,
    ),
    AblationSetting(
        name="w/o GAN",
        tag="no_gan",
        description="Set adversarial loss weight to 0",
        use_face_prior=True,
        adv_weight=0.0,
        perceptual_weight=10.0,
    ),
    AblationSetting(
        name="L1 Only",
        tag="l1_only",
        description="Only L1 loss with RGB+prior conditioning",
        use_face_prior=True,
        adv_weight=0.0,
        perceptual_weight=0.0,
    ),
)


def select_ablations(tags: list[str] | None = None) -> list[AblationSetting]:
    if not tags:
        return list(DEFAULT_ABLATIONS)
    tag_set = {t.strip().lower() for t in tags}
    mapping = {cfg.tag: cfg for cfg in DEFAULT_ABLATIONS}
    missing = sorted([t for t in tag_set if t not in mapping])
    if missing:
        known = ", ".join(mapping.keys())
        raise ValueError(f"Unknown ablation tags: {missing}. Available tags: {known}")
    return [cfg for cfg in DEFAULT_ABLATIONS if cfg.tag in tag_set]
