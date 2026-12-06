"""Versioned expectations selected by the operator, never fitted to a run."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ProtocolProfile:
    id: str
    water_batch: int
    extra_ul: int
    water_blowout: str
    mix_reps: int
    provenance: str
    approved_basis: bool
    columns: tuple = (6, 12)
    copy_order: str = "descending"
    tip_handling: str = "return_to_original_column"

    def describe(self):
        return asdict(self)


CURRENT = "supplied-batched-v1"
LEGACY = "recorded-12col-candidate-v0"
PROFILES = {
    CURRENT: ProtocolProfile(CURRENT, 3, 20, "source", 2,
        "pack/protocol/serial_dilution.py: wet run, copy_step=True; independently encoded", True),
    LEGACY: ProtocolProfile(LEGACY, 1, 0, "destination", 3,
        "Reconstructed from train_01_normal_12col command log; original protocol unconfirmed", False, (12,)),
}


def select_profile(columns, profile_id=None, allow_candidate=False):
    if columns not in (6, 12):
        raise ValueError("columns must be 6 or 12")
    # Existing six-column replay has an independent source. Twelve-column runs
    # require explicit selection because two different protocols are known.
    if profile_id is None:
        return PROFILES[CURRENT] if columns == 6 else None
    if profile_id not in PROFILES:
        raise ValueError(f"Unknown protocol profile: {profile_id}")
    profile = PROFILES[profile_id]
    if columns not in profile.columns:
        raise ValueError("Profile does not support this column count")
    if not profile.approved_basis and not allow_candidate:
        raise ValueError("Reconstructed profile requires explicit allow_candidate; diagnostic replay only")
    return profile
