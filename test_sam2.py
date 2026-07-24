from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

GlobalHydra.instance().clear()

initialize_config_dir(
    config_dir=r"D:\SAM2\sam2\sam2\configs\sam2.1",
    version_base=None
)

from sam2.build_sam import build_sam2

checkpoint = r"D:\SAM2\sam2\checkpoints\sam2.1_hiera_large.pt"

model = build_sam2(
    config_file="sam2.1_hiera_l.yaml",
    ckpt_path=checkpoint,
    device="cpu"
)

print("SAM2 Loaded Successfully")