from videosaur.videosaur.data.utils import get_data_root_dir

try:
    from videosaur.videosaur.data.datamodules import build
except ModuleNotFoundError:
    def build(*args, **kwargs):
        raise ModuleNotFoundError(
            "VideoSAUR datamodules require optional training dependencies such as "
            "`pytorch_lightning`. They are not needed for Consis video-latent inference."
        )

__all__ = ["build", "get_data_root_dir"]
