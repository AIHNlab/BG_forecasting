"""Dataset loader exports. Load each source only on explicit use."""

from importlib import import_module

# Synthetic CPU checks must not load unrelated source readers.
_EXPORTS = {
    "Dataloader": "dataloaders.dataloader",
    "DataloaderOhio": "dataloaders.dataloader_ohio",
    "DataloaderTidepoolSAP100": "dataloaders.dataloader_tidepool_sap100",
    "DataloaderTidepoolHCL150": "dataloaders.dataloader_tidepool_hcl150",
    "DataloaderT1DEXI": "dataloaders.dataloader_t1dexi",
    "DataloaderFTBiSPHYNCS": "dataloaders.dataloader_fitbit_isphyncs",
    "DataloaderMerged": "dataloaders.dataloader_merged",
    "DataloaderGlucobench": "dataloaders.dataloader_glucobench",
    "DataloaderShanghai": "dataloaders.dataloader_shanghai",
    "DataloaderAI4Food": "dataloaders.dataloader_ai4food",
    "DataloaderGeneva": "dataloaders.dataloader_geneva",
}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
