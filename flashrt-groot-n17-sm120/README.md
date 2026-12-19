# flashrt-groot-n17-sm120

SM120 groot_n17 component for the native FlashRT LeRobot pipelines.
Use with FlashRT on Linux x86_64 and a matching Torch CXX11 CUDA build.
The source targets SM120 with CUDA 12.8 or newer. Actual availability
depends on the variants published under the v2 build directory.
FlashRT loads Core and FA2 once and requests only the selected model extension.
The private compatibility interface is versioned together with the other components.
Do not call the internal pointer bindings directly.

The CUDA sources match FlashRT revision `9584e6de17791ab9d07569646246c1ddb35d1a47`.
See `sources.json` for SHA-256 checksums and `build.toml` for the 8 translation units.
