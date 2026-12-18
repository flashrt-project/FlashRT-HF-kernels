{
  description = "Flake for FlashRT VLA pipeline runtime";

  inputs = {
    # Retains the maintained Torch 2.11 CUDA variants while providing both
    # CUTLASS 4.4 (SM110) and CUTLASS 4.5 (SM120) dependency mappings.
    kernel-builder.url = "github:flashrt-project/kernels/flashrt-torch211-cutlass44";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    import ../scripts/sm120-triton.nix {
      inherit kernel-builder;
      inherit self;
      path = ./.;
    };
}
