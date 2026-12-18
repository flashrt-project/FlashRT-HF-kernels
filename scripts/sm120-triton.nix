# Keep the locked builder's build sets and checks. Exclude the wheel producer's
# private LLVM paths before auto-patchelf traverses the Triton 3.7 ELF RPATH.
{ kernel-builder, self, path }:
let
  inherit (kernel-builder.inputs) nixpkgs rust-overlay;
  inherit (nixpkgs) lib;
  clean = drv: drv.overridePythonAttrs (old: {
    postInstall = (old.postInstall or "") + ''
      while IFS= read -r -d "" so; do
        rpath=$(patchelf --print-rpath "$so" 2>/dev/null) || continue
        case "$rpath" in
          */root/.triton/*)
            clean=$(printf '%s' "$rpath" | tr ':' '\n' | sed '\|^/root/\.triton/|d' | paste -sd: -)
            if test -n "$clean"; then
              patchelf --set-rpath "$clean" "$so"
            else
              patchelf --remove-rpath "$so"
            fi
            ;;
        esac
      done < <(find "$out" -type f -name '*.so*' -print0)
    '';
  });
  fix = _: prev: {
    pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
      (_: py: {
        triton_3_7_0 = clean py.triton_3_7_0;
        triton_3_7_1 = clean py.triton_3_7_1;
      })
    ];
  };
  # Extend the overlay already passed to mkBuildSet, retaining upstream pins.
  inputs = kernel-builder.inputs // {
    self = kernel-builder;
    rust-overlay = rust-overlay // {
      overlays = rust-overlay.overlays // {
        default = lib.composeExtensions rust-overlay.overlays.default fix;
      };
    };
  };
  builder = (import (kernel-builder + "/flake.nix")).outputs inputs;
in
builder.lib.genKernelFlakeOutputs { inherit self path; }
