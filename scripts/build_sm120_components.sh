# The runner passes a locked builder, commit and missing package:variant pairs.
set -euo pipefail
: "${builder:?}" "${sha:?}" "${pairs:?}"
grep -v -E 'sandbox|filter-syscalls' /etc/nix/nix.conf > /tmp/nix.conf
printf 'sandbox = true\nfilter-syscalls = true\naccept-flake-config = true\n' >> /tmp/nix.conf
mv /tmp/nix.conf /etc/nix/nix.conf
git config --global user.email 'ci@huggingface.co'
git config --global user.name CI
cd /tmp
unset HF_HUB_DISABLE_IMPLICIT_TOKEN
export GIT_LFS_SKIP_SMUDGE=1 DEBUG=0
git clone https://github.com/flashrt-project/FlashRT-HF-kernels FlashRT-HF-kernels
cd FlashRT-HF-kernels
git checkout "$sha"
for pair in $pairs; do
  pkg=${pair%:*}
  variant=${pair#*:}
  [[ "$pkg" =~ ^flashrt-(core|pi05|groot-n17|fa2)-sm120$ ]]
  [[ "$variant" =~ ^torch[0-9]+-cxx11-cu[0-9]+-x86_64-linux$ ]]
  (
    cd "$pkg"
    nix run "$builder" -- list-variants | grep -Fx "$variant"
    nix run "$builder" -- check-config .
  )
done
for pair in $pairs; do
  pkg=${pair%:*}
  variant=${pair#*:}
  (
    cd "$pkg"
    echo "Building flashrt/$pkg $variant at $sha"
    nix run "$builder" -- build-and-upload --variant "$variant" \
      --max-jobs 1 --cores 8 --repo-id "flashrt/$pkg"
  )
done
