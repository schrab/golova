
## Forward migration to 39.2.2 — completed 2026-12-21

Running kernel now **6.8.12-1029-tegra** (`#1 SMP PREEMPT Thu Nov 12 22:18:33 PST 2026`), normal UEFI boot from ESP.

### The obstacle
ESP `/dev/nvme0n1p10` is 66,059,264 B. Stock 1029 `Image` (53,879,296) + `/boot/initrd`
(12,336,676, gzip -1) + dtb (210,102) + BOOTAA64.efi/extlinux.conf (115,088) = 66,541,162 B,
which is more than the 65,734,791 B free after deleting the old files.

### What was done
- Recompressed `/boot/initrd` byte-for-byte without changing the cpio payload:
  `gzip -dc /boot/initrd | zstd -19` -> 9,436,526 B (CONFIG_RD_ZSTD=y; `nvme.ko`,
  `nvme-core.ko` verified inside). /boot/initrd itself was left untouched.
- New ESP payload (verified sha256):
  - `EFI/BOOT/boot/Image`  53,879,296  454ad82797bfeb692f4a58c974b7d8fc1b6d584d95b9a5aacdb8eafbbbf880df
  - `EFI/BOOT/boot/initrd`  9,436,526  93c5739df05e00abf1ca1975ee199e95e3939380b33eb1a5adec6185ab876b23
  - `EFI/BOOT/boot/dtb/tegra234-p3768-0000+p3767-0000-nv-super.dtb` 210,102
    94b7f18f6af8cd9476ee1ecae09ab97e4659448588260234224941a9e5d5415c
  - `EFI/BOOT/BOOTAA64.efi` (114,688) and `EFI/BOOT/extlinux/extlinux.conf`
    (cf860052ce412d8e48b43355dad7c54e39a9f7519a93dc98c6fe2a226a56b1a5) unchanged.
  - ESP usage after swap: 63,644,672 used, 2,414,592 free.
- Old 1021 ESP payload backed up in `/root/esp-backup-1021/` (Image, initrd, dtb, extlinux.conf).
- Pre-swap smoke test: `kexec -l /boot/Image --initrd=<zstd initrd> --dtb=<1029 dtb>`
  (cmdline without UEFI `initrd=`/`fdt=` tokens) then `kexec -e`; booted 1029 with eth0/r8168.
- Then swapped ESP files, `sync`, verified hashes, `systemctl reboot`.
- Post-boot: eth0 192.168.8.233 UP, r8168 + nvme + nvgpu/tegra_dce loaded, Tailscale
  100.65.173.48 UP, ping 8.8.8.8 OK, `nv-load-display-modules.service` exits 0.
  Only failed units left are unrelated dnsmasq / isc-dhcp-server{6}.
- Reminder: `/tmp` is wiped on boot on this system (systemd-tmpfiles `D /tmp`), so staged files
  there do not survive a kexec/reboot.

### Package holds
Unheld (all installed 39.2.2-20261112230500 and now running): nvidia-l4t-kernel{,-dtbs,-headers,
-oot-headers,-oot-modules,-nvgpu,-openrm,-module-configs,-partitions}, nvidia-l4t-initrd,
nvidia-l4t-bsp.

Still held on purpose:
- **nvidia-l4t-bootloader** — postinst is still the `exit 0` stub. QSPI bootloader is 39.2.0
  (ESRT fw_version 2556416 = 39.2.0); ESP `BOOTAA64.efi` is unchanged. Because the postinst is
  disabled, future kernel/initrd updates will NOT refresh the ESP (frozen at 1029) — safe but
  manual. To update the bootloader later: restore `/root/nvidia-l4t-bootloader.postinst.orig`
  over `/var/lib/dpkg/info/nvidia-l4t-bootloader.postinst`, unhold/reinstall
  nvidia-l4t-bootloader. It triggers a fwupd UEFI capsule flash of the bootloader, copies a new
  L4TLauncher to ESP, and edits extlinux.conf (removes FDT from primary, adds primary-backup).
  Do that with UART recovery available.
- Pre-existing holds: libnvidia-compute-535, linux-firmware.

### Notes / optional follow-up
- `/lib/modules/6.8.12-1021-tegra` (117 MB, manual 39.2.0 tree) kept for easy rollback.
  Rollback = copy `/root/esp-backup-1021/*` back into ESP + reboot. Delete the 1021 tree when
  no longer wanted (39.2.0 debs are in the repo if ever needed again).
- ESP initrd is the zstd -19 copy; `/boot/initrd` is the stock gzip -1 file. If the ESP is ever
  refreshed from a regenerated initrd (~12.3 MB), it will not fit again unless recompressed
  (`gzip -dc /boot/initrd | zstd -19 > initrd`).
- Baseline diagnostic snapshot taken before migration: `jetson-baseline-1021.json` on host.
