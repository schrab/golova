# Connecting to the Jetson from this Windows machine

Last verified: 2026-12-23 (from host `schra`, LAN IP `192.168.8.218`)

## Quick connect

```powershell
ssh jetson
```

`jetson` is a Host alias in `C:\Users\schra\.ssh\config`:

```
Host 192.168.8.233 jetson
  HostName 192.168.8.233
  User enochroot
  IdentityFile C:/Users/schra/.ssh/jetson
  IdentitiesOnly yes
```

## Connection facts

| Item | Value |
|---|---|
| Hostname (on device) | `jetson` |
| LAN IP | `192.168.8.233` (DHCP, interface `enP8p1s0`) |
| MAC address | `3c:6d:66:1e:a7:b7` (use to find the new IP in the router if DHCP changes) |
| SSH port | 22 |
| User | `enochroot` |
| Password | `jetson` (sudo: `echo jetson | sudo -S <cmd>`) |
| Private key | `C:\Users\schra\.ssh\jetson` (ED25519, `IdentitiesOnly yes`) |
| Key fingerprint | `SHA256:jDj+xdSuZ0R3qabuuGFAHmD8cc2p+2rF77vsKUOgMCo` |
| Known host entry | updated 2026-12-21 for the JetPack 7.2.2 rootfs; backup `known_hosts.bak-20261221` |
| OS / kernel | Ubuntu 24.04.5, JetPack 7.2.2 (L4T r39.2.2), `6.8.12-1029-tegra` |
| Auth | key only |

Inspect the effective SSH config with `ssh -G jetson`.

If the host key warning appears after a reflash: `ssh-keygen -R 192.168.8.233`.
If key auth fails: `ssh -i C:\Users\schra\.ssh\jetson -o IdentitiesOnly=yes enochroot@192.168.8.233`.

## Examples (Git Bash / PowerShell / cmd)

```bash
# run a command non-interactively
ssh -o BatchMode=yes jetson 'hostname; uptime'

# copy a file to the Jetson (either form)
scp local.txt enochroot@192.168.8.233:/home/enochroot/
scp local.txt jetson:~/

# sudo over ssh
ssh jetson 'echo jetson | sudo -S systemctl status gemma4-llama.service --no-pager'

# in PowerShell use curl.exe, not curl (curl is an alias for Invoke-WebRequest)
curl.exe -sS http://192.168.8.233:8089/health
```

There is also a fallback private key at `/tmp/jetson_key` (Git Bash view of
`C:\Users\schra\AppData\Local\Temp\jetson_key`); the `jetson` alias uses
`~/.ssh/jetson`.

## Services / ports on the Jetson

| Service | Address | State |
|---|---|---|
| Gemma 4 E4B QAT (`gemma4-llama.service`, llama.cpp TurboQuant, multimodal) | `http://192.168.8.233:8089/v1` | enabled + active on boot |
| SSH | `192.168.8.233:22` | active |

- `GET http://192.168.8.233:8089/health` → `{"status":"ok"}`
- `GET http://192.168.8.233:8089/v1/models` → model id `gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf`
  (OpenAI-compatible chat completions; supports `image_url` data URIs; 131072 ctx)
- No firewall active on the Jetson (LAN access open on 22/8089).
- Qwen4 / Nano-Engine (old port 8080): unloaded; GGUFs and packed weights removed
  2026-12-23. Nothing listens on 8080.
- 256 GB USB stick (`/dev/sda1`, exFAT label `256GB`): currently **unmounted**. To remount:
  `ssh jetson 'echo jetson | sudo -S mount -t exfat -o uid=1000,gid=1000,umask=022 /dev/sda1 /mnt/usb256'`
  (does not survive reboot; unmount with `sudo umount /mnt/usb256`).

## Related notes

- Local master rebuild notes: `C:\Users\schra\jetson\jetson-rebuild-notes.md`
  (copy on Jetson: `/home/enochroot/jetson-rebuild-notes.md`)
- Qwen4 trial report: `C:\Users\schra\jetson\jetson-qwen4-nano-engine-report.md`
  (copy on Jetson: `/home/enochroot/jetson-qwen4-nano-engine-report.md`)
- Upgrade notes append: `C:\Users\schra\jetson\jetson-upgrade-notes-append.md`
- All local Jetson notes live in `C:\Users\schra\jetson\` (not in Temp).
- Restored backup on the stick (when mounted): `/mnt/usb256/jetson-backup-20261221/`
- UART console transcript: `C:\Users\schra\AppData\Local\Temp\opencode\uart-caps\070-console.log`
