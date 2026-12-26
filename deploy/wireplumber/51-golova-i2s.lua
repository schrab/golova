-- Golova: align ALSA I2S period with PipeWire AEC quantum (480 = 10 ms @ 48 kHz)
-- Without this ALSA opens period-size=512 while echo-cancel runs quantum=480,
-- causing an ALSA follower resync about every 2 s (audible crackles independent of volume).
alsa_monitor.rules = alsa_monitor.rules or {}

table.insert(alsa_monitor.rules, {
  matches = {
    {
      { "node.name", "matches", "alsa_output.platform-sound.analog-stereo" },
    },
    {
      { "node.name", "matches", "alsa_input.platform-sound.analog-stereo" },
    },
  },
  apply_properties = {
    ["api.alsa.period-size"] = 480,
    ["api.alsa.period-num"] = 8,
  },
})
