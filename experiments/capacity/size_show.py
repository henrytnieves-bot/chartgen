import json
for l in open("/Volumes/maxone/chartgen/capacity/size/speed_raw.jsonl"):
    r = json.loads(l)
    print(r['name'], r['params'], 'sps %.2f cps %.1f fps %.0f fp %.2f drv %.2f' % (r['steps_per_s'], r['crops_per_s'], r['frames_per_s'], r['footprint_gb'], r['mps_driver_gb']),
          {k: round(v, 3) for k, v in r.get('phase_sec_per_step', {}).items()}, r.get('gru_fwd_bwd_sec', ''))
