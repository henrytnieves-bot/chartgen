set -e
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
B=/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt
O=test_charts/out
uv run chartgen chart "test_charts/Blues Traveler - Hook.mp3" --ckpt $B --out $O --artist "Blues Traveler" --song-name "Hook (v3)" --folder-name "Blues Traveler - Hook (chartgen v3)"
uv run chartgen chart "test_charts/The Cruel Angel's Thesis Evangelion Finally.mp3" --ckpt $B --out $O --artist "Evangelion Finally" --song-name "A Cruel Angel's Thesis (v3)" --folder-name "Evangelion Finally - A Cruel Angel's Thesis (chartgen v3)"
uv run chartgen chart "test_charts/The Mighty Mighty Bosstones - The Impression That I Get (Official Music Video).mp3" --ckpt $B --out $O --artist "The Mighty Mighty Bosstones" --song-name "The Impression That I Get (v3)" --folder-name "The Mighty Mighty Bosstones - The Impression That I Get (chartgen v3)"
