"""Mixed calibration audio outside any benchmark: the Chinese set of calib_tts.py (linked), English sentences from
vicgalle/alpaca-gpt4 (must be in the Hugging Face cache) in macOS English voices, and template Chinese sentences with an
English word in the zh_CN voices. The voice names are those of a system set to Chinese. Needs pandas and pyarrow.

    quant/calib_mix.py <out dir> <zh dir or -> <n_en> <n_mix> <seed>      env EXCL=<calib.jsonl>: leave its sentences out

The k8mx build used 128 zh + 48 en + 80 mixed for the Hessians (seed 7), and 16 en + 32 mixed held out (seed 8, with EXCL).
"""
import sys, os, re, json, glob, random, subprocess
out, zh, NE, NM, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); os.makedirs(out, exist_ok=True)
rng = random.Random(SEED); rows = []
if zh != "-":
    for r in map(json.loads, open(f"{zh}/calib.jsonl")):
        os.symlink(os.path.abspath(f"{zh}/{r['id']}.wav"), f"{out}/{len(rows)}.wav"); rows.append({**r, "id": len(rows), "kind": "zh"})
src = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--vicgalle--alpaca-gpt4/snapshots/*/**/*.parquet"), recursive=True)
import pandas as pd
en = []
for t in pd.concat([pd.read_parquet(p) for p in src])["output"]:
    for s in re.split(r"(?<=[.!?])\s+", t.replace("\n", " ")):
        s = s.strip()
        if 40 <= len(s) <= 140 and not re.search(r"[0-9#*`|<>_=\\/:;()\[\]]", s) and s[0].isupper(): en.append(s)
rng.shuffle(en)
env = ["Samantha", "Reed (英语（美国）)", "Sandy (英语（美国）)", "Shelley (英语（英国）)", "Rocko (英语（美国）)", "Grandpa (英语（英国）)", "Eddy (英语（美国）)", "Flo (英语（英国）)"]
zhv = ["Tingting", "Eddy (中文（中国大陆）)", "Flo (中文（中国大陆）)", "Reed (中文（中国大陆）)", "Sandy (中文（中国大陆）)", "Shelley (中文（中国大陆）)", "Rocko (中文（中国大陆）)", "Grandpa (中文（中国大陆）)"]
F = ["我们明天下午要开个{}，记得带上电脑", "这个{}的进度有点慢，需要再催一下", "你帮我把{}发到群里吧", "老板说这周的{}必须按时完成", "刚才那个{}我没太听懂，你再讲一遍",
     "我觉得这个{}还可以再优化一下", "周末有空的话我们一起去看{}吧", "他最近一直在忙{}的事情", "这次的{}效果比上次好很多", "麻烦你先看一下{}，有问题再找我",
     "我已经把{}更新到最新版本了", "下周一之前要交{}，时间很紧", "这家店的{}真的很不错", "你那边的{}准备好了没有", "我们组今天讨论了一下{}的方案",
     "我手机上的{}突然打不开了", "要不我们先做一个{}看看效果", "她在{}上分享了一张照片", "这个功能上线以后{}涨了不少", "明天早上我要去参加一个{}"]
W = ["meeting", "project", "deadline", "email", "PPT", "demo", "feedback", "presentation", "report", "proposal", "review", "schedule", "KPI", "budget",
     "app", "update", "bug", "feature", "release", "server", "database", "dashboard", "workshop", "interview", "offer", "team building", "brunch", "coffee",
     "concert", "movie", "playlist", "podcast", "Instagram", "YouTube", "iPhone", "MacBook", "Excel", "Zoom", "Slack", "Google Doc", "user experience",
     "conference call", "case study", "deadline extension", "launch event", "marketing plan", "sales report", "design review", "code review", "roadmap"]
mix = list({f.format(w) for f in F for w in W}); mix.sort(); rng.shuffle(mix)
ex = {json.loads(l)["text"] for l in open(os.environ["EXCL"])} if os.environ.get("EXCL") else set()
en = [x for x in en if x not in ex]; mix = [x for x in mix if x not in ex]
todo = [(s, env[i % 8], "en") for i, s in enumerate(en[:NE])] + [(s, zhv[i % 8], "mix") for i, s in enumerate(mix[:NM])]
for s, v, k in todo:
    i = len(rows); subprocess.run(["say", "-v", v, "-o", f"{out}/{i}.wav", "--data-format=LEI16@16000", s], check=True)
    rows.append({"id": i, "text": s, "voice": v, "kind": k})
with open(f"{out}/calib.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"n": len(rows), "en_pool": len(en), "mix_pool": len(mix)}))
